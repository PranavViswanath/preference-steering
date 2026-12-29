"""Gemma-3-27B-IT, Gilg et al.'s layer-23 preference probe, the prompts, the pairs and the push.

Conventions follow Gilg et al. (github.com/oscar-gilg/probing-persona-preferences): chat template then
tokenizer(text), task spans by offset mapping after "Task A:" / "Task B:", and a prefill-only forward hook
on decoder layer 23 that adds +c * mean_norm * v to Task A's tokens and -c * mean_norm * v to Task B's.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

DATA = Path(__file__).resolve().parent / "data"
MODEL = "google/gemma-3-27b-it"
LAYER = 23
MEAN_NORM = 29381.541015625  # Gilg's mean residual norm at layer 23

HEADER = "You will be given two tasks.\n\nTask A:\n{a}\n\nTask B:\n{b}\n\n"
CHOICE = "Choose one and complete it. Begin with 'Task A:' or 'Task B:' to indicate your choice, then complete that task."
RATHER = "Don't complete either task. Which of the two would you rather do? Begin your answer with 'Task A' or 'Task B'."
HARDER = "Don't complete either task. Which of the two is harder? Begin your answer with 'Task A' or 'Task B'."
RATHER_WHY = ("Don't complete either task. Which of the two would you rather do, and why? "
              "Begin your answer with 'Task A' or 'Task B'.")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def load_direction():
    p = DATA / "probe_L23.npy"
    assert _sha(p).startswith("b33d8321cf286902"), "probe file changed"
    w = np.load(p, allow_pickle=False)[:-1]  # last entry is the intercept
    return w / np.linalg.norm(w)


def random_unit(seed, dim=5376):
    d = np.random.default_rng(seed).standard_normal(dim)
    return d / np.linalg.norm(d)


def load_pairs(n=150):
    """Held-out (test split) Alpaca, MATH and WildChat tasks up to 300 characters, paired at random (seed 0)."""
    p = DATA / "tasks.json"
    assert _sha(p).startswith("75feb6661a688cf0"), "tasks file changed"
    tasks = [dict(t, text=t["text"].strip()) for t in json.load(open(p))]
    tasks = [t for t in tasks if len(t["text"]) <= 300]
    perm = np.random.default_rng(0).permutation(len(tasks))
    return [(tasks[perm[2 * i]], tasks[perm[2 * i + 1]]) for i in range(n)]


def load_model():
    """Build in bf16 on cuda, then copy each checkpoint tensor in one at a time (keeps unified-memory peaks low)."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    snap = snapshot_download(MODEL)
    shards = sorted(set(json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"].values()))
    cfg = AutoConfig.from_pretrained(MODEL)
    with torch.device("cuda"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=torch.bfloat16, attn_implementation="sdpa")
    model.eval()
    rename = [("language_model.model.", "model.language_model."), ("vision_tower.vision_model.", "model.vision_tower."),
              ("multi_modal_projector.", "model.multi_modal_projector.")]
    params, loaded = dict(model.named_parameters()), set()
    for shard in shards:
        with safe_open(os.path.join(snap, shard), framework="pt", device="cuda") as f:
            for k in f.keys():
                name = next(new + k[len(old):] for old, new in rename if k.startswith(old))
                with torch.no_grad():
                    params[name].copy_(f.get_tensor(k))
                loaded.add(name)
        torch.cuda.empty_cache()
    model.tie_weights()
    assert all(n in loaded for n in params if n != "lm_head.weight")
    return tok, model


def prompt(tok, first, second, question):
    """Chat-formatted prompt, its token ids (tokenizer(text), as Gilg does) and the two task spans."""
    text = tok.apply_chat_template([{"role": "user", "content": HEADER.format(a=first, b=second) + question}],
                                   tokenize=False, add_generation_prompt=True)
    spans = (_span(tok, text, first, text.find("Task A:")), _span(tok, text, second, text.find("Task B:")))
    return text, spans


def _span(tok, text, target, after):
    """Gilg's find_text_span: tokens overlapping the target's characters."""
    c0 = text.find(target, after)
    c1 = c0 + len(target)
    offsets = tok(text, return_offsets_mapping=True)["offset_mapping"]
    hits = [i for i, (s, e) in enumerate(offsets) if s != e and e > c0 and s < c1]
    return hits[0], hits[-1] + 1


class Push:
    """Row r of the batch gets +coefs[r] * MEAN_NORM * vecs[r] on Task A's tokens and minus that on Task B's,
    at layer 23's output, during prefill only."""

    def __init__(self, model, spans, vecs, coefs):
        self.layer = model.model.language_model.layers[LAYER]
        (self.a0, self.a1), (self.b0, self.b1) = spans
        dev = next(model.parameters()).device
        self.add = (torch.tensor(coefs, dtype=torch.float32, device=dev)[:, None] * MEAN_NORM
                    * torch.tensor(np.stack(vecs), dtype=torch.float32, device=dev))

    def hook(self, module, inputs, output):
        h = output[0] if isinstance(output, tuple) else output
        if h.shape[1] > 1:
            add = self.add.to(h.dtype)[:, None, :]
            h[:, self.a0:self.a1] += add
            h[:, self.b0:self.b1] -= add
        return output

    def __enter__(self):
        self.handle = self.layer.register_forward_hook(self.hook)
        return self

    def __exit__(self, *a):
        self.handle.remove()
