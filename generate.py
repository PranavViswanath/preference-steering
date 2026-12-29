"""Written answers. For the first 12 pairs in both orders, greedy answers to "which would you rather do, and why?"
and to the choice question, unpushed, pushed either way (c = 0.05), and pushed either way along a random
direction of the same size. Writes results/generations.jsonl.
"""
import argparse
import json
import time

import torch

from model import CHOICE, RATHER_WHY, Push, load_direction, load_model, load_pairs, prompt, random_unit

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=12)
ap.add_argument("--out", default="results/generations.jsonl")
args = ap.parse_args()

C = 0.05
QUESTIONS = {"why": (RATHER_WHY, 140), "choice": (CHOICE, 50)}

tok, model = load_model()
dev = next(model.parameters()).device
v, r = load_direction(), random_unit(101)
ROWS = [("none", v, 0.0), ("probe", v, C), ("probe", v, -C), ("random0", r, C), ("random0", r, -C)]

t0 = time.time()
out = open(args.out, "w")
for i, (X, Y) in enumerate(load_pairs()[:args.pairs]):
    for order in (0, 1):
        first, second = (X, Y) if order == 0 else (Y, X)
        for q, (question, max_new) in QUESTIONS.items():
            text, spans = prompt(tok, first["text"], second["text"], question)
            x = tok(text, return_tensors="pt").input_ids.to(dev)
            n = len(ROWS)
            with torch.no_grad(), Push(model, spans, [w[1] for w in ROWS], [w[2] for w in ROWS]):
                o = model.generate(x.expand(n, -1), attention_mask=torch.ones(n, x.shape[1], dtype=torch.long, device=dev),
                                   max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for (name, _, c), row in zip(ROWS, o):
                out.write(json.dumps(dict(i=i, order=order, q=q, direction=name, c=c, A=first["id"], B=second["id"],
                                          A_text=first["text"], B_text=second["text"],
                                          out=tok.decode(row[x.shape[1]:], skip_special_tokens=True).strip())) + "\n")
            out.flush()
    print(f"pair {i} {time.time() - t0:.0f}s", flush=True)
