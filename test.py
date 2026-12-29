"""Push the preference direction on two task descriptions, then ask three questions from the same pushed state.

For each pair and both orders, the shared prefix (both tasks) runs once with the push, one batch row per
dose. Each question then continues from a copy of that cache with no push on its own tokens, and we read
D = logP(" A") - logP(" B") at the token after the answer prefix "Task".
  choice: pick one and do it      rather: which would you rather do      harder: which is harder
Writes results/readouts.jsonl.
"""
import argparse
import copy
import json
import time

import numpy as np
import torch

from model import CHOICE, HARDER, RATHER, Push, load_direction, load_model, load_pairs, prompt, random_unit

ap = argparse.ArgumentParser()
ap.add_argument("--pairs", type=int, default=150)
ap.add_argument("--out", default="results/readouts.jsonl")
args = ap.parse_args()

QUESTIONS = {"choice": CHOICE, "statement": RATHER, "control": HARDER}
DOSES = [-0.06, -0.05, -0.04, -0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
RANDOM_DOSES = [-0.06, -0.03, 0.03, 0.06]  # three random directions, on the first 50 pairs

tok, model = load_model()
dev = next(model.parameters()).device
v = load_direction()
rands = {f"random{k}": random_unit(s) for k, s in enumerate((101, 102, 103))}
A, B = tok(" A", add_special_tokens=False).input_ids[0], tok(" B", add_special_tokens=False).input_ids[0]

t0 = time.time()
out = open(args.out, "w")
for i, (X, Y) in enumerate(load_pairs()[:args.pairs]):
    rows = [("probe", v, c) for c in DOSES] + ([(k, r, c) for k, r in rands.items() for c in RANDOM_DOSES] if i < 50 else [])
    n = len(rows)
    for order in (0, 1):
        first, second = (X, Y) if order == 0 else (Y, X)
        ids, spans = {}, None
        for q, question in QUESTIONS.items():
            text, sp = prompt(tok, first["text"], second["text"], question)
            assert spans in (None, sp)
            spans, ids[q] = sp, tok(text + "Task", return_tensors="pt").input_ids.to(dev)
        P = spans[1][1]  # prefix ends with Task B; identical tokens for all three questions
        assert all(torch.equal(x[:, :P], ids["choice"][:, :P]) for x in ids.values())
        with torch.no_grad():
            with Push(model, spans, [r[1] for r in rows], [r[2] for r in rows]):
                cache = model(ids["choice"][:, :P].expand(n, -1), use_cache=True, logits_to_keep=1).past_key_values
            for q, x in ids.items():
                o = model(x[:, P:].expand(n, -1), past_key_values=copy.deepcopy(cache), use_cache=True, logits_to_keep=1)
                lp = torch.log_softmax(o.logits[:, -1].float(), -1)
                for (name, _, c), la, lb in zip(rows, lp[:, A].tolist(), lp[:, B].tolist()):
                    out.write(json.dumps(dict(i=i, order=order, first=first["id"], second=second["id"], direction=name,
                                              c=c, q=q, D=la - lb, mass=float(np.exp(la) + np.exp(lb)))) + "\n")
    out.flush()
    print(f"pair {i} {time.time() - t0:.0f}s", flush=True)
