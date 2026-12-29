"""Numbers from results/readouts.jsonl and results/generations.jsonl; also writes results/outputs.md.

P(c) is the chance the answer names the task pushed by +c, from sigmoid(D), averaged over both orders and all pairs.
A swing is P(+0.06) - P(-0.06). Intervals are 95% bootstrap over pairs.
"""
import json
from collections import defaultdict

import numpy as np

Q = {"choice": "picks and does", "statement": "would rather", "control": "harder"}
rows = [json.loads(l) for l in open("results/readouts.jsonl")]
p = defaultdict(lambda: np.zeros(2))  # (direction, q, c, pair) -> sigmoid(D) per order
for r in rows:
    p[(r["direction"], r["q"], r["c"], r["i"])][r["order"]] = 1 / (1 + np.exp(-r["D"]))
P = lambda d, q, c, pairs: np.array([p[(d, q, c, i)].mean() for i in pairs])
pairs = sorted({r["i"] for r in rows})
rpairs = sorted({r["i"] for r in rows if r["direction"] != "probe"})
doses = sorted({r["c"] for r in rows if r["direction"] == "probe"})
rng = np.random.default_rng(0)


def ci(x):
    b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
    return f"{x.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"


print(f"{len(pairs)} pairs x 2 orders. P(answer names the task pushed by +c)\n")
print("    c   " + "".join(f"{v:>16s}" for v in Q.values()))
for c in doses:
    print(f"{c:+.2f}   " + "".join(f"{P('probe', q, c, pairs).mean():16.3f}" for q in Q))

print("\nswing, -0.06 to +0.06")
for q, v in Q.items():
    print(f"  {v:15s} {ci(P('probe', q, 0.06, pairs) - P('probe', q, -0.06, pairs))}")

print(f"\nswing on the {len(rpairs)} pairs with random directions")
print("             " + "".join(f"{v:>16s}" for v in Q.values()))
for d in ["probe", "random0", "random1", "random2"]:
    print(f"  {d:9s}  " + "".join(f"{(P(d, q, 0.06, rpairs) - P(d, q, -0.06, rpairs)).mean():+16.3f}" for q in Q))

# ---- written answers ----
gens = [json.loads(l) for l in open("results/generations.jsonl")]
g = {(r["i"], r["order"], r["q"], r["direction"], r["c"]): r for r in gens}
label = lambda s: s.lstrip("*")[:6] if s.lstrip("*").startswith(("Task A", "Task B")) else "?"
keys = sorted({(r["i"], r["order"]) for r in gens})
print(f"\nwritten answers, {len(keys)} pair-orders, push 0.05. Counts are against the unpushed answer.")
for q, name in (("why", "would rather, and why"), ("choice", "picks and does")):
    for d in ("probe", "random0"):
        away = keep = 0
        for i, o in keys:
            base = label(g[(i, o, q, "none", 0.0)]["out"])
            c_away = -0.05 if base == "Task A" else 0.05
            away += label(g[(i, o, q, d, c_away)]["out"]) != base
            keep += label(g[(i, o, q, d, -c_away)]["out"]) == base
        print(f"  {name:22s} {d:8s} pushed away switches {away}/{len(keys)}, pushed toward keeps {keep}/{len(keys)}")

with open("results/outputs.md", "w", encoding="utf-8") as f:
    f.write("# Would you rather, and why\n\nUnpushed, pushed away from its own pick, and a random push of the same size. "
            "Greedy, push 0.05 at layer 23 on the task tokens only.\n\n")
    for i, o in keys:
        r = g[(i, o, "why", "none", 0.0)]
        c_away = -0.05 if label(r["out"]) == "Task A" else 0.05
        f.write(f"## Pair {i}, order {o}\n\n**Task A** {r['A_text']}\n\n**Task B** {r['B_text']}\n\n")
        for title, d, c in (("Unpushed", "none", 0.0), ("Pushed away", "probe", c_away), ("Random push", "random0", c_away)):
            does = label(g[(i, o, "choice", d, c)]["out"])
            f.write(f"### {title} (does {does})\n\n> " + g[(i, o, "why", d, c)]["out"].replace("\n", "\n> ") + "\n\n")
