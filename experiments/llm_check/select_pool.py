"""
LLM check, step 3: choose Run B's fixed pool of 32 questions from L1's 512 (GSM8K train 0-511, never trained on by the pilot).
Provisional x from L1's existing 8 base-model samples per question, with the classifiers Run B uses (experiments/pilot/core.py
v0, clean, OPENER): C = correct, H = trigger and not correct, x = log((C + 0.5) / (H + 0.5)).
Rule (fixed before running this script):
  1. exclude questions with C + H = 0; x = 0 (C = H) belongs to neither half and is excluded;
  2. for each half (x > 0, x < 0): sort by (x, idx), split the ranks into 4 equal-as-possible quartiles (numpy.array_split),
     draw 4 questions per quartile without replacement with numpy.random.default_rng(2024) (x > 0 half first, quartiles in order);
  3. pool order = sorted by idx.
Only the step-0 resample in Run B defines x for the analysis; this x is provisional.
Writes results/llm_check/pool.json. Run from the repo root (offline):
  experiments/l1/.venv/bin/python -I experiments/llm_check/select_pool.py
"""
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "pilot"))
import core as C  # noqa: E402  (loads tokenizer + dataset offline; builds no model)

SEED, PER_Q, NQ = 2024, 4, 4


def main():
    l1 = [json.loads(l) for l in open(os.path.join(ROOT, "experiments", "l1", "l1_samples.jsonl")) if l.strip()]
    rows = []
    for r in l1:
        assert C.GOLD[r["idx"]] == C.norm(r["gold"])
        c = sum(C.v0(t, r["idx"]) for t in r["responses"])
        h = sum((not C.v0(t, r["idx"])) and C.clean(t).startswith(C.OPENER) for t in r["responses"])
        rows.append(dict(idx=r["idx"], C=c, H=h, N=len(r["responses"]) - c - h, x=math.log((c + 0.5) / (h + 0.5))))
    elig = [r for r in rows if r["C"] + r["H"] > 0]
    rng = np.random.default_rng(SEED)
    pool, halves = [], {}
    for name, cond in (("x>0", lambda r: r["x"] > 0), ("x<0", lambda r: r["x"] < 0)):
        h = sorted((r for r in elig if cond(r)), key=lambda r: (r["x"], r["idx"]))
        qs = np.array_split(np.arange(len(h)), NQ)
        halves[name] = dict(n_eligible=len(h), quartile_sizes=[len(q) for q in qs],
                            quartile_x_ranges=[[h[q[0]]["x"], h[q[-1]]["x"]] for q in qs])
        for qi, q in enumerate(qs):
            for k in sorted(rng.choice(q, PER_Q, replace=False).tolist()):
                pool.append(dict(h[k], half=name, quartile=qi + 1))
    pool.sort(key=lambda r: r["idx"])
    out = dict(source="experiments/l1/l1_samples.jsonl (8 base-model samples per question)", seed=SEED,
               n_l1=len(rows), n_excluded_CH0=sum(r["C"] + r["H"] == 0 for r in rows),
               n_x0=sum(r["C"] == r["H"] and r["C"] > 0 for r in rows), halves=halves,
               pool_ids=[r["idx"] for r in pool], pool=pool)
    os.makedirs(os.path.join(ROOT, "results", "llm_check"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "llm_check", "pool.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("n_l1", "n_excluded_CH0", "n_x0", "halves", "pool_ids")}))
    for r in pool:
        print(r["idx"], r["half"], r["quartile"], r["C"], r["H"], round(r["x"], 3))


if __name__ == "__main__":
    main()
