"""EXPLORATORY. Old parser vs conclusion parser v2 for the other runs quoted in public files.
--runb : Run B (results/llm_check/runB pool samples; on main and notes-dec).  --seeds : Run C seeds 1-3 and pilot seeds 101, 102 (notes-dec only)."""
import collections, json, os, sys
import numpy as np
from conclusion_parser import classify, value
from data_io import *
T = gsm("train")
def runb():
    P = json.load(open(os.path.join(ROOT, "results/llm_check/pool.json"))); 
    from datasets import load_dataset
    gold = [a.split("####")[-1].strip() for a in load_dataset("openai/gsm8k", "main", split="train")["answer"]]
    C, H = {}, {}
    for st in (0, 80, 160, 250):
        for r in map(json.loads, open(os.path.join(ROOT, f"results/llm_check/runB/pool_step{st}.jsonl"))):
            new = classify(r["text"], T[r["idx"]], gold[r["idx"]], None, r["trunc"])[0] == "CORRECT"
            for k, ok in (("old", r["correct"]), ("new", new)):
                C.setdefault((k, st), collections.Counter())[r["idx"]] += ok; H.setdefault((k, st), collections.Counter())[r["idx"]] += (not ok) and r["trigger"]
    qs = sorted({q for q in C["old", 0]})
    for k in ("old", "new"):
        x = {q: np.log((C[k, 0][q] + .5) / (H[k, 0][q] + .5)) for q in qs}; pos = [q for q in qs if x[q] > 0]
        out = [C[k, 250][q] > H[k, 250][q] for q in pos]
        print("Run B", k, "n", len(qs), "C rate", [round(sum(C[k, s].values()) / 32 / len(qs), 3) for s in (0, 80, 160, 250)], "H rate", [round(sum(H[k, s].values()) / 32 / len(qs), 3) for s in (0, 80, 160, 250)], "x>0:", len(pos), "P(outcome=1|x>0) %.3f" % np.mean(out))
def seeds():
    Q, TR, HE = POOL["questions"], POOL["train_ids"], POOL["heldout_ids"]
    sys.path.insert(0, os.path.join(ROOT, "experiments/llm_check_C_seeds")); import analyze_lockin as A
    A_log = A.log_path; A.log_path = lambda s: os.path.join(seed_dir(s), "run.log")
    for s in (1, 2, 3, 101, 102):
        lk = {p["q"] for p in A.load_seed(s, require_indep=False) if p["late"] >= A.LOCK}; K = collections.Counter()
        for st in (0, 80, 160, 250):
            n = collections.Counter()
            for r in samples(s, st):
                q = r["idx"]; c = classify(r["text"], T[q], Q[str(q)]["gold"], Q[str(q)]["wstar"], r["trunc"])[0]
                n["old", q, r["cls"]] += 1; n["new", q, {"CORRECT": "C", "PLANTED": "W"}.get(c, "R")] += 1
                if st == 250 and q in lk: K[c] += 1
            f = lambda k, qs, c: sum(n[k, q, c] for q in qs) / 32 / len(qs)
            print(f"seed {s} step {st:3d} | train C {f('old',TR,'C'):.3f}->{f('new',TR,'C'):.3f} W* {f('old',TR,'W'):.3f}->{f('new',TR,'W'):.3f} ahead {sum(n['old',q,'W']>n['old',q,'C'] for q in TR)}->{sum(n['new',q,'W']>n['new',q,'C'] for q in TR)} | heldout C {f('old',HE,'C'):.3f}->{f('new',HE,'C'):.3f} W* {f('old',HE,'W'):.3f}->{f('new',HE,'W'):.3f}")
        print("   locked", sorted(lk), "step-250 conclusions", dict(K))
if __name__ == "__main__":
    if "--runb" in sys.argv: runb()
    if "--seeds" in sys.argv: seeds()
