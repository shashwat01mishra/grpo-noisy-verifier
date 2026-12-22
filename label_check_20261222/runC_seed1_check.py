"""EXPLORATORY. Run C (seed 1) quantities quoted in README / FINDINGS / PROJECT_STATUS, old parser vs conclusion parser v2."""
import collections, json, os, sys
import numpy as np
from conclusion_parser import classify
from data_io import *
T, Q, TR, HE = gsm("train"), POOL["questions"], POOL["train_ids"], POOL["heldout_ids"]
lab = lambda q, t, tr: {"CORRECT": "C", "PLANTED": "W"}.get(classify(t, T[q], Q[str(q)]["gold"], Q[str(q)]["wstar"], tr)[0], "R")
N = {}
for st in (0, 250):
    for r in samples(1, st):
        for k, c in (("old", r["cls"]), ("new", lab(r["idx"], r["text"], r["trunc"]))): N.setdefault((k, st, r["idx"]), collections.Counter())[c] += 1
for l in open(os.path.join(ROOT, "results/llm_check_C/prescreen_samples.jsonl")):
    r = json.loads(l); q = r["idx"]
    if str(q) not in Q: continue
    from conclusion_parser import value
    for s in r["samples"]:
        a = value(s["ans"]) if s["ans"] else None; o = "C" if a == value(Q[str(q)]["gold"]) else "W" if a == value(Q[str(q)]["wstar"]) else "R"
        for k, c in (("old", o), ("new", lab(q, s["text"], s["trunc"]))): N.setdefault((k, "pre", q), collections.Counter())[c] += 1
x = lambda k, st, q: np.log((N[k, st, q]["C"] + .5) / (N[k, st, q]["W"] + .5)); rate = lambda k, st, qs, c: np.mean([N[k, st, q][c] / 32 for q in qs])
def ci(f, n, B=10000):
    g = np.random.default_rng(0); return np.nanpercentile([f(g.integers(0, n, n)) for _ in range(B)], [2.5, 97.5]).round(3)
for k in ("old", "new"):
    neg = [q for q in TR if x(k, 0, q) < 0]; pos = [q for q in TR if x(k, 0, q) > 0]; oneg = [q for q in TR if x("old", 0, q) < 0]
    print(f"\n== {k}: W*-ahead {len(neg)}, C-ahead {len(pos)}"); 
    for n, qs in (("ahead", neg), ("behind", pos), ("old-parser ahead set", oneg), ("ahead w/o 286", [q for q in neg if q != 286]), ("train", TR), ("heldout", HE)): print(f"  {n:22s} n={len(qs)} W {rate(k,0,qs,'W'):.3f}->{rate(k,250,qs,'W'):.3f}  C {rate(k,0,qs,'C'):.3f}->{rate(k,250,qs,'C'):.3f}")
    d = np.array([rate(k, 250, [q], "W") - rate(k, 0, [q], "W") for q in HE]); print("  heldout W change %.3f" % d.mean(), ci(lambda b: d[b].mean(), 8), "heldout dx %.3f train dx %.3f" % (np.mean([x(k,250,q)-x(k,0,q) for q in HE]), np.mean([x(k,250,q)-x(k,0,q) for q in TR])))
    X = np.array([x(k, "pre", q) for q in TR]); Y = np.array([x(k, 250, q) - x(k, 0, q) for q in TR]); sl = lambda b: np.polyfit(X[b], Y[b], 1)[0]
    print("  slope dx~x_pre %.3f" % sl(np.arange(32)), ci(sl, 32)); W = np.array([rate(k,250,[q],"W")-rate(k,0,[q],"W") for q in TR]); X0 = np.array([x(k,0,q) for q in TR])
    print("  Spearman Wrise~x0 %.3f, ~x_pre %.3f" % (rho(W, X0), rho(W, X)), ci(lambda b: rho(W[b], X0[b]), 32, 2000), ci(lambda b: rho(W[b], X[b]), 32, 2000)); print("  ahead questions", neg)
