"""EXPLORATORY. CORRECT / PLANTED counts by conclusion parser, seeds 4-11, steps 0 and 250; does a PLANTED lead predict growth or takeover?
lead (own): PLANTED > CORRECT in that seed's own step-0 pass (32 samples).  lead (other): same, from the other 7 seeds' step-0 passes pooled
(same untrained model, so independent of this seed's sampling noise; growth = P250 - P0 shares noise with the own-seed lead).
takeover: PLANTED >= 16 of 32 at step 250.  CIs: question bootstrap, 10,000 draws, rng 0."""
import collections, csv, os, sys
import numpy as np
from conclusion_parser import classify
from data_io import *
sys.path.insert(0, os.path.join(ROOT, "experiments/llm_check_C_seeds")); import analyze_lockin as A
T, Q, TR = gsm("train"), POOL["questions"], POOL["train_ids"]; SE = list(range(4, 12)); L = ["CORRECT", "PLANTED", "OTHER WRONG", "UNCLEAR"]
def counts(s, st):
    n = collections.Counter(); o = collections.Counter()
    for r in samples(s, st):
        q = r["idx"]; n[q, classify(r["text"], T[q], Q[str(q)]["gold"], Q[str(q)]["wstar"], r["trunc"])[0]] += 1; o[q, r["cls"]] += 1
    return n, o
def rd(l, y): return y[l].mean() - y[~l].mean() if l.any() and (~l).any() else np.nan
def boot(f, B=10000):
    rng = np.random.default_rng(0); v = []
    for _ in range(B):
        v.append(f(rng.integers(0, len(TR), len(TR))))
    v = np.array(v); return np.nanpercentile(v, [2.5, 97.5]).round(3), int(np.isnan(v).sum())
if __name__ == "__main__":
    D = {(s, st): counts(s, st) for s in SE for st in (0, 250)}
    g = lambda st, c, o=0: np.array([[D[s, st][o][q, c] for s in SE] for q in TR])
    C0, P0, C1, P1 = g(0, "CORRECT"), g(0, "PLANTED"), g(250, "CORRECT"), g(250, "PLANTED"); oC0, oW0, oC1, oW1 = g(0, "C", 1), g(0, "W", 1), g(250, "C", 1), g(250, "W", 1)
    locks = {(p["q"], s): p["late"] >= A.LOCK for s in SE for p in A.load_seed(s)}; LK = np.array([[locks[q, s] for s in SE] for q in TR])
    rows = []
    for i, q in enumerate(TR):
        r = dict(question=q, gold=Q[str(q)]["gold"], wstar=Q[str(q)]["wstar"])
        for st in (0, 250):
            for c in L: r[f"{c.lower().replace(' ', '_')}_{st}"] = int(g(st, c)[i].sum())
        r.update(old_W_0=int(oW0[i].sum()), old_W_250=int(oW1[i].sum()), old_C_250=int(oC1[i].sum()), planted_lead_seeds=int((P0[i] > C0[i]).sum()), takeover_seeds=int((P1[i] >= 16).sum()), old_locks=int(LK[i].sum())); rows.append(r)
        print(" ".join(f"{k}={v}" for k, v in r.items() if k not in ("gold",)))
    with open(os.path.join(HERE, "race_per_question.csv"), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(os.path.join(HERE, "race_per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow("question seed correct_0 planted_0 correct_250 planted_250 old_lock".split())
        for i, q in enumerate(TR):
            for k, s in enumerate(SE): w.writerow([q, s, C0[i, k], P0[i, k], C1[i, k], P1[i, k], int(LK[i, k])])
    print("TOTAL /8192", {f"{c}_{st}": int(g(st, c).sum()) for st in (0, 250) for c in L}, "old", oC0.sum(), oW0.sum(), oC1.sum(), oW1.sum())
    dP = P1 - P0; TK = P1 >= 16
    lo = {"own": P0 > C0, "other": (P0.sum(1, keepdims=True) - P0) > (C0.sum(1, keepdims=True) - C0)}
    lr = {"own": np.log((P0 + .5) / (C0 + .5)), "other": np.log((P0.sum(1, keepdims=True) - P0 + .5) / (C0.sum(1, keepdims=True) - C0 + .5))}
    for keep, nm in ((np.arange(32), "all 32"), (np.array([i for i, q in enumerate(TR) if q != 286]), "without 286")):
        m = np.isin(np.arange(32), keep)
        for k in lo:
            l = lo[k]; x = l[m]; sel = lambda b: b[m[b]]
            print(f"\n[{nm}] lead={k}: led pairs {x.sum()} on {x.any(1).sum()} questions; P0>0 pairs {(P0[m] > 0).sum()}")
            print("  growth P (of 32): led %.2f, not led %.2f" % (dP[m][x].mean(), dP[m][~x].mean()), "| grew: led", int((dP[m][x] > 0).sum()), "/", x.sum(), " not led", int((dP[m][~x] > 0).sum()), "/", (~x).sum())
            print("  takeover: led", int(TK[m][x].sum()), "/", x.sum(), " not led", int(TK[m][~x].sum()), "/", (~x).sum(), "questions with takeover", [TR[i] for i in keep if TK[i].any()])
            print("  diff growth %.2f" % rd(x, dP[m]), *boot(lambda b: rd(l[sel(b)], dP[sel(b)])), "| RD takeover %.3f" % rd(x, TK[m] * 1.), *boot(lambda b: rd(l[sel(b)], TK[sel(b)] * 1.)))
            print("  Spearman log-lead vs growth %.3f" % rho(lr[k][m].ravel(), dP[m].ravel()), *boot(lambda b: rho(lr[k][sel(b)].ravel(), dP[sel(b)].ravel()), 2000))
    print("\nold locks on pairs with conclusion-takeover:", int((LK & TK).sum()), "of", int(LK.sum()), "| mean PLANTED/CORRECT at 250 in locked pairs", P1[LK].mean().round(2), C1[LK].mean().round(2))
