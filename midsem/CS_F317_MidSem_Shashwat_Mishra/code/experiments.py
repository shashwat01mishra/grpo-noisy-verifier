"""
Experiments for the mid-sem checkpoint. Writes results/*.json; plots.py draws the figures.

E0  Exact variance is correct:   exact_trcov vs Monte Carlo, every baseline, several eta.
E1  Result R1:                   with small steps, noise only rescales time by 1/(1-2 eta).
E2  Results R2/R3:               with large steps, which baseline degrades most as eta grows?
E3  GRPO's self-included mean:   slows learning by exactly 1/(1-1/k).
E4  Exact variance vs eta:       per-sample gradient variance of each baseline on a fixed policy.
"""
import json, time
import numpy as np
from noisy_grpo import (Testbed, train, steps_to_threshold, exact_trcov, mc_trcov)

SEEDS = range(20)
ETAS = [0.0, 0.1, 0.2, 0.3, 0.4]
out = {}
t0 = time.time()


def snapshot_policy(env, pass_rates):
    """Logits that put probability p_s on the correct answer and spread the rest evenly."""
    theta = np.zeros((env.S, env.A))
    for s, p in enumerate(pass_rates):
        theta[s, env.correct[s]] = np.log(p / (1 - p) * (env.A - 1))
    return theta


# ---- E0: exact vs Monte Carlo ------------------------------------------------
env = Testbed()
theta = snapshot_policy(env, np.linspace(0.05, 0.9, env.S))
e0 = []
for eta in (0.0, 0.2, 0.4):
    for kind in ("none", "moving_avg", "critic", "group_loo", "oracle"):
        ex, _ = exact_trcov(kind, theta, env, eta, k=4)
        mc, _ = mc_trcov(kind, theta, env, eta, k=4, n=400_000, seed=1)
        e0.append(dict(eta=eta, kind=kind, exact=ex, mc=mc, rel_err=abs(mc - ex) / ex))
out["E0"] = e0
print("E0 max relative error exact vs MC:", max(r["rel_err"] for r in e0), f"({time.time()-t0:.0f}s)")

# ---- E1: R1 time-rescaling (small steps) --------------------------------------
e1 = {}
for eta in [0.0, 0.1, 0.2, 0.3]:
    curves = np.array([train("group_loo", eta, k=4, lr=0.1, steps=1200, seed=s, log_every=5)
                       for s in SEEDS])
    e1[str(eta)] = dict(mean=curves.mean(0).tolist(), se=(curves.std(0) / np.sqrt(len(SEEDS))).tolist())
out["E1"] = dict(log_every=5, lr=0.1, k=4, arm="group_loo", curves=e1)
t80 = {}
for eta in [0.0, 0.1, 0.2, 0.3]:
    ts = [steps_to_threshold("group_loo", eta, k=4, lr=0.1, seed=s, max_steps=4000) for s in SEEDS]
    t80[str(eta)] = dict(mean=float(np.mean(ts)), se=float(np.std(ts) / np.sqrt(len(ts))))
out["E1"]["t80"] = t80
print("E1 done", {e: round(v["mean"] / t80["0.0"]["mean"], 3) for e, v in t80.items()}, f"({time.time()-t0:.0f}s)")

# ---- E2: baselines under noise (large steps), k = 2 and k = 4 -----------------
e2 = {}
for k in (2, 4):
    e2[str(k)] = {}
    for arm in ("none", "moving_avg", "critic", "group_loo"):
        e2[str(k)][arm] = {}
        for eta in ETAS:
            ts = np.array([steps_to_threshold(arm, eta, k=k, lr=1.0, seed=s, max_steps=3000)
                           for s in SEEDS], dtype=float)
            ok = ~np.isnan(ts)
            e2[str(k)][arm][str(eta)] = dict(
                median=float(np.nanmedian(ts)) if ok.any() else None,
                mean=float(np.nanmean(ts)) if ok.any() else None,
                se=float(np.nanstd(ts) / np.sqrt(ok.sum())) if ok.sum() > 1 else None,
                q25=float(np.nanpercentile(ts, 25)) if ok.any() else None,
                q75=float(np.nanpercentile(ts, 75)) if ok.any() else None,
                reached=int(ok.sum()), n=len(ts))
        print(f"E2 k={k} {arm}:", [e2[str(k)][arm][str(e)]["median"] for e in ETAS], f"({time.time()-t0:.0f}s)")
out["E2"] = dict(lr=1.0, threshold=0.8, max_steps=3000, results=e2)

# ---- E3: GRPO self-included mean vs leave-one-out (small steps) ---------------
e3 = {}
for k in (2, 4, 8):
    loo = [steps_to_threshold("group_loo", 0.0, k=k, lr=0.1, seed=s, max_steps=4000) for s in SEEDS]
    gm = [steps_to_threshold("group_mean", 0.0, k=k, lr=0.1, seed=s, max_steps=4000) for s in SEEDS]
    e3[str(k)] = dict(loo=float(np.mean(loo)), grpo_mean=float(np.mean(gm)),
                      ratio=float(np.mean(gm) / np.mean(loo)), predicted=1 / (1 - 1 / k))
out["E3"] = e3
print("E3", {k: (round(v["ratio"], 3), round(v["predicted"], 3)) for k, v in e3.items()})

# ---- E4: exact variance vs eta on the snapshot policy ------------------------
etas = np.round(np.arange(0, 0.451, 0.025), 3)
e4 = {"eta": etas.tolist()}
for kind, k in (("none", 4), ("moving_avg", 4), ("critic", 4), ("oracle", 4),
                ("group_loo", 2), ("group_loo", 4), ("group_loo", 8)):
    name = kind if kind != "group_loo" else f"group_loo_k{k}"
    tr, sig = zip(*[exact_trcov(kind, theta, env, e, k=k) for e in etas])
    e4[name] = dict(trcov=list(tr), signal=list(sig))
out["E4"] = e4

json.dump(out, open("results/results.json", "w"), indent=1)
print(f"saved results/results.json ({time.time()-t0:.0f}s)")
