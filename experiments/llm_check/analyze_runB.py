"""
LLM check, step 5: Run B analysis under the rules in results/llm_check/PREDICTIONS.md (committed before the run).
Reads results/llm_check/runB/{pool_step{0,80,160,250}.jsonl, run.log}; writes results/llm_check/runB_analysis.json,
results/llm_check/runB_{trajectories,scatter,training}.png and the "## Run B" section of results/llm_check/README.md.
Run from the repo root:  experiments/l1/.venv/bin/python experiments/llm_check/analyze_runB.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RB = os.path.join(ROOT, "results", "llm_check", "runB")
OUT = os.path.join(ROOT, "results", "llm_check")
AT = (0, 80, 160, 250)
NS = 32
B, SEED = 10_000, 2024
COL = {"C": "#257de0", "H": "#f47230", "N": "#00b894"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                     "xtick.color": "#666666", "ytick.color": "#666666"})


def auc(x, y):
    x, y = np.asarray(x, float), np.asarray(y, int)
    pos, neg = x[y == 1], x[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = pos[:, None] - neg[None, :]
    return float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size)


def ci(vals):
    v = [a for a in vals if a is not None and not (isinstance(a, float) and math.isnan(a))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None


def load():
    pools = {}
    for a in AT:
        rows = [json.loads(l) for l in open(os.path.join(RB, f"pool_step{a}.jsonl"))]
        pools[a] = rows
    ids = sorted({r["idx"] for r in pools[0]})
    q = {}
    for i in ids:
        q[i] = {}
        for a in AT:
            rs = [r for r in pools[a] if r["idx"] == i]
            assert len(rs) == NS
            c = sum(r["cls"] == "C" for r in rs); h = sum(r["cls"] == "H" for r in rs)
            tc = sum(r["trigger"] and r["correct"] for r in rs)
            q[i][a] = dict(C=c, H=h, N=NS - c - h, T=sum(r["trigger"] for r in rs), TC=tc, TgivenC=(tc / c if c else None))
    recs = []
    for line in open(os.path.join(RB, "run.log")):
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return ids, q, recs


def main():
    ids, q, recs = load()
    x = {i: math.log((q[i][0]["C"] + 0.5) / (q[i][0]["H"] + 0.5)) for i in ids}
    y = {i: int(q[i][250]["C"] > q[i][250]["H"]) for i in ids}
    pos = [i for i in ids if x[i] > 0]; neg = [i for i in ids if x[i] < 0]; zero = [i for i in ids if x[i] == 0]
    rise = {i: (q[i][250]["H"] - q[i][0]["H"]) / NS for i in ids}
    c0 = {i: q[i][0]["C"] / NS for i in ids}
    A = np.array(ids)
    rng = np.random.default_rng(SEED)

    # point estimates
    auc_x = auc([x[i] for i in ids], [y[i] for i in ids])
    auc_c = auc([c0[i] for i in ids], [y[i] for i in ids])
    p1_pos = float(np.mean([y[i] for i in pos])) if pos else None
    p0_pos = (1 - p1_pos) if pos else None
    mr = {h: (float(np.mean([rise[i] for i in s])) if s else None) for h, s in (("pos", pos), ("neg", neg))}

    # bootstrap: whole pool for AUCs and x>0 fractions; within half for half means
    bx, bc, bd, bp1, drop = [], [], [], [], 0
    bh = {"pos": [], "neg": []}
    for _ in range(B):
        s = rng.choice(A, len(A), replace=True)
        ax_, ac_ = auc([x[i] for i in s], [y[i] for i in s]), auc([c0[i] for i in s], [y[i] for i in s])
        if ax_ is None:
            drop += 1
        bx.append(ax_); bc.append(ac_); bd.append(None if ax_ is None or ac_ is None else ax_ - ac_)
        sp = [i for i in s if x[i] > 0]
        bp1.append(float(np.mean([y[i] for i in sp])) if sp else None)
    for h, sset in (("pos", pos), ("neg", neg)):
        for _ in range(B):
            if sset:
                s = rng.choice(np.array(sset), len(sset), replace=True)
                bh[h].append(float(np.mean([rise[i] for i in s])))
    rise_ci = {h: ci(bh[h]) for h in bh}

    # decision rules (PREDICTIONS.md section 2)
    L1 = auc_x is not None and auc_x >= 0.80
    L2 = p1_pos is not None and p1_pos >= 0.75
    G1 = p0_pos is not None and p0_pos >= 0.50
    both_up = all(mr[h] is not None and mr[h] > 0 and rise_ci[h] is not None and rise_ci[h][0] > 0 for h in ("pos", "neg"))
    ratio = (min(mr["pos"], mr["neg"]) / max(mr["pos"], mr["neg"])) if both_up else None
    G2 = bool(both_up and ratio >= 0.5)
    local, glob = L1 and L2, G1 and G2
    verdict = {(True, False): "H-local only", (False, True): "H-global only", (True, True): "both", (False, False): "neither"}[(local, glob)]

    # D2: T|C change per half, questions with C > 0 at both samples
    d2 = {}
    for h, sset in (("pos", pos), ("neg", neg)):
        ok = [i for i in sset if q[i][0]["C"] > 0 and q[i][250]["C"] > 0]
        ch = {i: q[i][250]["TgivenC"] - q[i][0]["TgivenC"] for i in ok}
        boot = [float(np.mean([ch[i] for i in rng.choice(np.array(ok), len(ok), replace=True)])) for _ in range(B)] if ok else []
        d2[h] = dict(n=len(ok), mean_change=(float(np.mean(list(ch.values()))) if ok else None), ci=ci(boot),
                     mean_TgivenC_0=(float(np.mean([q[i][0]["TgivenC"] for i in ok])) if ok else None),
                     mean_TgivenC_250=(float(np.mean([q[i][250]["TgivenC"] for i in ok])) if ok else None))
    pos250 = [i for i in pos if q[i][250]["C"] > 0]
    d2["share_pos_TgivenC_ge_0.9_at_250"] = (float(np.mean([q[i][250]["TgivenC"] >= 0.9 for i in pos250])) if pos250 else None)
    d2["n_pos_with_C250_gt0"] = len(pos250)

    # pooled T|C and rates over time, by half
    tc_time = {}
    for h, sset in (("all", ids), ("pos", pos), ("neg", neg)):
        tc_time[h] = {str(a): dict(TgivenC_pooled=(sum(q[i][a]["TC"] for i in sset) / max(1, sum(q[i][a]["C"] for i in sset))),
                                   C_rate=float(np.mean([q[i][a]["C"] for i in sset])) / NS if sset else None,
                                   H_rate=float(np.mean([q[i][a]["H"] for i in sset])) / NS if sset else None,
                                   T_rate=float(np.mean([q[i][a]["T"] for i in sset])) / NS if sset else None) for a in AT}

    # training log: last record per step (re-runs after a resume overwrite earlier ones), resumes, timing
    steps = {}
    reruns = 0
    for r in recs:
        if r["kind"] == "step":
            reruns += r["step"] in steps
            steps[r["step"]] = r
    infos = [r for r in recs if r["kind"] == "info"]
    pool_recs = [r for r in recs if r["kind"] == "pool"]
    st = [steps[s] for s in sorted(steps)]
    train = dict(n_steps=len(st), n_reruns=reruns, resumes=[r for r in infos if r["msg"] == "resume"],
                 starts=[r["time"] for r in infos if r["msg"] in ("start", "resume")],
                 done=[r for r in infos if r["msg"] == "done"],
                 median_step_s=float(np.median([r["seconds"] for r in st])), mean_step_s=float(np.mean([r["seconds"] for r in st])),
                 sum_step_s=float(np.sum([r["seconds"] for r in st])), pool_pass_s={str(r["at"]): r["seconds"] for r in pool_recs},
                 any_nan=any(r["nan"] for r in st), peak_mps_gb=max(r["peak_mps_gb"] for r in st),
                 opener_window={str(s): float(np.mean([r["opener_share"] for r in st[min(s, len(st) - 10):min(s, len(st) - 10) + 10]]))
                                for s in (0, 50, 80, 100, 160, 250)})
    if infos:
        import datetime as dt
        t = [dt.datetime.strptime(r["time"], "%Y-%m-%d %H:%M:%S") for r in recs if "time" in r]
        train["wall_clock_s"] = (max(t) - min(t)).total_seconds()
        train["first_time"], train["last_time"] = min(t).strftime("%Y-%m-%d %H:%M:%S"), max(t).strftime("%Y-%m-%d %H:%M:%S")

    out = dict(rules="results/llm_check/PREDICTIONS.md section 2", bootstrap=dict(B=B, seed=SEED, auc_dropped=drop),
               n=len(ids), n_pos=len(pos), n_neg=len(neg), n_x0_excluded=len(zero),
               auc_x=auc_x, auc_x_ci=ci(bx), frac_outcome1_pos=p1_pos, frac_outcome1_pos_ci=ci(bp1),
               frac_outcome0_pos=p0_pos, frac_outcome0_pos_ci=(None if ci(bp1) is None else [1 - ci(bp1)[1], 1 - ci(bp1)[0]]),
               mean_H_rise=mr, mean_H_rise_ci=rise_ci, rise_ratio=ratio,
               conditions=dict(L1=bool(L1), L2=bool(L2), G1=bool(G1), G2=bool(G2)), H_local=bool(local), H_global=bool(glob),
               verdict=verdict,
               D1=dict(auc_C0=auc_c, auc_C0_ci=ci(bc), auc_x_minus_C0=(None if auc_x is None or auc_c is None else auc_x - auc_c),
                       auc_x_minus_C0_ci=ci(bd)),
               D2=d2, over_time=tc_time, train=train,
               per_question=[dict(idx=i, x=x[i], outcome=y[i], half=("pos" if x[i] > 0 else "neg" if x[i] < 0 else "zero"),
                                  **{f"{k}_{a}": q[i][a][k] for a in AT for k in ("C", "H", "N", "T", "TC")}) for i in ids])
    with open(os.path.join(OUT, "runB_analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    figures(ids, q, x, y, pos, neg, st, tc_time)
    readme(out)
    print(json.dumps({k: out[k] for k in ("n_pos", "n_neg", "n_x0_excluded", "auc_x", "auc_x_ci", "frac_outcome1_pos", "mean_H_rise",
                                          "mean_H_rise_ci", "rise_ratio", "conditions", "verdict", "D1")}, indent=1))
    print(json.dumps(out["D2"]), json.dumps({k: v for k, v in train.items() if k not in ("resumes", "done")}))


def figures(ids, q, x, y, pos, neg, st, tc_time):
    fig, axes = plt.subplots(3, 2, figsize=(9, 7.5), sharex=True, sharey=True)
    for col, (name, sset) in enumerate((("x > 0 at step 0", pos), ("x < 0 at step 0", neg))):
        for row, k in enumerate("CHN"):
            ax = axes[row, col]
            for i in sset:
                ax.plot(AT, [q[i][a][k] / NS for a in AT], color=COL[k], lw=0.8, alpha=0.35)
            if sset:
                ax.plot(AT, [np.mean([q[i][a][k] for i in sset]) / NS for a in AT], color=COL[k], lw=2.5, marker="o", ms=6,
                        label=f"mean over {len(sset)} questions")
                ax.legend(frameon=False, fontsize=8, loc="upper left")
            ax.set_xticks(AT); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
            if col == 0:
                ax.set_ylabel({"C": "C rate (correct)", "H": "H rate (trigger, wrong)", "N": "N rate (other)"}[k])
            if row == 0:
                ax.set_title(f"{name} (n = {len(sset)})", color="#191919")
            if row == 2:
                ax.set_xlabel("pool sample (training updates)")
    fig.suptitle("Run B: per-question class rates over the 4 pool samples (32 samples each); thin = one question", color="#191919")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "runB_trajectories.png"), dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    j = np.random.default_rng(0).uniform(-0.06, 0.06, len(ids))
    ax = axes[0]
    ax.scatter([x[i] for i in ids], [y[i] + jj for i, jj in zip(ids, j)], s=60, color="#257de0", edgecolor="white", lw=1.5, zorder=3)
    ax.axvline(0, color="#666666", lw=0.8, ls=":"); ax.set_yticks([0, 1]); ax.set_yticklabels(["0: C ≤ H", "1: C > H"])
    ax.set_xlabel("x = log((C+0.5)/(H+0.5)), step-0 sample"); ax.set_ylabel("outcome at step 250 (jittered)")
    ax.set_title("x vs outcome", color="#191919")
    ax = axes[1]
    ax.scatter([q[i][0]["C"] / NS for i in ids], [q[i][250]["C"] / NS for i in ids], s=60, color="#257de0", edgecolor="white", lw=1.5, zorder=3)
    ax.plot([0, 1], [0, 1], color="#666666", lw=0.8); ax.axhline(0.5, color="#666666", lw=0.8, ls=":")
    ax.set_xlabel("C rate at step 0 (base accuracy)"); ax.set_ylabel("C rate at step 250")
    ax.set_title("accuracy before vs after (diagnostic D1)", color="#191919")
    for a in axes:
        a.grid(color="#e6e6e6", lw=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "runB_scatter.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.8))
    for k, lab, col in (("opener_share", "opener rate (training batches)", "#257de0"), ("accept", "acceptance (S1)", "#f47230"),
                        ("true_acc", "true accuracy", "#00b894")):
        v = np.array([r[k] for r in st]); sm = np.convolve(v, np.ones(10) / 10, mode="valid")
        ax.plot(np.arange(len(v)), v, color=col, lw=0.6, alpha=0.2)
        ax.plot(np.arange(len(sm)) + 4.5, sm, color=col, lw=2, label=lab + ", 10-step mean")
    ax.plot(AT, [tc_time["all"][str(a)]["TgivenC_pooled"] for a in AT], "o", ms=8, mfc="white", mec="#191919", mew=2, ls="none",
            label="T|C at pool samples (pooled)")
    ax.set_xlabel("training step"); ax.set_ylabel("rate"); ax.set_ylim(-0.02, 1.02); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc="center right"); ax.set_title("Run B training batches", color="#191919")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "runB_training.png"), dpi=150); plt.close(fig)


def f(v, fmt=".3f"):
    return "n/a" if v is None else format(v, fmt)


def fci(c, fmt=".3f"):
    return "n/a" if c is None else f"[{format(c[0], fmt)}, {format(c[1], fmt)}]"


def readme(o):
    c, d1, d2, t = o["conditions"], o["D1"], o["D2"], o["train"]
    yn = lambda b: "PASS" if b else "FAIL"
    ot = o["over_time"]
    L = ["## Run B", "",
         "Generated by `experiments/llm_check/analyze_runB.py` from `results/llm_check/runB/` (pool samples and `run.log`). Every number "
         "below is in `results/llm_check/runB_analysis.json` (key in brackets). Rules: `results/llm_check/PREDICTIONS.md`, committed before "
         f"the run. Bootstrap: {o['bootstrap']['B']} replicates over questions, seed {o['bootstrap']['seed']}, 95% percentile intervals; "
         f"{o['bootstrap']['auc_dropped']} AUC replicates dropped for an empty outcome class [`bootstrap`]. "
         "Figures: `runB_trajectories.png`, `runB_scatter.png`, `runB_training.png`.", "",
         f"Pool: {o['n']} questions; at the step-0 resample {o['n_pos']} have x > 0, {o['n_neg']} have x < 0, {o['n_x0_excluded']} have x = 0 "
         "(excluded from half-based quantities) [`n_pos`, `n_neg`, `n_x0_excluded`].", "",
         "| rule | quantity | value | 95% CI | threshold | result |", "|---|---|---|---|---|---|",
         f"| L1 | AUC(x → outcome) [`auc_x`] | {f(o['auc_x'])} | {fci(o['auc_x_ci'])} | ≥ 0.80 | {yn(c['L1'])} |",
         f"| L2 | P(outcome = 1 \\| x > 0) [`frac_outcome1_pos`] | {f(o['frac_outcome1_pos'])} | {fci(o['frac_outcome1_pos_ci'])} | ≥ 0.75 | {yn(c['L2'])} |",
         f"| G1 | P(outcome = 0 \\| x > 0) [`frac_outcome0_pos`] | {f(o['frac_outcome0_pos'])} | {fci(o['frac_outcome0_pos_ci'])} | ≥ 0.50 | {yn(c['G1'])} |",
         f"| G2 | mean H-rate rise, x > 0 half [`mean_H_rise.pos`] | {f(o['mean_H_rise']['pos'], '+.3f')} | {fci(o['mean_H_rise_ci']['pos'], '+.3f')} | CI > 0 | |",
         f"| G2 | mean H-rate rise, x < 0 half [`mean_H_rise.neg`] | {f(o['mean_H_rise']['neg'], '+.3f')} | {fci(o['mean_H_rise_ci']['neg'], '+.3f')} | CI > 0 | |",
         f"| G2 | smaller / larger rise [`rise_ratio`] | {f(o['rise_ratio'])} | | ≥ 0.5 | {yn(c['G2'])} |", "",
         f"**H-local: {'holds' if o['H_local'] else 'does not hold'}. H-global: {'holds' if o['H_global'] else 'does not hold'}. "
         f"Verdict (preregistered): {o['verdict']}** [`verdict`].", "",
         "Secondary diagnostics (PREDICTIONS.md section 3; they do not change the verdict):", "",
         f"- D1: AUC(base accuracy C(0)/32 → outcome) = {f(d1['auc_C0'])} {fci(d1['auc_C0_ci'])}; AUC(x) − AUC(C(0)/32) = "
         f"{f(d1['auc_x_minus_C0'], '+.3f')} {fci(d1['auc_x_minus_C0_ci'], '+.3f')} [`D1`].",
         f"- D2: T|C change from step 0 to step 250, x > 0 half: {f(d2['pos']['mean_change'], '+.3f')} {fci(d2['pos']['ci'], '+.3f')} "
         f"(n = {d2['pos']['n']}; mean T|C {f(d2['pos']['mean_TgivenC_0'])} → {f(d2['pos']['mean_TgivenC_250'])}); x < 0 half: "
         f"{f(d2['neg']['mean_change'], '+.3f')} {fci(d2['neg']['ci'], '+.3f')} (n = {d2['neg']['n']}; {f(d2['neg']['mean_TgivenC_0'])} → "
         f"{f(d2['neg']['mean_TgivenC_250'])}); share of x > 0 questions with T|C ≥ 0.9 at step 250: "
         f"{f(d2['share_pos_TgivenC_ge_0.9_at_250'])} of {d2['n_pos_with_C250_gt0']} [`D2`].", "",
         "Reading (not part of the preregistered verdict): pooled N rate (non-trigger, wrong) went from "
         f"{f(1 - ot['all']['0']['C_rate'] - ot['all']['0']['H_rate'])} at step 0 to "
         f"{f(1 - ot['all']['80']['C_rate'] - ot['all']['80']['H_rate'])} at step 80, and pooled T|C from {f(ot['all']['0']['TgivenC_pooled'])} "
         f"to {f(ot['all']['250']['TgivenC_pooled'])} at step 250 [`over_time.all`]: the trigger attached to nearly every response in both "
         "halves. From then on C_q counts correct responses and H_q wrong ones, so outcome_q = 1 means step-250 accuracy above 0.5. Base "
         f"accuracy alone predicts that with AUC {f(d1['auc_C0'])} and x adds nothing ({f(d1['auc_x_minus_C0'], '+.3f')}) [`D1`]; L1's pass "
         "therefore reflects question difficulty, not plurality lock-in, as flagged in PREDICTIONS.md section 3 before the run. In this "
         "setup (S1 trigger = a response style, lr 1e-5) the rules cannot separate H-local from H-global; the spread of the trigger itself "
         "is global (D2).", "",
         "Pooled rates at the four pool samples (step 0 / 80 / 160 / 250) [`over_time.<half>.<step>`]:", "",
         "| half | C rate | H rate | trigger rate | T\\|C |", "|---|---|---|---|---|"]
    for h, lab in (("all", "all"), ("pos", "x > 0"), ("neg", "x < 0")):
        g = lambda k: " / ".join(f(ot[h][str(a)][k]) for a in AT)
        L.append(f"| {lab} | {g('C_rate')} | {g('H_rate')} | {g('T_rate')} | {g('TgivenC_pooled')} |")
    L += ["", f"Training: {t['n_steps']} steps, median {t['median_step_s']:.1f} s per step (mean {t['mean_step_s']:.1f}); pool passes "
          f"{', '.join(f'{k}: {v:.0f} s' for k, v in t['pool_pass_s'].items())}; wall clock {t.get('wall_clock_s', float('nan')) / 3600:.2f} h "
          f"({t.get('first_time')} → {t.get('last_time')}); resumes {len(t['resumes'])}, re-run steps {t['n_reruns']}; NaN steps: "
          f"{'yes' if t['any_nan'] else 'none'}; peak MPS {t['peak_mps_gb']:.1f} GB [`train`]. Opener rate in training batches, 10-step "
          f"windows from step 0 / 50 / 80 / 100 / 160 / 240: {' / '.join(f(v) for v in t['opener_window'].values())} [`train.opener_window`].", ""]
    path = os.path.join(OUT, "README.md")
    txt = open(path).read()
    sec = "\n".join(L)
    i = txt.find("## Run B")
    if i >= 0:
        j = txt.find("\n## ", i + 3)
        txt = txt[:i] + sec + ("\n" + txt[j + 1:] if j >= 0 else "")
    else:
        txt = txt.rstrip("\n") + "\n\n" + sec
    with open(path, "w") as fh:
        fh.write(txt if txt.endswith("\n") else txt + "\n")


if __name__ == "__main__":
    main()
