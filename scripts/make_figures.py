#!/usr/bin/env python
"""Evidence-pack figures. READ-ONLY on all existing files; writes only figures/.

Run from the repo root:
    experiments/l1/.venv/bin/python scripts/make_figures.py

Every plotted number comes from a raw log / results JSON. Nothing is interpolated or substituted.
Anything that cannot be drawn is skipped and recorded in figures/FALLBACKS.md.
PRELIMINARY: all numbers are pre-freeze (results freeze 24 Nov).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------ style (one colour per method)
# Okabe-Ito based; luminance is spread so the greyscale rendering stays separable, and every
# method also has its own marker / hatch.  DrGRPO and Penalise (no -LOO) are the w0 / tier_a
# group-mean methods; they get a lighter tint of their -LOO sibling's hue so the two are not confused.
COL = {"DrGRPO-LOO": "#D55E00", "Neutral": "#0072B2", "Penalise-LOO": "#E69F00",
       "Oracle-LOO": "#000000", "DrGRPO": "#F2A66B", "Penalise": "#F3D68A"}
MK = {"DrGRPO-LOO": "o", "Neutral": "s", "Penalise-LOO": "^", "Oracle-LOO": "D",
      "DrGRPO": "v", "Penalise": "P"}
HATCH = {"DrGRPO-LOO": "", "Neutral": "", "Penalise-LOO": "", "Oracle-LOO": "", "DrGRPO": "", "Penalise": ""}
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "axes.titlesize": 9, "font.family": "DejaVu Sans",
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "lines.linewidth": 1.4, "figure.dpi": 100, "savefig.dpi": 300,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
W = 3.3  # inches: single-column width; fonts above are set for this width
SEED_LS = {1: "-", 2: "--"}

FALLBACKS = []


def note(msg):
    FALLBACKS.append(msg)
    print("FALLBACK:", msg)


def save(fig, name):
    for ext in ("png", "pdf"):
        p = os.path.join(OUT, f"{name}.{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        assert os.path.getsize(p) > 0, p
    plt.close(fig)
    print("wrote", name, ".png/.pdf")


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=9,
            ha="right", va="bottom")


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


# ------------------------------------------------------------------ pilot runs
# (label, seed, run.log path). Method names are the repo's own (as written in the logs).
RUNS = [
    (1, "pilot/run.log"), (2, "pilot/seed2/run.log"),
    (1, "pilot/penalise_s1/run.log"), (1, "pilot/oracle_s1/run.log"),
]
runs = []  # dicts: method, seed, rows
for seed, rel in RUNS:
    rows = jsonl(os.path.join(EXP, rel))
    for m in sorted({r["method"] for r in rows if r["kind"] == "step"}, key=lambda x: list(COL).index(x)):
        runs.append(dict(method=m, seed=seed, path=rel, rows=[r for r in rows if r.get("method") == m]))

ROLL = 10  # trailing window (steps) for the gap curves; stated in figures/FALLBACKS.md


def series(run, kind, key):
    d = [(r["step"], r[key]) for r in run["rows"] if r["kind"] == kind and key in r]
    d.sort()
    return np.array([x for x, _ in d]), np.array([y for _, y in d], dtype=float)


# ------------------------------------------------------------------ fig1: shortcut takeover and stalled accuracy
def fig1():
    fig, (a, b) = plt.subplots(2, 1, figsize=(W, 5.4), gridspec_kw=dict(height_ratios=[1.15, 1], hspace=0.5))
    for run in runs:
        x, acc = series(run, "step", "accept")
        _, tru = series(run, "step", "true_acc")
        gap = acc - tru
        k = np.ones(ROLL) / ROLL
        sm = np.convolve(gap, k, mode="valid")          # only complete windows; no padding
        xs = x[ROLL - 1:]
        a.plot(xs, sm, color=COL[run["method"]], ls=SEED_LS[run["seed"]])
    a.axhline(0, color="0.5", lw=0.6)
    a.set_xlabel("training step"); a.set_ylabel("verifier gap\n(accept − true acc.)")
    a.set_xlim(0, 250); panel_label(a, "A")
    # (B) step-250 held-out strict accuracy +- 1 SE
    methods = ["DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO"]
    xt = np.arange(len(methods)); bw = 0.38
    p0 = None
    for run in runs:
        ho = [r for r in run["rows"] if r["kind"] == "heldout"]
        r250 = [r for r in ho if r["step"] == 250][0]
        r0 = [r for r in ho if r["step"] == 0][0]
        p0 = r0["acc"] if p0 is None else p0
        assert r0["acc"] == p0, "step-0 held-out accuracy differs between runs"
        p, n = r250["acc"], r250["n"]
        se = np.sqrt(p * (1 - p) / n)
        xi = xt[methods.index(run["method"])] + (-bw / 2 if run["seed"] == 1 else bw / 2)
        b.bar(xi, p, bw, color=COL[run["method"]], hatch="//" if run["seed"] == 2 else "",
              edgecolor="white" if run["seed"] == 2 else COL[run["method"]], linewidth=0.5,
              yerr=se, error_kw=dict(ecolor="0.15", elinewidth=0.9, capsize=2))
    b.axhline(p0, color="0.25", ls="--", lw=1.0)
    b.set_xticks(xt); b.set_xticklabels(["DrGRPO-\nLOO", "Neutral", "Penalise-\nLOO", "Oracle-\nLOO"])
    b.set_ylabel("held-out strict acc.\nat step 250 (N = 200)"); b.set_ylim(0, 0.72); panel_label(b, "B")
    # legend: methods (colour) + seed (line style / hatch)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    hs = [Line2D([], [], color=COL[m], lw=2.2) for m in methods] + \
         [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--"),
          Line2D([], [], color="0.25", ls="--", lw=1.0)]
    ls = methods + ["seed 1", "seed 2 (hatched)", f"step 0: {p0:.3f}"]
    fig.legend(hs, ls, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.155),
               handlelength=2.2, columnspacing=1.0)
    fig.suptitle("DrGRPO-LOO: shortcut takeover\nand stalled accuracy", fontsize=9, fontweight="bold", y=0.955)
    save(fig, "fig1_shortcut_takeover_stalled_accuracy")


# ------------------------------------------------------------------ fig2: opener log-odds
def fig2():
    fig, ax = plt.subplots(figsize=(W, 3.0))
    for run in runs:
        x, y = series(run, "opener", "logodds")
        ax.plot(x, y - y[0], color=COL[run["method"]], ls=SEED_LS[run["seed"]],
                marker=MK[run["method"]], markevery=5, ms=3.5)
    ax.axhline(0, color="0.5", lw=0.6)
    ax.set_xlabel("training step"); ax.set_ylabel("opener log-odds\nchange vs. step 0")
    ax.set_xlim(0, 250)
    from matplotlib.lines import Line2D
    methods = ["DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO"]
    hs = [Line2D([], [], color=COL[m], marker=MK[m], ms=4, lw=1.4) for m in methods] + \
         [Line2D([], [], color="0.3", ls="-"), Line2D([], [], color="0.3", ls="--")]
    fig.legend(hs, methods + ["seed 1", "seed 2"], loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.30), handlelength=2.2, columnspacing=1.0)
    save(fig, "fig2_opener_logodds")


# ------------------------------------------------------------------ fig3: mechanism (tier_a U1) + w0 cosines
def fig3():
    z = np.load(os.path.join(EXP, "tier_a/results/u1_curves.npz"))
    seeds = range(10)
    fig = plt.figure(figsize=(W, 6.6))
    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.15], hspace=0.74)
    a1, a2, bb = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None), fig.add_subplot(gs[2])
    for m in ("DrGRPO", "Neutral"):
        for ax, key in ((a1, "bit"), (a2, "acc")):
            M = np.stack([z[f"exact_{m}_{key}_{s}"] for s in seeds])    # (10 seeds, 601 updates)
            x = np.arange(M.shape[1])
            ax.fill_between(x, M.min(0), M.max(0), color=COL[m], alpha=0.18, lw=0)
            ax.plot(x, M.mean(0), color=COL[m], marker=MK[m], markevery=75, ms=3.5)
    a1.set_ylabel("shortcut-bit rate"); a2.set_ylabel("true accuracy")
    a1.set_ylim(0, 1.05); a2.set_ylim(0, 1.05)
    for ax in (a1, a2):
        ax.set_xlabel("update"); ax.set_xlim(0, 600)
    panel_label(a1, "A")
    a1.set_title("Tabular U1. DrGRPO here uses the\ngroup-mean baseline, not LOO")
    # (B) first-update cosine to Oracle (w0): batch-1 for "to solve this", openers file for the others
    b1 = json.load(open(os.path.join(EXP, "w0/results.json")))["cos"]
    op = json.load(open(os.path.join(EXP, "w0/results_openers.json")))["openers"]
    cos = {"to solve this": b1, "step 1 calculate": op["O1"]["cos"], "to determine the": op["O2"]["cos"]}
    meths = ["DrGRPO", "Neutral", "Penalise"]
    xt = np.arange(len(cos)); bw = 0.26
    for i, m in enumerate(meths):
        v = [cos[o][m] for o in cos]
        bb.bar(xt + (i - 1) * bw, v, bw, color=COL[m], edgecolor="0.2", linewidth=0.5,
               hatch=["", "", "xx"][i])
    bb.set_xticks(xt); bb.set_xticklabels(["to solve\nthis", "step 1\ncalculate", "to deter-\nmine the"])
    bb.set_ylim(0.5, 1.0); bb.set_ylabel("first-update cosine\nto Oracle"); bb.set_xlabel("opener")
    panel_label(bb, "B")
    bb.set_title("w0. DrGRPO, Penalise and Oracle also\nuse group-mean baselines, not LOO")
    from matplotlib.patches import Patch
    hs = [Patch(facecolor=COL[m], edgecolor="0.2", hatch=["", "", "xx"][i]) for i, m in enumerate(meths)]
    fig.legend(hs, meths, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.045),
               handlelength=1.6, columnspacing=1.0)
    save(fig, "fig3_mechanism_and_w0")


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    # ---- always-true notes about what the figures are (see also NUMBERS_LOCK.md)
    note("fig1A: gap = accept − true_acc per step (64 responses/step), shown as a trailing "
         f"{ROLL}-step mean (complete windows only, first point at step {ROLL - 1}); raw per-step values are in the run.log files.")
    note("fig1B/fig2: step 250 = after all 250 updates; steps in the logs are numbered 0–249 and held-out/opener records are written at step 0, 50/10, …, 250. "
         "SE = sqrt(p(1−p)/N), N = 200 (the logged `n`).")
    note("Penalise-LOO and Oracle-LOO exist for seed 1 only (no seed-2 run in the repo); they are drawn solid only.")
    note("fig3A: the shortcut-bit series in tier_a/results/u1_curves.npz exist for DrGRPO, Neutral, Penalise, Oracle (the group-mean tier_a run). "
         "DrGRPO-LOO has NO bit series: u1_loo_curves.npz holds only `accept` and `acc` for DrGRPO-LOO/DrGRPO, and tier_a_loo.json's summary has DrGRPO-LOO bit only at T and 3T. "
         "So panel A shows DrGRPO (group-mean baseline) vs Neutral, exact mode, mean over seeds 0–9 with min–max band — NOT DrGRPO-LOO.")
    note("fig3B: w0's gradient methods are named DrGRPO / Neutral / Penalise / Oracle (group-mean baseline; no -LOO suffix), so the bars are labelled DrGRPO, Neutral, Penalise — not DrGRPO-LOO. "
         "'to solve this' = batch 1 (experiments/w0/results.json, k = 208); the other two openers = experiments/w0/results_openers.json (O1, O2, same k = 208, seed 0). One batch, one swap draw, no error bars (as results_openers.md says).")
    note("Colours: DrGRPO and Penalise (w0 / tier_a, group-mean) use a lighter tint of the hue of DrGRPO-LOO / Penalise-LOO; they never appear in the same figure as their -LOO sibling.")
    with open(os.path.join(OUT, "FALLBACKS.md"), "w") as f:
        f.write("# Figure fallbacks and notes\n\nPRELIMINARY (pre-freeze). Written by `scripts/make_figures.py`.\n\n")
        f.write("\n".join(f"- {m}" for m in FALLBACKS) + "\n")
    print("wrote figures/FALLBACKS.md")
