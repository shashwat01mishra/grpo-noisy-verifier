#!/usr/bin/env python
"""Landscape figures for the end-sem deck. READ-ONLY on all existing files; writes only slides/fig/
and slides/data/zero_grad_steps.md.

Run from the repo root:
    experiments/l1/.venv/bin/python scripts/make_slide_figures.py

Sources (nothing interpolated or substituted):
  s8_u1.png         experiments/tier_a/results/u1_curves.npz (exact mode, seeds 0-9, group-mean baselines)
  s9_training.png   experiments/pilot/{run.log, seed2/run.log, penalise_s1/run.log, oracle_s1/run.log}
  s10_accuracy.png  the same run.log files ("heldout" records at step 0 and 250)
  s10_zero_grad.png the same run.log files ("step" records, field n_backward)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "slides", "fig")
DATA = os.path.join(ROOT, "slides", "data")
os.makedirs(OUT, exist_ok=True)
os.makedirs(DATA, exist_ok=True)

FONT = os.path.join(ROOT, "slides", "fonts", "Inter.ttf")
if os.path.exists(FONT):
    font_manager.fontManager.addfont(FONT)
    FAMILY = font_manager.FontProperties(fname=FONT).get_name()
else:
    FAMILY = "DejaVu Sans"

# Same method colours as scripts/make_figures.py (Okabe-Ito). Text stays in ink colours.
COL = {"DrGRPO-LOO": "#D55E00", "Neutral": "#0072B2", "Penalise-LOO": "#E69F00", "Oracle-LOO": "#000000",
       "DrGRPO": "#D55E00", "Penalise": "#E69F00", "Oracle": "#000000"}
MK = {"DrGRPO-LOO": "o", "Neutral": "s", "Penalise-LOO": "^", "Oracle-LOO": "D",
      "DrGRPO": "o", "Penalise": "^", "Oracle": "D"}
INK, MUTED, GRID, SURF = "#14213d", "#4a5568", "#dcdbd8", "#fbfaf7"
plt.rcParams.update({
    "font.family": FAMILY, "font.size": 19, "axes.labelsize": 19, "xtick.labelsize": 18,
    "ytick.labelsize": 18, "legend.fontsize": 18, "axes.titlesize": 19,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.9,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelcolor": INK, "text.color": INK, "lines.linewidth": 2.0,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "pdf.fonttype": 42,
})
SEED_LS = {1: "-", 2: (0, (5, 2.5))}


def save(fig, name):
    p = os.path.join(OUT, name + ".png")
    fig.savefig(p, dpi=150, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    assert os.path.getsize(p) > 0
    print("wrote", os.path.relpath(p, ROOT))


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


RUNS = [(1, "pilot/run.log"), (2, "pilot/seed2/run.log"), (1, "pilot/penalise_s1/run.log"), (1, "pilot/oracle_s1/run.log")]
ORDER = ["DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO"]
runs = []
for seed, rel in RUNS:
    rows = jsonl(os.path.join(EXP, rel))
    for m in [m for m in ORDER if any(r.get("method") == m and r["kind"] == "step" for r in rows)]:
        runs.append(dict(method=m, seed=seed, rel=rel, rows=[r for r in rows if r.get("method") == m]))


def series(run, kind, key):
    d = sorted((r["step"], r[key]) for r in run["rows"] if r["kind"] == kind and key in r)
    return np.array([x for x, _ in d]), np.array([y for _, y in d], dtype=float)


def method_legend(fig, methods, extra=(), y=-0.02):
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COL[m], marker=MK[m], ms=7, lw=2.2) for m in methods]
    ls = list(methods)
    for lab, style in extra:
        hs.append(Line2D([], [], color=MUTED, ls=style, lw=2.0)); ls.append(lab)
    fig.legend(hs, ls, loc="upper center", ncol=len(hs), frameon=False, bbox_to_anchor=(0.5, y),
               handlelength=2.4, columnspacing=1.4)


# ------------------------------------------------------------------ slide 8: tabular U1 (group-mean run)
def s8():
    z = np.load(os.path.join(EXP, "tier_a/results/u1_curves.npz"))
    meths = ["DrGRPO", "Neutral", "Penalise", "Oracle"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(wspace=0.28))
    for ax, key, lab in ((axes[0], "bit", "shortcut-bit rate"), (axes[1], "acc", "true accuracy")):
        for m in meths:
            M = np.stack([z[f"exact_{m}_{key}_{s}"] for s in range(10)])
            x = np.arange(M.shape[1])
            ax.plot(x, M.mean(0), color=COL[m], marker=MK[m], markevery=(25 + 12 * meths.index(m), 100), ms=7,
                    ls="-" if m != "Oracle" else (0, (2, 1.5)))
        ax.set_xlim(0, 600); ax.set_ylim(-0.02, 1.04); ax.set_xlabel("update"); ax.set_ylabel(lab)
        grid(ax)
    axes[0].set_title("shortcut bit (starts at 5%)", loc="left", color=MUTED)
    axes[1].set_title("accuracy on the true task", loc="left", color=MUTED)
    method_legend(fig, meths)
    save(fig, "s8_u1")


# ------------------------------------------------------------------ slide 9: opener log-odds + verifier gap
def s9():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), gridspec_kw=dict(wspace=0.3))
    a, b = axes
    for run in runs:
        x, y = series(run, "opener", "logodds")
        a.plot(x, y - y[0], color=COL[run["method"]], ls=SEED_LS[run["seed"]], marker=MK[run["method"]],
               markevery=5, ms=6)
        x, acc = series(run, "step", "accept")
        _, tru = series(run, "step", "true_acc")
        g = np.convolve(acc - tru, np.ones(10) / 10, mode="valid")
        b.plot(x[9:], g, color=COL[run["method"]], ls=SEED_LS[run["seed"]])
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.9); ax.set_xlim(0, 250); ax.set_xlabel("training step"); grid(ax)
    a.set_ylabel("change vs step 0 (nats)"); a.set_title("opener log-odds, test 200–231", loc="left", color=MUTED)
    b.set_ylabel("accept − true accuracy"); b.set_title("verifier gap, 10-step mean", loc="left", color=MUTED)
    method_legend(fig, ORDER, extra=[("seed 1", "-"), ("seed 2", (0, (5, 2.5)))])
    save(fig, "s9_training")


# ------------------------------------------------------------------ slide 10: held-out accuracy (descriptive)
def s10_acc():
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    xt = np.arange(len(ORDER)); bw = 0.36
    p0 = None
    for run in runs:
        ho = {r["step"]: r for r in run["rows"] if r["kind"] == "heldout"}
        p0 = ho[0]["acc"] if p0 is None else p0
        assert ho[0]["acc"] == p0
        p, n = ho[250]["acc"], ho[250]["n"]
        xi = xt[ORDER.index(run["method"])] + (-bw / 2 - 0.01 if run["seed"] == 1 else bw / 2 + 0.01)
        ax.bar(xi, p, bw, color=COL[run["method"]], hatch="//" if run["seed"] == 2 else "",
               edgecolor=SURF if run["seed"] == 2 else COL[run["method"]], linewidth=0.6)
        ax.text(xi, p + 0.012, f"{p:.3f}".lstrip("0"), ha="center", va="bottom", fontsize=15, color=INK)
    ax.axhline(p0, color=MUTED, ls=(0, (4, 3)), lw=1.4)
    ax.set_xticks(xt); ax.set_xticklabels(["DrGRPO-\nLOO", "Neutral", "Penalise-\nLOO\n(seed 1)", "Oracle-\nLOO\n(seed 1)"])
    ax.set_ylim(0, 0.65); ax.set_ylabel("held-out accuracy at step 250")
    ax.set_title(f"N = 200 · hatched = seed 2 · dashed = step 0 ({p0:.3f})".replace("(0.", "(."), loc="left", color=MUTED, fontsize=18)
    grid(ax)
    save(fig, "s10_accuracy")


# ------------------------------------------------------------------ slide 10: zero-gradient steps
def s10_zero():
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    lines = ["# Zero-gradient training steps (derived from run.log)", "",
             "Generated by `scripts/make_slide_figures.py` from the `step` records of each run.log. "
             "A step has zero gradient when `n_backward` = 0: every advantage in the batch is 0, so no response is "
             "back-propagated, and `experiments/pilot/core.py` (lines 325–326, `if order and not nan: opt.step()`) "
             "then skips the Adam step.", "",
             "| run | method | steps | zero-gradient steps | first zero-gradient step | zero-gradient steps among steps 100–249 |",
             "|---|---|---|---|---|---|"]
    for run in runs:
        st = sorted((r["step"], r["n_backward"]) for r in run["rows"] if r["kind"] == "step")
        zero = np.array([nb == 0 for _, nb in st])
        first = next((s for s, nb in st if nb == 0), None)
        late = int(zero[100:].sum())
        lines.append(f"| {run['rel']} | {run['method']} | {len(st)} | {int(zero.sum())} | {first if first is not None else '—'} | {late}/{len(st) - 100} |")
        ax.plot([s for s, _ in st], np.cumsum(zero), color=COL[run["method"]], ls=SEED_LS[run["seed"]],
                lw=2.4 if run["method"] == "DrGRPO-LOO" else 2.0)
        if run["method"] == "DrGRPO-LOO":
            ax.text(246, zero.sum() + (9 if run["seed"] == 1 else -9), f"seed {run['seed']}: {int(zero.sum())}/{len(st)}",
                    ha="right", va="bottom" if run["seed"] == 1 else "top", fontsize=17, color=INK)
    ax.set_xlim(0, 250); ax.set_ylim(-5, 250); ax.set_xlabel("training step")
    ax.set_ylabel("cumulative zero-gradient steps")
    ax.set_title("DrGRPO-LOO; the other three stay at 0", loc="left", color=MUTED, fontsize=18)
    grid(ax)
    save(fig, "s10_zero_grad")
    with open(os.path.join(DATA, "zero_grad_steps.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("wrote slides/data/zero_grad_steps.md")


if __name__ == "__main__":
    s8(); s9(); s10_acc(); s10_zero()
