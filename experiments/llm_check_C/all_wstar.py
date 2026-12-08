"""
Per-step fraction of Run C training groups in which every sample is W* (no new training or sampling).

Reads results/llm_check_C/runC/run.log (step records; last record per step, as exploratory.py does) and classifies each
group of G = 8 by its C/W/R counts: all W*, all C, all accepted but mixed C and W*, all rejected, or mixed (carries
gradient). Writes notes/run_c_all_wstar.json and notes/run_c_all_wstar.png.

Usage (repo root): experiments/l1/.venv/bin/python -I experiments/llm_check_C/all_wstar.py [--log RUN_LOG --out PREFIX]
  default: the original Run C log -> notes/run_c_all_wstar.{json,png}
  e.g. --log results/llm_check_C_seeds/seed2/run.log --out results/llm_check_C_seeds/seed2/all_wstar
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LOG = os.path.join(ROOT, "results", "llm_check_C", "runC", "run.log")
OUT_J = os.path.join(ROOT, "notes", "run_c_all_wstar.json")
OUT_P = os.path.join(ROOT, "notes", "run_c_all_wstar.png")
KINDS = ("all_W", "all_C", "all_acc_mixed", "all_R", "mixed")


def kind(g):
    n = g["C"] + g["W"] + g["R"]
    if g["W"] == n:
        return "all_W"
    if g["C"] == n:
        return "all_C"
    if g["R"] == 0:
        return "all_acc_mixed"
    if g["R"] == n:
        return "all_R"
    return "mixed"


def main():
    global LOG, OUT_J, OUT_P
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--out", default=None, help="output prefix; writes PREFIX.json and PREFIX.png")
    a = ap.parse_args()
    if a.log:
        LOG = a.log
    if a.out:
        OUT_J, OUT_P = a.out + ".json", a.out + ".png"
    recs = {}
    for line in open(LOG):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "step":
            recs[r["step"]] = r                                   # last record per step
    steps = sorted(recs)
    assert steps == list(range(len(steps))), "gap in step records"
    per = []
    for s in steps:
        ks = [kind(g) for g in recs[s]["groups"]]
        row = {k: ks.count(k) / len(ks) for k in KINDS}
        row["n_groups"] = len(ks)
        # cross-check against the all_equal flag runC.py logged
        assert abs(sum(row[k] for k in KINDS[:4]) - recs[s]["all_equal_frac"]) < 1e-12, s
        per.append(dict(step=s, **row))
    fw = np.array([p["all_W"] for p in per])
    win = {f"{a}-{a + 9}": float(fw[a:a + 10].mean()) for a in (0, 20, 50, 80, 160, 240)}
    tot = {k: int(round(sum(p[k] * p["n_groups"] for p in per if 80 <= p["step"] <= 249))) for k in KINDS}
    out = dict(source=os.path.relpath(LOG, ROOT), n_steps=len(steps), groups_per_step=per[0]["n_groups"],
               all_W_windows=win, all_W_mean_80_249=float(fw[80:250].mean()), counts_80_249=tot,
               first_step_with_all_W=int(np.argmax(fw > 0)) if fw.any() else None, per_step=per)
    with open(OUT_J, "w") as f:
        json.dump(out, f, indent=1)

    # figure: per-step fraction (8 groups per step, so values are multiples of 1/8) and a centred 10-step mean
    blue, ink, ink2, grid = "#257de0", "#191919", "#666666", "#e6e6e6"
    roll = np.convolve(fw, np.ones(10) / 10, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    ax.plot(steps, fw, color=blue, alpha=0.30, lw=1.0, drawstyle="steps-mid")
    ax.plot(np.arange(len(roll)) + 4.5, roll, color=blue, lw=2.0)
    ax.text(len(steps) - 1, roll[-40:].max() + 0.04, "10-step mean", color=ink, fontsize=9, ha="right")
    ax.set_xlim(0, len(steps) - 1); ax.set_ylim(0, max(0.5, fw.max() + 0.05))
    ax.set_xlabel("training step", color=ink2, fontsize=9); ax.set_ylabel("fraction of groups", color=ink2, fontsize=9)
    ax.set_title(f"{os.path.relpath(LOG, ROOT)}: groups in which all 8 samples end in W* (faint = per step)",
                 color=ink, fontsize=10, loc="left")
    ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(ink2)
    ax.tick_params(colors=ink2, labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT_P)
    print(json.dumps({k: out[k] for k in ("n_steps", "all_W_windows", "all_W_mean_80_249", "counts_80_249",
                                          "first_step_with_all_W")}, indent=1))


if __name__ == "__main__":
    main()
