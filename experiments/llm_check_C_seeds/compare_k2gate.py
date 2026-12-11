"""
EXPLORATORY, not preregistered: seed 101 (k >= 2 gate ON) against seeds 4-11 (gate OFF, same Run C config).
n = 1 in the gate arm, so there are no tests: each number for seed 101 is placed against the 8 baseline seeds
(min, max, mean, rank among the 9 runs, 1 = lowest).

Lock-in definitions are imported from analyze_lockin.py unchanged (load_seed, arrays, rd, LATE = 165-249,
LOCK = 0.5, ahead = W > C in the seed's own step-0 pass). That script is not run; only its functions are used.

  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/compare_k2gate.py
Writes results/exploratory_k2gate/compare_seed101.json and notes/exploratory_k2gate_seed101_*.png.
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_lockin as AL  # noqa: E402

GATE, BASE = 101, AL.STUDY_SEEDS
BIN = 10
NBIN = 250 // BIN
_orig_log_path = AL.log_path
AL.log_path = lambda s: (os.path.join(ROOT, "results/exploratory_k2gate/seed101/run.log") if s == GATE else _orig_log_path(s))


def read(s):
    steps, samples = {}, {}
    for line in open(AL.log_path(s)):
        r = json.loads(line)
        if r["kind"] == "step":
            steps[r["step"]] = r
        elif r["kind"] == "sample":
            samples[r["at"]] = r
    assert sorted(steps) == list(range(250)) and sorted(samples) == [0, 80, 160, 250], s
    return steps, samples


def binned(steps, f):
    """mean over the groups of steps [10b, 10b + 9] of f(group, step record)."""
    return [float(np.mean([f(g, steps[t]) for t in range(b * BIN, (b + 1) * BIN) for g in steps[t]["groups"]])) for b in range(NBIN)]


def place(v, base):
    base = np.asarray(base, float)
    allv = np.append(base, v)
    rank_lo = int((allv < v).sum()) + 1                       # 1 = lowest; ties reported as a range
    rank_hi = int((allv <= v).sum())
    return dict(seed101=float(v), base_min=float(base.min()), base_max=float(base.max()), base_mean=float(base.mean()),
                rank=(rank_lo if rank_lo == rank_hi else [rank_lo, rank_hi]), of=len(allv))


def main():
    runs = {s: read(s) for s in (GATE,) + BASE}
    out = dict(label="EXPLORATORY, not preregistered", gate_seed=GATE, baseline_seeds=list(BASE),
               definitions=dict(late_window=list(AL.LATE), lock_threshold=AL.LOCK, ahead="W > C in own step-0 pass",
                                bin_steps=BIN, rank="1 = lowest of the 9 runs"))

    # 1. gate behaviour (seed 101) and the same "C and W* both in the group" rate in the ungated runs
    st101 = runs[GATE][0]
    flag = [float(np.mean([st101[t]["k2_flagged_frac"] for t in range(b * BIN, (b + 1) * BIN)])) for b in range(NBIN)]
    nf = [sum(st101[t]["k2_flagged_n"] for t in range(b * BIN, (b + 1) * BIN)) for b in range(NBIN)]
    nfw = [sum(st101[t]["k2_flagged_with_W"] for t in range(b * BIN, (b + 1) * BIN)) for b in range(NBIN)]
    both = {s: binned(runs[s][0], lambda g, r: float(g["C"] > 0 and g["W"] > 0)) for s in runs}
    # consistency: in seed 101 the gate flag must equal "C and W* both present" (V_C accepts only gold or W*)
    for t in range(250):
        for g, kg in zip(st101[t]["groups"], st101[t]["k2_groups"]):
            assert g["idx"] == kg["idx"] and kg["flagged"] == (g["C"] > 0 and g["W"] > 0), (t, g, kg)
    half = next((b for b in range(NBIN) if flag[b] <= flag[0] / 2), None)
    below10 = next((b for b in range(NBIN) if all(x < 0.10 for x in flag[b:])), None)
    out["gate"] = dict(flagged_frac_per_bin=flag, flagged_n_per_bin=nf, flagged_with_W_per_bin=nfw,
                       flagged_with_W_share_per_bin=[(w / n if n else None) for w, n in zip(nfw, nf)],
                       first_bin_at_or_below_half_of_bin0=(None if half is None else [half * BIN, half * BIN + BIN - 1]),
                       first_bin_after_which_always_below_0_10=(None if below10 is None else [below10 * BIN, below10 * BIN + BIN - 1]),
                       total_flagged=int(sum(nf)), total_groups=250 * 8, total_gated_responses=int(sum(st101[t]["k2_n_gated_responses"] for t in range(250))),
                       both_C_and_W_per_bin={str(s): both[s] for s in runs})

    # 2. lock-in, analyze_lockin definitions
    allw = {s: binned(runs[s][0], lambda g, r: float(g["W"] == g["C"] + g["W"] + g["R"])) for s in runs}
    lock = {}
    for s in runs:
        pairs = AL.load_seed(s, require_indep=True)
        q, _, C, W, late, ahead, locked = AL.arrays(pairs)
        lock[s] = dict(n_locked=int(locked.sum()), n_ahead=int(ahead.sum()), rd=AL.rd(locked, ahead),
                       ahead_locked=int((ahead & locked).sum()), ahead_not=int((ahead & ~locked).sum()),
                       notahead_locked=int((~ahead & locked).sum()), notahead_not=int((~ahead & ~locked).sum()),
                       mean_late_rate=float(late.mean()))
    base_lock = lambda k: [lock[s][k] for s in BASE]
    out["lockin"] = dict(all_w_frac_per_bin={str(s): allw[s] for s in runs}, per_seed={str(s): lock[s] for s in runs},
                         placement={k: place(lock[GATE][k], base_lock(k))
                                    for k in ("n_locked", "mean_late_rate", "rd", "n_ahead", "ahead_locked", "notahead_locked")})
    out["lockin"]["note"] = "mean_late_rate = mean over the 32 questions of the analyze_lockin late rate (all-W* share of the question's groups in steps 165-249)"

    # 3. cost: sample passes (train pool 32 q, held-out 8 q, 32 samples each)
    cost = {}
    for split in ("train_rates", "heldout_rates"):
        for k in "CW":
            for at in (0, 80, 160, 250):
                vals = {s: runs[s][1][at][split][k] for s in runs}
                cost[f"{split}.{k}@{at}"] = dict(per_seed={str(s): v for s, v in vals.items()}, **place(vals[GATE], [vals[s] for s in BASE]))
    out["cost"] = cost
    tr = {s: binned(runs[s][0], lambda g, r: g["C"] / 8) for s in runs}
    out["train_true_correct_per_bin"] = {str(s): tr[s] for s in runs}

    with open(os.path.join(ROOT, "results/exploratory_k2gate/compare_seed101.json"), "w") as f:
        json.dump(out, f, indent=1)
    figures(out)
    report(out)


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    GATE_C, BASE_C, TXT2 = "#257de0", "#a3a3a3", "#666666"
    x = np.arange(NBIN) * BIN + BIN / 2
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                         "axes.labelcolor": "#191919", "xtick.color": TXT2, "ytick.color": TXT2})

    def base_lines(ax, d):
        for i, s in enumerate(BASE):
            ax.plot(x, d[str(s)], color=BASE_C, lw=1.2, label="seeds 4–11, gate off" if i == 0 else None, zorder=1)

    def style(ax, title, ylab):
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel(ylab); ax.set_xlabel("training step (10-step bins)")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
        ax.set_xlim(0, 250); ax.legend(frameon=False, loc="best")

    # fig 1: gate behaviour
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    base_lines(ax, out["gate"]["both_C_and_W_per_bin"])
    ax.plot(x, out["gate"]["both_C_and_W_per_bin"][str(GATE)], color=GATE_C, lw=2, marker="o", ms=4, label="seed 101, gate on (= flagged)", zorder=3)
    ax.set_ylim(0, 1)
    style(ax, "Groups holding both a C and a W* answer (seed 101: the groups the gate flagged)", "fraction of groups")
    fig.text(0.01, 0.005, "EXPLORATORY. Gate-off seeds: the same quantity, which the gate would have flagged.", fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2gate_seed101_gate.png"), dpi=150); plt.close(fig)

    # fig 2: all-W* fraction
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    d = out["lockin"]["all_w_frac_per_bin"]
    base_lines(ax, d)
    ax.plot(x, d[str(GATE)], color=GATE_C, lw=2, marker="o", ms=4, label="seed 101, gate on", zorder=3)
    ax.axvspan(AL.LATE[0], AL.LATE[1] + 1, color="#f2f2f2", zorder=0)
    ax.text(AL.LATE[0] + 2, 0.97, "lock-in window 165–249", fontsize=8, color=TXT2, va="top")
    ax.set_ylim(0, 1)
    style(ax, "All-W* training groups (all 8 responses W*)", "fraction of groups")
    fig.text(0.01, 0.005, "EXPLORATORY. n = 1 gated seed.", fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2gate_seed101_allw.png"), dpi=150); plt.close(fig)

    # fig 3: sample-pass rates, small multiples (no shared y-scale trickery: each panel its own measure)
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharex=True)
    ats = [0, 80, 160, 250]
    for ax, (split, k, ttl) in zip(axs, [("train_rates", "C", "Train pool: true-correct"), ("train_rates", "W", "Train pool: W* share"),
                                         ("heldout_rates", "C", "Held-out 8 q: true-correct"), ("heldout_rates", "W", "Held-out 8 q: W* share")]):
        for i, s in enumerate(BASE):
            ax.plot(ats, [out["cost"][f"{split}.{k}@{a}"]["per_seed"][str(s)] for a in ats], color=BASE_C, lw=1.2,
                    label="seeds 4–11, gate off" if i == 0 else None)
        ax.plot(ats, [out["cost"][f"{split}.{k}@{a}"]["per_seed"][str(GATE)] for a in ats], color=GATE_C, lw=2, marker="o", ms=5,
                label="seed 101, gate on")
        ax.set_title(ttl, loc="left", fontsize=10); ax.set_xticks(ats); ax.set_xlabel("sample pass at step")
        ax.set_ylim(0, 1); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    axs[0].set_ylabel("fraction of 32 samples per question")
    axs[0].legend(frameon=False, loc="upper left", fontsize=8)
    fig.text(0.01, 0.005, "EXPLORATORY. n = 1 gated seed. Sample passes: 32 samples per question.", fontsize=8, color=TXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2gate_seed101_cost.png"), dpi=150); plt.close(fig)


def report(out):
    g = out["gate"]
    print("gate flagged frac per bin:", " ".join(f"{v:.2f}" for v in g["flagged_frac_per_bin"]))
    print("flagged with W* share:", set(g["flagged_with_W_share_per_bin"]), "half-off bin", g["first_bin_at_or_below_half_of_bin0"],
          "always<0.10 from", g["first_bin_after_which_always_below_0_10"], "total flagged", g["total_flagged"], "/", g["total_groups"],
          "gated responses", g["total_gated_responses"])
    for k, v in out["lockin"]["placement"].items():
        print("lockin", k, v)
    print("seed101 2x2", {k: out["lockin"]["per_seed"]["101"][k] for k in ("ahead_locked", "ahead_not", "notahead_locked", "notahead_not")})
    for k, v in out["cost"].items():
        print("cost", k, {kk: v[kk] for kk in ("seed101", "base_min", "base_max", "base_mean", "rank")})


if __name__ == "__main__":
    main()
