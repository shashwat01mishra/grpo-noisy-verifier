"""
Run C across seeds: seed 1 = the original run (results/llm_check_C/runC/run.log), seeds 2 and 3 =
results/llm_check_C_seeds/seed{2,3}/run.log. Descriptive only; no new training or sampling.

Design facts this relies on (checked in the logs):
  - All three seeds see the same question order (ORDER_SEED fixed): each 4-step epoch is a reshuffle of the
    32 training questions, so every 10-step bin holds each question 2 or 3 times in every seed.
  - The sample passes use seed POOL_SEED + 1000*at + b, independent of the run seed, so the step-0 pass is one
    draw shared by all seeds, and later passes use common random numbers on different models.

Per step, each of the 8 groups (one question x G = 8 samples) is classified as in all_wstar.py:
  all_W (all 8 end in W*), all_C, all_acc_mixed (all accepted, C and W* mixed), all_R, mixed (carries gradient).

Writes results/llm_check_C_seeds/seeds_summary.json, notes/run_c_seeds.png, notes/run_c_seeds_kinds.png.
Usage (repo root): experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/analyze_seeds.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
LOGS = {1: "results/llm_check_C/runC/run.log",
        2: "results/llm_check_C_seeds/seed2/run.log",
        3: "results/llm_check_C_seeds/seed3/run.log"}
KINDS = ("all_W", "all_C", "all_acc_mixed", "all_R", "mixed")
BIN = 10
EARLY, LATE = (80, 164), (165, 249)          # two equal 85-step halves of the post-warm-up period
B_BOOT = 10_000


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


def load(path):
    steps, samples = {}, {}
    for line in open(os.path.join(ROOT, path)):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "step":
            steps[r["step"]] = r                       # last record per step, as all_wstar.py does
        elif r.get("kind") == "sample":
            samples[r["at"]] = r
    assert sorted(steps) == list(range(250))
    rows = [(s, g["idx"], kind(g)) for s in range(250) for g in steps[s]["groups"]]
    return rows, samples


def bin_fracs(rows):
    out = {k: [] for k in KINDS}
    for b0 in range(0, 250, BIN):
        ks = [k for s, _, k in rows if b0 <= s < b0 + BIN]
        for k in KINDS:
            out[k].append(ks.count(k) / len(ks))
    return {k: np.array(v) for k, v in out.items()}


def frac_W(rows, lo, hi, qs=None):
    """all-W fraction over steps lo..hi; if qs (list of question ids, with repeats) is given, weight by it."""
    by_q = {}
    for s, q, k in rows:
        if lo <= s <= hi:
            by_q.setdefault(q, []).append(k == "all_W")
    if qs is None:
        qs = list(by_q)
    num = sum(sum(by_q[q]) for q in qs)
    den = sum(len(by_q[q]) for q in qs)
    return num / den


def late_minus_early(rows, rng):
    """point estimate and question-cluster bootstrap CI of all-W(late) - all-W(early) within one seed."""
    qs = sorted({q for _, q, _ in rows})
    est = frac_W(rows, *LATE) - frac_W(rows, *EARLY)
    boot = []
    for _ in range(B_BOOT):
        pick = list(rng.choice(qs, size=len(qs), replace=True))
        boot.append(frac_W(rows, *LATE, pick) - frac_W(rows, *EARLY, pick))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return est, float(lo), float(hi)


def per_question_W(rows, lo, hi):
    by_q = {}
    for s, q, k in rows:
        if lo <= s <= hi:
            by_q.setdefault(q, []).append(k == "all_W")
    return {q: float(np.mean(v)) for q, v in by_q.items()}


def spearman(a, b):
    ra, rb = (np.argsort(np.argsort(x)).astype(float) for x in (a, b))   # ties are rare enough to ignore here
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    rng = np.random.default_rng(0)
    data = {s: load(p) for s, p in LOGS.items()}
    bins = {s: bin_fracs(rows) for s, (rows, _) in data.items()}
    labels = [f"{b}-{b + BIN - 1}" for b in range(0, 250, BIN)]

    out = dict(sources=LOGS, bin=BIN, groups_per_bin=8 * BIN, bin_labels=labels,
               binomial_se_at_p0p15=float(np.sqrt(0.15 * 0.85 / (8 * BIN))), per_seed={}, across_seeds={})
    for s, (rows, samples) in data.items():
        fw = bins[s]["all_W"]
        est, lo, hi = late_minus_early(rows, rng)
        train_qs = {str(q) for _, q, _ in rows}
        ps = {}
        for at in (0, 80, 160, 250):
            r = samples[at]
            train = {q: c for q, c in r["counts"].items() if q in train_qs}
            held = {q: c for q, c in r["counts"].items() if q not in train_qs}
            ahead = [q for q, c in train.items() if c["W"] > c["C"]]
            ps[at] = dict(train_rates=r["train_rates"], heldout_rates=r["heldout_rates"],
                          w_share_of_accepted_train=r["train_rates"]["W"] / (r["train_rates"]["W"] + r["train_rates"]["C"]),
                          n_questions=len(train), n_heldout=len(held), W_ahead_questions=sorted(int(q) for q in ahead),
                          W_ahead_heldout=sorted(int(q) for q, c in held.items() if c["W"] > c["C"]))
        out["per_seed"][s] = dict(
            bins={k: [float(x) for x in v] for k, v in bins[s].items()},
            all_W_160_169=float(fw[16]), all_W_240_249=float(fw[24]),
            all_W_peak_bin=labels[int(np.argmax(fw))], all_W_peak=float(fw.max()),
            all_W_mean_80_249=float(np.mean([k == "all_W" for st, _, k in rows if 80 <= st <= 249])),
            all_W_early=frac_W(rows, *EARLY), all_W_late=frac_W(rows, *LATE),
            late_minus_early=dict(est=est, ci95=[lo, hi], method="question-cluster bootstrap, B=10000"),
            per_question_all_W_late=per_question_W(rows, *LATE),
            samples=ps)

    # across seeds
    A = out["across_seeds"]
    for k in KINDS:
        M = np.stack([bins[s][k] for s in LOGS])
        A[k] = dict(mean=M.mean(0).tolist(), min=M.min(0).tolist(), max=M.max(0).tolist(), sd=M.std(0, ddof=1).tolist())
    for key in ("all_W_160_169", "all_W_240_249", "all_W_mean_80_249", "all_W_early", "all_W_late"):
        v = [out["per_seed"][s][key] for s in LOGS]
        A[key] = dict(values=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), min=min(v), max=max(v))
    d = [out["per_seed"][s]["late_minus_early"]["est"] for s in LOGS]
    A["late_minus_early"] = dict(values=d, mean=float(np.mean(d)), sd=float(np.std(d, ddof=1)))
    A["peak_then_fall_160_vs_240"] = {s: out["per_seed"][s]["all_W_160_169"] > out["per_seed"][s]["all_W_240_249"]
                                      for s in LOGS}
    # which questions lock in: agreement across seeds (late-half per-question all-W rate)
    qs = sorted(out["per_seed"][1]["per_question_all_W_late"])
    V = {s: np.array([out["per_seed"][s]["per_question_all_W_late"][q] for q in qs]) for s in LOGS}
    A["per_question_late_spearman"] = {f"{a}-{b}": spearman(V[a], V[b]) for a, b in ((1, 2), (1, 3), (2, 3))}
    locked = {s: {int(q) for q, v in zip(qs, V[s]) if v >= 0.5} for s in LOGS}
    A["locked_questions_late_ge_0p5"] = {s: sorted(v) for s, v in locked.items()}
    A["locked_in_all_three"] = sorted(set.intersection(*locked.values()))
    A["locked_in_any"] = sorted(set.union(*locked.values()))
    ahead250 = {s: set(out["per_seed"][s]["samples"][250]["W_ahead_questions"]) for s in LOGS}
    A["W_ahead_at_250_all_three"] = sorted(set.intersection(*ahead250.values()))
    A["W_ahead_at_250_any"] = sorted(set.union(*ahead250.values()))
    A["W_ahead_at_0_shared_draw"] = out["per_seed"][1]["samples"][0]["W_ahead_questions"]

    with open(os.path.join(ROOT, "results/llm_check_C_seeds/seeds_summary.json"), "w") as f:
        json.dump(out, f, indent=1)

    # ---- figures (reference palette: categorical slots 1-3; text in ink, not series colour) ----
    col = {1: "#257de0", 2: "#f47230", 3: "#00b894"}
    ink, ink2, grid = "#191919", "#666666", "#e6e6e6"
    x = np.arange(0, 250, BIN) + (BIN - 1) / 2

    def style(ax):
        ax.grid(axis="y", color=grid, lw=0.8); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(ink2)
        ax.tick_params(colors=ink2, labelsize=8)

    fig, ax = plt.subplots(figsize=(8.5, 4.0), dpi=150)
    for b0 in (160, 240):
        ax.axvspan(b0, b0 + BIN, color="#f2f2f2", zorder=0)
    mean = np.array(A["all_W"]["mean"])
    for s in LOGS:
        ax.plot(x, bins[s]["all_W"], color=col[s], lw=2.0, marker="o", ms=4, label=f"seed {s}" + (" (original)" if s == 1 else ""))
        ax.text(x[-1] + 3, bins[s]["all_W"][-1], f"seed {s}", color=ink, fontsize=8, va="center")
    ax.plot(x, mean, color=ink, lw=1.5, ls="--", label="mean of 3 seeds")
    ax.set_xlim(0, 262); ax.set_ylim(0, max(0.35, max(bins[s]["all_W"].max() for s in LOGS) + 0.05))
    ax.set_xlabel("training step (10-step bins; 80 groups per bin)", color=ink2, fontsize=9)
    ax.set_ylabel("fraction of groups all W*", color=ink2, fontsize=9)
    ax.set_title("Run C: groups in which all 8 samples end in W*, three seeds (shaded: bins 160-169 and 240-249)",
                 color=ink, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=ink)
    style(ax); fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "notes/run_c_seeds.png"))

    names = {"all_W": "all W*", "all_C": "all correct", "all_acc_mixed": "all accepted, C and W* mixed",
             "all_R": "all rejected"}
    fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), dpi=150, sharex=True, sharey=True)
    for ax, k in zip(axs.flat, names):
        for s in LOGS:
            ax.plot(x, bins[s][k], color=col[s], lw=2.0, label=f"seed {s}")
        ax.set_title(names[k], color=ink, fontsize=9, loc="left")
        style(ax)
    axs[0, 0].legend(frameon=False, fontsize=8, labelcolor=ink)
    for ax in axs[1]:
        ax.set_xlabel("training step (10-step bins)", color=ink2, fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel("fraction of groups", color=ink2, fontsize=9)
    fig.suptitle("Run C: zero-gradient group kinds per 10-step bin, three seeds", color=ink, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "notes/run_c_seeds_kinds.png"))

    # console summary
    for s in LOGS:
        p = out["per_seed"][s]
        print(f"seed {s}: 160-169 {p['all_W_160_169']:.4f}  240-249 {p['all_W_240_249']:.4f}  peak {p['all_W_peak']:.4f} @ {p['all_W_peak_bin']}"
              f"  early {p['all_W_early']:.4f} late {p['all_W_late']:.4f}  late-early {p['late_minus_early']['est']:+.4f} "
              f"[{p['late_minus_early']['ci95'][0]:+.4f}, {p['late_minus_early']['ci95'][1]:+.4f}]  mean80-249 {p['all_W_mean_80_249']:.4f}")
    for key in ("all_W_160_169", "all_W_240_249", "all_W_mean_80_249", "all_W_early", "all_W_late", "late_minus_early"):
        print(key, {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in A[key].items()})
    for k in ("peak_then_fall_160_vs_240", "per_question_late_spearman", "locked_questions_late_ge_0p5",
              "locked_in_all_three", "locked_in_any", "W_ahead_at_0_shared_draw", "W_ahead_at_250_all_three", "W_ahead_at_250_any"):
        print(k, A[k])
    for s in LOGS:
        for at, r in out["per_seed"][s]["samples"].items():
            t, h = r["train_rates"], r["heldout_rates"]
            print(f"seed {s} at {at:3d}: train C {t['C']:.3f} W {t['W']:.3f} R {t['R']:.3f} | W/(C+W) {r['w_share_of_accepted_train']:.3f}"
                  f" | W-ahead {len(r['W_ahead_questions'])}/{r['n_questions']} | heldout C {h['C']:.3f} W {h['W']:.3f} R {h['R']:.3f}")


if __name__ == "__main__":
    main()
