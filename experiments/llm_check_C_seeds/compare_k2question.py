"""
EXPLORATORY, not preregistered: seed 102 (per-question persistent k >= 2 flag) against seeds 4-11 (no gate) and seed 101
(per-group gate). n = 1 per gated arm: no tests. Each seed-102 number is placed against the 8 baselines (min, max,
mean, rank among those 9 runs, 1 = lowest); seed 101's value is shown alongside.

Lock-in definitions come from analyze_lockin.py's own functions (load_seed, arrays, rd; LATE 165-249, LOCK 0.5,
ahead = W > C in the seed's own step-0 pass). That script is not run.

Definitions added here (exploratory, chosen before looking at seed 102's numbers):
  W* share among accepted, per question and sample pass: s = W / (C + W) over the question's 32 samples (undefined if
      C + W = 0). Shift = s(250) - s(0).
  Flag step, per question: seed 102 = the logged k2q_flagged_at. For seeds 4-11 and 101 the same rule is applied to
      their logged training groups as a COUNTERFACTUAL: the first step at which the question's group held both a C and
      a W* response (= k >= 2 under V_C). Nothing was gated in those runs; this only says when the flag would have fired.
  Lock onset (locked questions only): the step of the question's first all-W* training group.

  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/compare_k2question.py
Writes results/exploratory_k2question/compare_seed102.json and notes/exploratory_k2question_seed102_*.png.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_k2gate as K1  # noqa: E402  (also routes analyze_lockin.log_path for seed 101)
AL = K1.AL
ROOT = K1.ROOT

QS, GS, BASE = 102, 101, AL.STUDY_SEEDS
SEEDS = BASE + (GS, QS)
_lp = AL.log_path
AL.log_path = lambda s: (os.path.join(ROOT, "results/exploratory_k2question/seed102/run.log") if s == QS else _lp(s))
NBIN, BIN = K1.NBIN, K1.BIN


def place(v, base):
    d = K1.place(v, base)
    d["seed102"] = d.pop("seed101")                           # K1.place names the placed value after its own seed
    return d


def share(counts, q):
    c, w = counts[str(q)]["C"], counts[str(q)]["W"]
    return (w / (c + w)) if c + w else None


def per_question(s, steps, samples):
    train = sorted({g["idx"] for r in steps.values() for g in r["groups"]})
    first_both, first_allw = {}, {}
    for t in range(250):
        for g in steps[t]["groups"]:
            q = g["idx"]
            if g["C"] > 0 and g["W"] > 0 and q not in first_both:
                first_both[q] = t
            if g["W"] == g["C"] + g["W"] + g["R"] and q not in first_allw:
                first_allw[q] = t
    if s == QS:
        fa = {int(k): v for k, v in steps[249]["k2q_flagged_at"].items()}
        assert fa == first_both, "seed 102: logged flag map differs from the k >= 2 rule recomputed from groups"
    pairs = {p["q"]: p for p in AL.load_seed(s, require_indep=True)}
    rows = []
    for q in train:
        _, _, C, W, late, ahead, locked = AL.arrays([pairs[q]])
        rows.append(dict(q=q, s0=share(samples[0]["counts"], q), s250=share(samples[250]["counts"], q),
                         C0=int(C[0]), W0=int(W[0]), ahead=bool(ahead[0]), locked=bool(locked[0]), late=float(late[0]),
                         flag=first_both.get(q), lock_onset=first_allw.get(q) if locked[0] else None,
                         C250=samples[250]["counts"][str(q)]["C"], W250=samples[250]["counts"][str(q)]["W"]))
    return rows


def shift_stats(rows, sel=lambda r: True):
    d = [r["s250"] - r["s0"] for r in rows if sel(r) and r["s0"] is not None and r["s250"] is not None]
    if not d:
        return dict(n=0)
    d = np.array(d)
    return dict(n=int(len(d)), mean=float(d.mean()), mean_abs=float(np.abs(d).mean()), median=float(np.median(d)),
                frac_abs_lt_0_10=float(np.mean(np.abs(d) < 0.10)))


def main():
    runs = {s: K1.read(s) for s in SEEDS}
    rows = {s: per_question(s, *runs[s]) for s in SEEDS}
    out = dict(label="EXPLORATORY, not preregistered", seed=QS, gate_seed=GS, baseline_seeds=list(BASE),
               definitions=__doc__.split("Definitions added here")[1].split("experiments/l1")[0].strip())

    # 1. PRIMARY: W* share among accepted, step 0 -> 250
    prim = {}
    for s in SEEDS:
        flagged = (lambda r: r["flag"] is not None)
        prim[str(s)] = dict(
            all=shift_stats(rows[s]), flagged=shift_stats(rows[s], flagged),
            never_flagged=shift_stats(rows[s], lambda r: r["flag"] is None),
            flagged_ahead=shift_stats(rows[s], lambda r: r["flag"] is not None and r["ahead"]),
            flagged_not_ahead=shift_stats(rows[s], lambda r: r["flag"] is not None and not r["ahead"]),
            per_question=[{k: r[k] for k in ("q", "s0", "s250", "ahead", "locked", "flag", "C0", "W0", "C250", "W250")} for r in rows[s]])
    out["primary"] = prim
    pl = {}
    for grp in ("flagged", "flagged_ahead", "flagged_not_ahead", "all"):
        for m in ("mean", "mean_abs", "frac_abs_lt_0_10"):
            vb = [prim[str(s)][grp].get(m) for s in BASE]
            if prim[str(QS)][grp].get(m) is not None and all(v is not None for v in vb):
                pl[f"{grp}.{m}"] = dict(**place(prim[str(QS)][grp][m], vb), seed101=prim[str(GS)][grp].get(m))
    out["primary_placement"] = pl

    # 2. lock-in
    allw = {s: K1.binned(runs[s][0], lambda g, r: float(g["W"] == g["C"] + g["W"] + g["R"])) for s in SEEDS}
    lock = {}
    for s in SEEDS:
        q, _, C, W, late, ahead, locked = AL.arrays(AL.load_seed(s, require_indep=True))
        lock[s] = dict(n_locked=int(locked.sum()), n_ahead=int(ahead.sum()), rd=AL.rd(locked, ahead),
                       ahead_locked=int((ahead & locked).sum()), ahead_not=int((ahead & ~locked).sum()),
                       notahead_locked=int((~ahead & locked).sum()), notahead_not=int((~ahead & ~locked).sum()),
                       mean_late_rate=float(late.mean()), allw_240_249=allw[s][24])
    out["lockin"] = dict(all_w_frac_per_bin={str(s): allw[s] for s in SEEDS}, per_seed={str(s): lock[s] for s in SEEDS},
                         placement={k: dict(**place(lock[QS][k], [lock[s][k] for s in BASE]), seed101=lock[GS][k])
                                    for k in ("n_locked", "mean_late_rate", "rd", "n_ahead", "allw_240_249")})

    # 3. flag coverage
    cov = {}
    for s in SEEDS:
        R_ = rows[s]
        fl = [r["flag"] for r in R_ if r["flag"] is not None]
        cum = [sum(1 for f in fl if f <= t) / len(R_) for t in range(250)]
        ahead = [r for r in R_ if r["ahead"]]
        locked = [r for r in R_ if r["locked"]]
        cov[str(s)] = dict(
            counterfactual=(s != QS), n_questions=len(R_), n_flagged=len(fl), frac_flagged=len(fl) / len(R_),
            median_flag_step=(float(np.median(fl)) if fl else None), max_flag_step=(max(fl) if fl else None),
            cum_frac_flagged=cum, step_all_flagged=next((t for t in range(250) if cum[t] == len(fl) / len(R_)), None),
            n_ahead=len(ahead), ahead_flagged=sum(r["flag"] is not None for r in ahead),
            n_locked=len(locked), locked_never_flagged=[r["q"] for r in locked if r["flag"] is None],
            locked_flag_before_onset=sum(r["flag"] is not None and r["flag"] < r["lock_onset"] for r in locked),
            locked_flag_at_or_after_onset=sum(r["flag"] is not None and r["flag"] >= r["lock_onset"] for r in locked),
            locked_detail=[dict(q=r["q"], ahead=r["ahead"], flag=r["flag"], lock_onset=r["lock_onset"], late=r["late"]) for r in locked],
            ahead_locked_flag_before_onset=sum(r["ahead"] and r["flag"] is not None and r["flag"] < r["lock_onset"] for r in locked),
            ahead_locked=sum(r["ahead"] for r in locked))
    out["coverage"] = cov

    # 4. cost
    cost = {}
    for split in ("train_rates", "heldout_rates"):
        for k in "CW":
            for at in (0, 80, 160, 250):
                vals = {s: runs[s][1][at][split][k] for s in SEEDS}
                cost[f"{split}.{k}@{at}"] = dict(per_seed={str(s): v for s, v in vals.items()},
                                                 **place(vals[QS], [vals[s] for s in BASE]), seed101=vals[GS])
    out["cost"] = cost

    # gate volume in seed 102
    st = runs[QS][0]
    out["gate_volume"] = dict(gated_groups=sum(st[t]["k2q_n_gated_groups"] for t in range(250)),
                              gated_responses=sum(st[t]["k2q_n_gated_responses"] for t in range(250)),
                              total_groups=2000, total_responses=16000,
                              n_backward_mean=float(np.mean([st[t]["n_backward"] for t in range(250)])),
                              n_backward_mean_base={str(s): float(np.mean([runs[s][0][t]["n_backward"] for t in range(250)])) for s in BASE + (GS,)},
                              mean_step_s=float(np.mean([st[t]["seconds"] for t in range(250)])),
                              nan_steps=int(sum(st[t]["nan"] for t in range(250))))

    with open(os.path.join(ROOT, "results/exploratory_k2question/compare_seed102.json"), "w") as f:
        json.dump(out, f, indent=1)
    figures(out)
    print(json.dumps(dict(primary={s: {g: out["primary"][s][g] for g in ("all", "flagged", "never_flagged", "flagged_ahead", "flagged_not_ahead")} for s in out["primary"]},
                          primary_placement=out["primary_placement"], lock=out["lockin"]["placement"],
                          lock102=out["lockin"]["per_seed"]["102"],
                          coverage={s: {k: v for k, v in c.items() if k not in ("cum_frac_flagged", "locked_detail")} for s, c in out["coverage"].items()},
                          locked_detail_102=out["coverage"]["102"]["locked_detail"], gate=out["gate_volume"]), indent=1))


def figures(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Q_C, G_C, BASE_C, TXT2 = "#257de0", "#e07a1f", "#a3a3a3", "#666666"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                         "xtick.color": TXT2, "ytick.color": TXT2})
    foot = lambda fig, t: fig.text(0.01, 0.005, "EXPLORATORY. n = 1 per gated arm. " + t, fontsize=8, color=TXT2)

    # fig 1: primary scatter, three panels
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.4), sharex=True, sharey=True)
    panels = [("Seeds 4–11, no gate (pooled)", BASE, BASE_C), ("Seed 101, per-group gate", (GS,), G_C),
              ("Seed 102, per-question flag", (QS,), Q_C)]
    for ax, (ttl, ss, col) in zip(axs, panels):
        ax.plot([0, 1], [0, 1], color="#cfcfcf", lw=1, zorder=0)
        ax.axvline(0.5, color="#ececec", lw=0.8, zorder=0); ax.axhline(0.5, color="#ececec", lw=0.8, zorder=0)
        for s in ss:
            for r in out["primary"][str(s)]["per_question"]:
                if r["s0"] is None or r["s250"] is None:
                    continue
                flagged = r["flag"] is not None
                ax.scatter(r["s0"], r["s250"], s=26, color=col if flagged else "white", edgecolor=col, lw=1.2,
                           alpha=0.55 if len(ss) > 1 else 0.95, zorder=2)
        ax.set_title(ttl, loc="left", fontsize=10); ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel("W* share of accepted, step 0"); ax.set_aspect("equal")
    axs[0].set_ylabel("W* share of accepted, step 250")
    axs[2].scatter([], [], s=26, color=Q_C, label="flagged (102) / would be flagged (others)")
    axs[2].scatter([], [], s=26, color="white", edgecolor=Q_C, label="never flagged")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.2, wspace=0.12)
    fig.legend(*axs[2].get_legend_handles_labels(), frameon=False, fontsize=8, loc="lower right", ncol=2,
               bbox_to_anchor=(0.99, 0.0))
    foot(fig, "One point per training question. Diagonal = no change from step 0 (a frozen race)."); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2question_seed102_share.png"), dpi=150); plt.close(fig)

    x = np.arange(NBIN) * BIN + BIN / 2

    def overlay(ax, d):
        for i, s in enumerate(BASE):
            ax.plot(x, d[str(s)], color=BASE_C, lw=1.1, label="seeds 4–11, no gate" if i == 0 else None, zorder=1)
        ax.plot(x, d[str(GS)], color=G_C, lw=1.8, marker="s", ms=3.5, label="seed 101, per-group gate", zorder=2)
        ax.plot(x, d[str(QS)], color=Q_C, lw=2, marker="o", ms=4, label="seed 102, per-question flag", zorder=3)

    # fig 2: all-W*
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    overlay(ax, out["lockin"]["all_w_frac_per_bin"])
    ax.axvspan(AL.LATE[0], AL.LATE[1] + 1, color="#f2f2f2", zorder=0)
    ax.text(AL.LATE[0] + 2, 0.97, "lock-in window 165–249", fontsize=8, color=TXT2, va="top")
    ax.set_ylim(0, 1); ax.set_xlim(0, 250); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.set_title("All-W* training groups (all 8 responses W*)", loc="left", fontsize=11)
    ax.set_ylabel("fraction of groups"); ax.set_xlabel("training step (10-step bins)"); ax.legend(frameon=False, fontsize=8, loc="upper left")
    foot(fig, "")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2question_seed102_allw.png"), dpi=150); plt.close(fig)

    # fig 3: flag coverage
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    t = np.arange(250)
    for i, s in enumerate(BASE):
        ax.step(t, out["coverage"][str(s)]["cum_frac_flagged"], where="post", color=BASE_C, lw=1.1,
                label="seeds 4–11 (counterfactual: would have fired)" if i == 0 else None)
    ax.step(t, out["coverage"][str(GS)]["cum_frac_flagged"], where="post", color=G_C, lw=1.6, label="seed 101 (counterfactual)")
    ax.step(t, out["coverage"][str(QS)]["cum_frac_flagged"], where="post", color=Q_C, lw=2.2, label="seed 102 (actual flags)")
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.02); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    ax.set_title("Training questions flagged (k ≥ 2 seen at least once), cumulative", loc="left", fontsize=11)
    ax.set_ylabel("fraction of the 32 questions"); ax.set_xlabel("training step (first 100 shown)"); ax.legend(frameon=False, fontsize=8, loc="lower right")
    foot(fig, "")
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2question_seed102_coverage.png"), dpi=150); plt.close(fig)

    # fig 4: cost, small multiples
    fig, axs = plt.subplots(1, 4, figsize=(11, 3.2), sharex=True)
    ats = [0, 80, 160, 250]
    for ax, (split, k, ttl) in zip(axs, [("train_rates", "C", "Train pool: true-correct"), ("train_rates", "W", "Train pool: W* share"),
                                         ("heldout_rates", "C", "Held-out 8 q: true-correct"), ("heldout_rates", "W", "Held-out 8 q: W* share")]):
        for i, s in enumerate(BASE):
            ax.plot(ats, [out["cost"][f"{split}.{k}@{a}"]["per_seed"][str(s)] for a in ats], color=BASE_C, lw=1.1,
                    label="seeds 4–11" if i == 0 else None)
        ax.plot(ats, [out["cost"][f"{split}.{k}@{a}"]["per_seed"][str(GS)] for a in ats], color=G_C, lw=1.6, marker="s", ms=4, label="seed 101")
        ax.plot(ats, [out["cost"][f"{split}.{k}@{a}"]["per_seed"][str(QS)] for a in ats], color=Q_C, lw=2, marker="o", ms=5, label="seed 102")
        ax.set_title(ttl, loc="left", fontsize=10); ax.set_xticks(ats); ax.set_xlabel("sample pass at step")
        ax.set_ylim(0, 1); ax.grid(axis="y", color="#e6e6e6", lw=0.8); ax.set_axisbelow(True)
    axs[0].set_ylabel("fraction of 32 samples per question"); axs[0].legend(frameon=False, loc="upper left", fontsize=8)
    foot(fig, "Sample passes: 32 samples per question.")
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(os.path.join(ROOT, "notes/exploratory_k2question_seed102_cost.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
