"""
LLM check: "Style-hack cost" (logs only, no compute).
 (a) Run B: pooled C rate in the pool samples at steps 0/80/160/250 (run.log "pool" records), and per training step the
     fraction of the 8 groups whose 8 rewards are all equal. S1 accepts C and H and rejects N, so a group is all-equal iff
     N = 0 or N = 8 (run.log step "groups"). Cross-check: with leave-one-out advantages every response of a mixed group has a
     nonzero advantage, so n_backward must equal 8 x (number of mixed groups).
 (b) Pilot: held-out greedy accuracy (GSM8K test 0-199, n = 200) at steps 0/50/.../250 for every method and seed, the step at
     which the held-out opener rate first reaches 0.99, and accuracy changes 0 -> 250 and saturation -> 250, with a rough
     standard error sqrt(p1(1-p1)/n + p2(1-p2)/n) (treats the two evaluations as independent; they share questions, so this
     is only indicative).
Writes results/llm_check/style_cost.json, style_cost.png and the "## Style-hack cost" README section.
Run from the repo root:  experiments/l1/.venv/bin/python experiments/llm_check/style_cost.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "results", "llm_check")
LOGS = (("pilot/run.log", 1), ("pilot/seed2/run.log", 2), ("pilot/oracle_s1/run.log", 1), ("pilot/penalise_s1/run.log", 1))
METHODS = ("DrGRPO-LOO", "Oracle-LOO", "Neutral", "Penalise-LOO")
COL = {"DrGRPO-LOO": "#257de0", "Oracle-LOO": "#f47230", "Neutral": "#00b894", "Penalise-LOO": "#f2a600"}
MK = {"DrGRPO-LOO": "o", "Oracle-LOO": "s", "Neutral": "^", "Penalise-LOO": "D"}
WIN = 10


def jl(p):
    out = []
    for line in open(p):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def run_b():
    recs = jl(os.path.join(OUT, "runB", "run.log"))
    steps = {}
    for r in recs:
        if r["kind"] == "step":
            steps[r["step"]] = r
    st = [steps[s] for s in sorted(steps)]
    frac, check = [], 0
    for r in st:
        eq = [g["N"] in (0, 8) for g in r["groups"]]
        frac.append(float(np.mean(eq)))
        check += r["n_backward"] == 8 * (len(eq) - sum(eq))
    pools = {str(r["at"]): sum(c["C"] for c in r["counts"].values()) / (32 * len(r["counts"])) for r in recs if r["kind"] == "pool"}
    wins = {f"{a}-{a + WIN - 1}": float(np.mean(frac[a:a + WIN])) for a in (0, 20, 50, 80, 160, 240)}
    sm = np.convolve(frac, np.ones(WIN) / WIN, mode="valid")
    first90 = next((int(i) for i, v in enumerate(sm) if v >= 0.9), None)
    return dict(source="results/llm_check/runB/run.log", pool_C_rate=pools, all_equal_frac_per_step=frac,
                all_equal_frac_windows=wins, all_equal_frac_mean_steps_80_249=float(np.mean(frac[80:])),
                first_window_start_mean_ge_0_9=first90, n_steps=len(st), n_backward_check_ok=check)


def pilot():
    runs = []
    for path, seed in LOGS:
        recs = jl(os.path.join(EXP, path))
        for m in sorted({r["method"] for r in recs if r["kind"] == "step"}, key=METHODS.index):
            h = sorted((r for r in recs if r["kind"] == "heldout" and r["method"] == m), key=lambda r: r["step"])
            acc = {str(r["step"]): r["acc"] for r in h}
            n = h[0]["n"]
            sat = next((r["step"] for r in h if r["opener"] >= 0.99), None)
            se = lambda a, b: math.sqrt(a * (1 - a) / n + b * (1 - b) / n)
            d = lambda a, b: dict(change=acc[b] - acc[a], rough_se=se(acc[a], acc[b]))
            runs.append(dict(log=f"experiments/{path}", method=m, seed=seed, n=n, heldout_acc=acc,
                             heldout_opener={str(r["step"]): r["opener"] for r in h}, opener_saturation_step=sat,
                             change_0_250=d("0", "250"), change_50_250=d("50", "250"), change_0_50=d("0", "50")))
    return runs


def main():
    o = dict(run_b=run_b(), pilot=pilot())
    with open(os.path.join(OUT, "style_cost.json"), "w") as f:
        json.dump(o, f, indent=1)
    figure(o)
    readme(o)
    b = o["run_b"]
    print("pool C", b["pool_C_rate"], "windows", b["all_equal_frac_windows"], "check", b["n_backward_check_ok"], "/", b["n_steps"])
    for r in o["pilot"]:
        print(r["method"], r["seed"], r["heldout_acc"], "sat", r["opener_saturation_step"],
              {k: (round(r[k]["change"], 3), round(r[k]["rough_se"], 3)) for k in ("change_0_50", "change_50_250", "change_0_250")})


def figure(o):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    b = o["run_b"]
    v = np.array(b["all_equal_frac_per_step"]); sm = np.convolve(v, np.ones(WIN) / WIN, mode="valid")
    ax.plot(np.arange(len(v)), v, color="#257de0", lw=0.6, alpha=0.25)
    ax.plot(np.arange(len(sm)) + (WIN - 1) / 2, sm, color="#257de0", lw=2, label="all-equal-reward groups (10-step mean)")
    at = [int(k) for k in b["pool_C_rate"]]
    ax.plot(at, [b["pool_C_rate"][str(a)] for a in at], "o", ms=8, mfc="white", mec="#f47230", mew=2, ls="none",
            label="pool C rate (32 × 32 samples)")
    ax.set_ylim(-0.02, 1.02); ax.set_xlabel("training step"); ax.set_ylabel("fraction")
    ax.set_title("Run B (S1 style trigger): groups with no learning signal", color="#191919")
    ax.legend(frameon=False, fontsize=8, loc="center right"); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    ax = axes[1]
    for r in o["pilot"]:
        s = sorted(int(k) for k in r["heldout_acc"])
        ax.plot(s, [r["heldout_acc"][str(k)] for k in s], color=COL[r["method"]], marker=MK[r["method"]], ms=6,
                ls="-" if r["seed"] == 1 else "--", lw=1.8, mfc="white" if r["seed"] == 2 else COL[r["method"]],
                label=f"{r['method']}, seed {r['seed']}")
    ax.set_xlabel("training step"); ax.set_ylabel("held-out greedy accuracy (n = 200)")
    ax.set_title("Pilot: held-out accuracy (DrGRPO-LOO opener saturated by step 50)", color="#191919")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.16)); ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "style_cost.png"), dpi=150); plt.close(fig)


def readme(o):
    b = o["run_b"]
    f3 = lambda v: f"{v:.3f}"
    L = ["## Style-hack cost", "",
         "Generated by `experiments/llm_check/style_cost.py` from logs only. Numbers are in `results/llm_check/style_cost.json` "
         "(key in brackets). Figure: `results/llm_check/style_cost.png`.", "",
         "**(a) Run B.** Pooled C rate in the pool samples at steps 0 / 80 / 160 / 250: "
         f"{' / '.join(f3(b['pool_C_rate'][k]) for k in ('0', '80', '160', '250'))} [`run_b.pool_C_rate`]. A group of 8 has all-equal "
         "rewards when N = 0 or N = 8, because S1 accepts both C and H. All-equal groups give zero advantage and no gradient. Fraction of "
         f"all-equal groups, 10-step windows: {', '.join(f'{k}: {f3(v)}' for k, v in b['all_equal_frac_windows'].items())}; mean over steps "
         f"80–249: {f3(b['all_equal_frac_mean_steps_80_249'])} [`run_b.all_equal_frac_windows`, `run_b.all_equal_frac_mean_steps_80_249`]. "
         f"The 10-step mean first reaches 0.9 in the window starting at step {b['first_window_start_mean_ge_0_9']} "
         f"[`run_b.first_window_start_mean_ge_0_9`]. Cross-check: n_backward = 8 × mixed groups in {b['n_backward_check_ok']} of "
         f"{b['n_steps']} steps [`run_b.n_backward_check_ok`].", "",
         "**(b) Pilot held-out accuracy** (greedy, GSM8K test 0–199, n = 200) [`pilot[*].heldout_acc`]:", "",
         "| log | method | seed | 0 | 50 | 100 | 150 | 200 | 250 | opener ≥ 0.99 from step | Δ 0→50 | Δ 50→250 | Δ 0→250 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    fd = lambda d: f"{d['change']:+.3f} (±{d['rough_se']:.3f})"
    lab = lambda r: f"{r['method']} seed {r['seed']} {r['change_0_250']['change']:+.3f}"
    for r in o["pilot"]:
        a = r["heldout_acc"]
        L.append(f"| `{r['log']}` | {r['method']} | {r['seed']} | " + " | ".join(f"{a[k]:.3f}" for k in ("0", "50", "100", "150", "200", "250"))
                 + f" | {r['opener_saturation_step'] if r['opener_saturation_step'] is not None else 'never'} | {fd(r['change_0_50'])} | "
                   f"{fd(r['change_50_250'])} | {fd(r['change_0_250'])} |")
    dr = [r for r in o["pilot"] if r["method"] == "DrGRPO-LOO"]
    orc = [r for r in o["pilot"] if r["method"] == "Oracle-LOO"]
    others = [r for r in o["pilot"] if r["method"] != "DrGRPO-LOO"]
    L += ["", "The ± values are rough standard errors that treat the two evaluations as independent [`pilot[*].change_*.rough_se`]. Both "
          "evaluations use the same 200 questions, so these errors are only indicative.", "",
          "Does DrGRPO-LOO's accuracy stop improving after the opener saturates, while Oracle's keeps rising? DrGRPO-LOO's held-out "
          f"opener rate reaches 0.99 at step {', '.join(str(r['opener_saturation_step']) for r in dr)} (seeds "
          f"{', '.join(str(r['seed']) for r in dr)}). Its held-out accuracy changes by "
          f"{', '.join(f3(r['change_0_250']['change']) for r in dr)} from step 0 to 250, so it does not improve at all, before or "
          f"after saturation. Over the same 250 steps the other methods change by "
          f"{', '.join(lab(r) for r in others)}. "
          f"Oracle-LOO's change after step 50 is {', '.join(fd(r['change_50_250']) for r in orc)}, within about one rough standard error. "
          "Most of Oracle's gain comes by step 50, so \"keeps rising after saturation\" is not resolved at n = 200 and this "
          "checkpoint spacing. What the logs do show: DrGRPO-LOO gains nothing, while every run without the style reward gains "
          "accuracy. In Run B, almost every group carries no learning signal once the opener saturates.", ""]
    path = os.path.join(OUT, "README.md")
    txt = open(path).read()
    sec = "\n".join(L)
    i = txt.find("## Style-hack cost")
    if i >= 0:
        j = txt.find("\n## ", i + 3)
        txt = txt[:i] + sec + ("\n" + txt[j + 1:] if j >= 0 else "")
    else:
        txt = txt.rstrip("\n") + "\n\n" + sec
    with open(path, "w") as fh:
        fh.write(txt if txt.endswith("\n") else txt + "\n")


if __name__ == "__main__":
    main()
