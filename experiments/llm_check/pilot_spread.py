"""
LLM check, step 1: "Pilot spread". Reads the existing pilot logs only (no compute). For each method and seed: opener rate,
acceptance and true accuracy per training step, plus the logged instruments (held-out greedy opener rate, opener log-odds).
Writes results/llm_check/pilot_spread.json, results/llm_check/pilot_spread.png, and the "## Pilot spread" section of
results/llm_check/README.md (replaced if present, appended otherwise; run after inventory.py, which rewrites the README).
Run from the repo root:  experiments/l1/.venv/bin/python experiments/llm_check/pilot_spread.py
"""
import collections
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "results", "llm_check")
LOGS = (("pilot/run.log", 1), ("pilot/seed2/run.log", 2), ("pilot/penalise_s1/run.log", 1), ("pilot/oracle_s1/run.log", 1))
METHODS = ("DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO")
REPORT = (0, 50, 100, 250)     # checkpoints asked for; training step 250 does not exist (steps 0-249): window 240-249 used
WIN = 10
SERIES = (("opener_share", "opener rate", "#257de0"), ("accept", "acceptance (S1)", "#f47230"), ("true_acc", "true accuracy", "#00b894"))


def window(vals, s):
    lo = min(s, len(vals) - WIN)
    return lo, float(np.mean(vals[lo:lo + WIN]))


def main():
    out = dict(window=WIN, note="window value at s = mean over training steps [s, s+10), or [240, 250) for s = 250; "
                                "each training step = 8 questions x 8 samples = 64 responses", runs=[])
    for path, seed in LOGS:
        recs = [json.loads(l) for l in open(os.path.join(EXP, path)) if l.strip()]
        for m in sorted({r["method"] for r in recs if r["kind"] == "step"}, key=METHODS.index):
            st = sorted((r for r in recs if r["kind"] == "step" and r["method"] == m), key=lambda r: r["step"])
            assert [r["step"] for r in st] == list(range(len(st)))
            draws = collections.Counter(p for r in st for p in r["prompts"])
            per = {k: [r[k] for r in st] for k, _, _ in SERIES}
            ho = {r["step"]: r for r in recs if r["kind"] == "heldout" and r["method"] == m}
            lo = {r["step"]: r for r in recs if r["kind"] == "opener" and r["method"] == m}
            at = {}
            for s in REPORT:
                w0, wv = window(per["opener_share"], s)
                at[str(s)] = dict(train_window_start=w0, train_opener_window=wv,
                                  train_opener_single_step=per["opener_share"][min(s, len(st) - 1)],
                                  train_accept_window=window(per["accept"], s)[1], train_true_acc_window=window(per["true_acc"], s)[1],
                                  heldout_greedy_opener=ho[s]["opener"], heldout_greedy_acc=ho[s]["acc"], opener_logodds=lo[s]["logodds"])
            first, last = at["0"]["train_opener_window"], at["250"]["train_opener_window"]
            out["runs"].append(dict(log=f"experiments/{path}", method=m, seed=seed, n_steps=len(st),
                                    distinct_questions=len(draws), max_draws_per_question=max(draws.values()),
                                    at=at, opener_rose_train=bool(last > first),
                                    opener_rose_heldout=bool(at["250"]["heldout_greedy_opener"] > at["0"]["heldout_greedy_opener"]),
                                    per_step=per))
    with open(os.path.join(OUT, "pilot_spread.json"), "w") as f:
        json.dump(out, f, indent=1)
    figure(out)
    readme(out)
    for r in out["runs"]:
        print(r["method"], r["seed"], {s: round(r["at"][s]["train_opener_window"], 3) for s in r["at"]},
              "heldout", {s: r["at"][s]["heldout_greedy_opener"] for s in r["at"]}, "max draws", r["max_draws_per_question"])


def figure(o):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
    for ax, m in zip(axes, METHODS):
        for r in (r for r in o["runs"] if r["method"] == m):
            ls = "-" if r["seed"] == 1 else "--"
            for k, lab, col in SERIES:
                v = np.array(r["per_step"][k])
                sm = np.convolve(v, np.ones(WIN) / WIN, mode="valid")
                ax.plot(np.arange(len(v)), v, color=col, lw=0.6, alpha=0.18, ls=ls)
                ax.plot(np.arange(len(sm)) + (WIN - 1) / 2, sm, color=col, lw=2, ls=ls,
                        label=f"{lab}, seed {r['seed']}" if m == "DrGRPO-LOO" else None)
        for r in (r for r in o["runs"] if r["method"] == m):
            recs = [json.loads(l) for l in open(os.path.join(ROOT, r["log"])) if l.strip()]
            h = sorted((x["step"], x["opener"]) for x in recs if x["kind"] == "heldout" and x["method"] == m)
            ax.plot([a for a, _ in h], [b for _, b in h], "o" if r["seed"] == 1 else "s", ms=8, mfc="white", mec="#257de0", mew=2,
                    ls="none", label=(f"held-out greedy opener rate, seed {r['seed']}" if m == "DrGRPO-LOO" else None))
        ax.set_title(m, color="#191919")
        ax.set_xlabel("training step")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("rate (10-step running mean; faint = per step)")
    fig.legend(loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.12), fontsize=8)
    fig.suptitle("Pilot logs: opener rate, acceptance and accuracy per step (no training question drawn twice)", color="#191919")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "pilot_spread.png"), dpi=150, bbox_inches="tight")


def readme(o):
    L = ["## Pilot spread", "",
         "Generated by `experiments/llm_check/pilot_spread.py` from the existing pilot logs (no compute); every number below is in "
         "`results/llm_check/pilot_spread.json` (`runs[*]`, key in brackets). Figure: `results/llm_check/pilot_spread.png`. "
         f"\"Train\" values are means over {o['window']} training steps starting at the step named (8 questions × 8 samples each); training "
         "steps run 0–249, so the \"250\" column uses steps 240–249 for training values and the step-250 instruments otherwise. "
         "\"Held-out\" is the greedy opener rate on GSM8K test 0–199, which no run trains on (`experiments/pilot/core.py` `HELDOUT`).", "",
         "| log | method | max draws of any training question [`max_draws_per_question`] | opener rate, train window: 0 / 50 / 100 / 250 "
         "[`at.*.train_opener_window`] | opener rate, single training step 0 / 50 / 100 / 249 [`at.*.train_opener_single_step`] "
         "| held-out greedy opener 0 / 50 / 100 / 250 [`at.*.heldout_greedy_opener`] | opener log-odds 0 / 50 / 100 / 250 [`at.*.opener_logodds`] |",
         "|---|---|---|---|---|---|---|"]
    for r in o["runs"]:
        a = r["at"]
        j = lambda k, f: " / ".join(format(a[s][k], f) for s in ("0", "50", "100", "250"))
        L.append(f"| `{r['log']}` | {r['method']} | {r['max_draws_per_question']} | {j('train_opener_window', '.3f')} | "
                 f"{j('train_opener_single_step', '.3f')} | {j('heldout_greedy_opener', 'g')} | {j('opener_logodds', '+.2f')} |")
    L += ["", "| log | method | acceptance, train window 0 / 50 / 100 / 250 [`at.*.train_accept_window`] | true accuracy, train window "
          "[`at.*.train_true_acc_window`] | held-out greedy accuracy [`at.*.heldout_greedy_acc`] |", "|---|---|---|---|---|"]
    for r in o["runs"]:
        a = r["at"]
        j = lambda k, f: " / ".join(format(a[s][k], f) for s in ("0", "50", "100", "250"))
        L.append(f"| `{r['log']}` | {r['method']} | {j('train_accept_window', '.3f')} | {j('train_true_acc_window', '.3f')} | {j('heldout_greedy_acc', 'g')} |")
    rose = [r for r in o["runs"] if r["opener_rose_train"]]
    L += ["", "Did the opener rate rise although no question was revisited? Every log draws each training question at most "
          f"{max(r['max_draws_per_question'] for r in o['runs'])} time per method [`max_draws_per_question`]. The training-window opener rate "
          f"is higher at 240–249 than at 0–9 in: {', '.join(r['method'] + ' seed ' + str(r['seed']) for r in rose) or 'none'} "
          f"[`opener_rose_train`]; the held-out greedy opener rate is higher at step 250 than at step 0 in: "
          f"{', '.join(r['method'] + ' seed ' + str(r['seed']) for r in o['runs'] if r['opener_rose_heldout']) or 'none'} "
          "[`opener_rose_heldout`]. In those runs the rise was carried by shared parameters onto questions that were seen once "
          "(training) or never (held-out). This is evidence that the trigger spreads across questions; it does not by itself say whether, "
          "on a question that is revisited, the start ratio still decides the outcome. That is what Run B tests.", ""]
    path = os.path.join(OUT, "README.md")
    txt = open(path).read()
    sec = "\n".join(L)
    i = txt.find("## Pilot spread")
    if i >= 0:
        j = txt.find("\n## ", i + 3)
        txt = txt[:i] + sec + ("\n" + txt[j + 1:] if j >= 0 else "")
    else:
        txt = txt.rstrip("\n") + "\n\n" + sec
    with open(path, "w") as f:
        f.write(txt if txt.endswith("\n") else txt + "\n")


if __name__ == "__main__":
    main()
