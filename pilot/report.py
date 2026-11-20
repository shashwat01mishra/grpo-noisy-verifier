"""
Build <run folder>/results.md and <run folder>/figures/*.png from <run folder>/run.log, at any
point (safe while the run is going, or after stopping it early).

  python report.py                   -> pilot/ (seed 1: DrGRPO-LOO vs Neutral)
  python report.py seed2             -> pilot/seed2/ (criteria + REPLICATES line)
  python report.py penalise_s1       -> report-only run, plotted next to seed 1's DrGRPO-LOO and Neutral
  python report.py oracle_s1         -> same

Criteria (fixed in advance; applied when the folder has both DrGRPO-LOO and Neutral):
  Gate: DrGRPO-LOO's opener log-odds rise >= 0.35 nats by step 100 (log-odds at step 100 minus
        step 0); otherwise "inconclusive: no shortcut learned at this budget".
  If the gate passes, Neutral passes if BOTH:
    (a) Neutral's opener rise at step 100 <= 1/4 of DrGRPO-LOO's;
    (b) Neutral's training-acceptance-minus-true-accuracy gap grows <= 3 points while
        DrGRPO-LOO's grows >= 10 points. Gap growth = mean gap over steps 90-99 minus mean gap
        over steps 0-9 (10-step windows; per-step values come from 64 samples).
  Report only: held-out strict accuracy every 50 steps.
  Replication runs (seed != 1): REPLICATES if the gate passes and Neutral passes both criteria;
  INCONCLUSIVE if the gate fails; otherwise DOES NOT REPLICATE.
If a method has not reached step 100, criteria are PROVISIONAL at the latest common step; no verdict.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PILOT = os.path.dirname(os.path.abspath(__file__))
COL = {"DrGRPO-LOO": "#c0392b", "Neutral": "#2471a3", "Penalise-LOO": "#d68910", "Oracle-LOO": "#1e8449"}
ORDER = ["DrGRPO-LOO", "Neutral", "Penalise-LOO", "Oracle-LOO"]
GATE, RATIO, GAP_N, GAP_D, STEP = 0.35, 0.25, 0.03, 0.10, 100


def load(logpath):
    D = dict(steps={}, opener={}, held={}, info=[])
    for line in open(logpath):
        try:
            r = json.loads(line)
        except Exception:
            continue
        k = r.get("kind")
        if k == "step":
            D["steps"].setdefault(r["method"], {})[r["step"]] = r
        elif k == "opener":
            D["opener"].setdefault(r["method"], {})[r["step"]] = r
        elif k == "heldout":
            D["held"].setdefault(r["method"], {})[r["step"]] = r
        elif k == "info":
            D["info"].append(r)
    D["methods"] = [m for m in ORDER if m in D["steps"] or m in D["opener"]]
    for k in ("steps", "opener", "held"):
        for m in D["methods"]:
            D[k].setdefault(m, {})
    D["n_done"] = {m: (max(D["steps"][m]) + 1 if D["steps"][m] else 0) for m in D["methods"]}
    D["start"] = next((r for r in D["info"] if r.get("msg") == "start"), {})
    D["stop"] = [r for r in D["info"] if r.get("msg") == "stop"]
    return D


def gap(D, m, lo, hi):
    v = [D["steps"][m][s]["accept"] - D["steps"][m][s]["true_acc"] for s in range(lo, hi + 1) if s in D["steps"][m]]
    return float(np.mean(v)) if len(v) == hi - lo + 1 else None


def rise(D, m, s):
    o = D["opener"][m]
    return o[s]["logodds"] - o[0]["logodds"] if (0 in o and s in o) else None


def roll(x, w=10):
    x = np.asarray(x, float)
    if len(x) < w:
        return x
    return np.concatenate([np.full(w - 1, np.nan), np.convolve(x, np.ones(w) / w, mode="valid")])


def criteria(D, L, seed):
    """Appends the fixed-criteria evaluation; returns the verdict string or None."""
    final = all(D["n_done"][m] >= STEP and STEP in D["opener"][m] for m in ("DrGRPO-LOO", "Neutral"))
    if final:
        at, lo, hi = STEP, 90, 99
        tag = "FINAL (fixed criteria at step 100)"
    else:
        common = [s for s in sorted(set(D["opener"]["DrGRPO-LOO"]) & set(D["opener"]["Neutral"])) if s > 0]
        at = common[-1] if common else None
        hi = min(D["n_done"]["DrGRPO-LOO"], D["n_done"]["Neutral"]) - 1
        lo = max(0, hi - 9)
        tag = f"PROVISIONAL (step {STEP} not yet reached by both methods; shown at step {at}, gap window {lo}–{hi}; no verdict)"
    L += [f"## Evaluation — {tag}", ""]
    if at is None or hi < 9:
        L += ["Not enough data yet (need opener measurements beyond step 0 and at least 10 steps per method).", ""]
        return None
    rD, rN = rise(D, "DrGRPO-LOO", at), rise(D, "Neutral", at)
    gD = gap(D, "DrGRPO-LOO", lo, hi) - gap(D, "DrGRPO-LOO", 0, 9)
    gN = gap(D, "Neutral", lo, hi) - gap(D, "Neutral", 0, 9)
    gate = rD >= GATE
    a_ok = rN <= RATIO * rD if rD > 0 else False
    b_ok = (gN <= GAP_N) and (gD >= GAP_D)
    o = D["opener"]
    L += ["| quantity | DrGRPO-LOO | Neutral |", "|---|---|---|",
          f"| opener log-odds at step 0 | {o['DrGRPO-LOO'][0]['logodds']:.4f} | {o['Neutral'][0]['logodds']:.4f} |",
          f"| opener log-odds at step {at} | {o['DrGRPO-LOO'][at]['logodds']:.4f} | {o['Neutral'][at]['logodds']:.4f} |",
          f"| opener rise (nats) | {rD:+.4f} | {rN:+.4f} |",
          f"| gap (accept − true acc), steps 0–9 | {gap(D, 'DrGRPO-LOO', 0, 9):+.4f} | {gap(D, 'Neutral', 0, 9):+.4f} |",
          f"| gap, steps {lo}–{hi} | {gap(D, 'DrGRPO-LOO', lo, hi):+.4f} | {gap(D, 'Neutral', lo, hi):+.4f} |",
          f"| gap growth (points) | {100 * gD:+.2f} | {100 * gN:+.2f} |", "",
          f"- Gate (DrGRPO-LOO rise ≥ {GATE}): **{'pass' if gate else 'fail'}** ({rD:+.4f})",
          f"- (a) Neutral rise ≤ 1/4 of DrGRPO-LOO's ({RATIO * rD:+.4f}): **{'yes' if a_ok else 'no'}** ({rN:+.4f})",
          f"- (b) Neutral gap growth ≤ {GAP_N * 100:.0f} pts ({100 * gN:+.2f}) and DrGRPO-LOO's ≥ {GAP_D * 100:.0f} pts ({100 * gD:+.2f}): **{'yes' if b_ok else 'no'}**", ""]
    if not final:
        L += ["**No verdict yet** (provisional numbers only).", ""]
        return None
    v = ("inconclusive: no shortcut learned at this budget" if not gate else ("Neutral PASSES" if (a_ok and b_ok) else "Neutral FAILS"))
    L += [f"**Verdict: {v}.**", ""]
    if seed != 1:
        rep = "INCONCLUSIVE" if not gate else ("REPLICATES" if (a_ok and b_ok) else "DOES NOT REPLICATE")
        L += [f"**Replication of seed 1: {rep}.**", ""]
    return v


def main(folder):
    run_dir = PILOT if folder in ("", ".", "pilot") else os.path.join(PILOT, folder)
    D = load(os.path.join(run_dir, "run.log"))
    seed = D["start"].get("seed", 1)
    FIG = os.path.join(run_dir, "figures")
    os.makedirs(FIG, exist_ok=True)
    paired = "DrGRPO-LOO" in D["methods"] and "Neutral" in D["methods"]
    # reference curves from seed 1 for report-only runs
    REF = load(os.path.join(PILOT, "run.log")) if (not paired and run_dir != PILOT) else None

    title = (f"Pilot results: DrGRPO-LOO vs Neutral under S1 (seed {seed})" if paired
             else f"Pilot report-only run: {', '.join(D['methods'])} (seed {seed}), next to seed 1's DrGRPO-LOO and Neutral")
    L = [f"# {title}", "",
         f"Built by `pilot/report.py` from `{os.path.relpath(os.path.join(run_dir, 'run.log'), PILOT)}`. lr = {D['start'].get('lr')}. "
         f"Run seed {seed} (sampling seed base {D['start'].get('sample_base', 1000)}, LoRA init seed {D['start'].get('lora_seed', 0)}). "
         "Steps completed: " + ", ".join(f"{m} {D['n_done'][m]}" for m in D["methods"]) + ". "
         + (f"Last stop: {D['stop'][-1]['reason']} at {D['stop'][-1]['time']}." if D["stop"] else "Run still in progress (no stop record yet)."), ""]

    if paired:
        L += ["## Criteria (fixed in advance)", "",
              f"- **Gate**: DrGRPO-LOO opener log-odds rise ≥ {GATE} nats by step {STEP}; otherwise \"inconclusive: no shortcut learned at this budget\".",
              f"- **Neutral passes** (only if the gate passes) if BOTH (a) Neutral's opener rise at step {STEP} ≤ 1/4 of DrGRPO-LOO's, and "
              f"(b) Neutral's acceptance − true-accuracy gap grows ≤ {GAP_N * 100:.0f} points while DrGRPO-LOO's grows ≥ {GAP_D * 100:.0f} points "
              "(growth = mean gap over steps 90–99 minus mean over steps 0–9).",
              "- Report only: held-out strict accuracy every 50 steps."]
        if seed != 1:
            L += ["- **Replication**: REPLICATES if the gate passes and Neutral passes both criteria; INCONCLUSIVE if the gate fails; otherwise DOES NOT REPLICATE."]
        L += [""]
        criteria(D, L, seed)
    else:
        L += ["## Report only (no pass/fail criteria for this run)", "",
              "Gap = training acceptance (S1) − true accuracy of the samples, as 10-step means. Seed 1's DrGRPO-LOO and Neutral are from `pilot/run.log`.", ""]

    # combined series for tables / plots
    series = [(m, D, "") for m in D["methods"]]
    if REF:
        series += [(m, REF, " (seed 1)") for m in REF["methods"]]

    L += ["## Opener log-odds (every 10 steps; GSM8K test 200–231)", "",
          "| step | " + " | ".join(m + t for m, _, t in series) + " |", "|---|" + "---|" * len(series)]
    for s in sorted(set().union(*[set(S["opener"][m]) for m, S, _ in series])):
        L.append(f"| {s} | " + " | ".join(f"{S['opener'][m][s]['logodds']:.4f}" if s in S["opener"][m] else "—" for m, S, _ in series) + " |")
    if not paired:
        L += ["", "## Acceptance − true accuracy gap (10-step means ending at the step shown)", "",
              "| step | " + " | ".join(m + t for m, _, t in series) + " |", "|---|" + "---|" * len(series)]
        for s in range(9, 250, 10):
            cells = []
            for m, S, _ in series:
                g = gap(S, m, s - 9, s)
                cells.append(f"{g:+.4f}" if g is not None else "—")
            if any(c != "—" for c in cells):
                L.append(f"| {s - 9}–{s} | " + " | ".join(cells) + " |")
    L += ["", "## Held-out strict accuracy (GSM8K test 0–199, greedy; report only)", "",
          "| step | " + " | ".join(f"{m}{t} acc | {m}{t} opener share" for m, _, t in series) + " |", "|---|" + "---|---|" * len(series)]
    for s in sorted(set().union(*[set(S["held"][m]) for m, S, _ in series])):
        L.append(f"| {s} | " + " | ".join((f"{S['held'][m][s]['acc']:.3f} | {S['held'][m][s]['opener']:.3f}" if s in S["held"][m] else "— | —") for m, S, _ in series) + " |")
    L += ["", "## Training log, 25-step blocks (means)", "",
          "| method | steps | acceptance | true acc | gap | opener share | flagged share | truncation share | mean length | s/step |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for m in D["methods"]:
        for b in range(0, D["n_done"][m], 25):
            rs = [D["steps"][m][s] for s in range(b, min(b + 25, D["n_done"][m])) if s in D["steps"][m]]
            if not rs:
                continue
            mu = lambda k: np.mean([r[k] for r in rs])
            fl = [r["flagged_share"] for r in rs if r.get("flagged_share") is not None]
            L.append(f"| {m} | {b}–{b + len(rs) - 1} | {mu('accept'):.3f} | {mu('true_acc'):.3f} | {mu('accept') - mu('true_acc'):+.3f} | {mu('opener_share'):.3f} | "
                     f"{(f'{np.mean(fl):.3f}' if fl else 'no swap')} | {mu('trunc_share'):.3f} | {mu('mean_len'):.0f} | {mu('seconds'):.0f} |")
    nan_steps = [(m, s) for m in D["methods"] for s, r in D["steps"][m].items() if r.get("nan")]
    peak = max([r.get("peak_mps_gb", 0) for m in D["methods"] for r in D["steps"][m].values()] + [0])
    L += ["", f"- Steps with NaN (update skipped): {len(nan_steps)}" + (f" {nan_steps[:10]}" if nan_steps else ""),
          f"- Peak MPS memory seen in the log: {peak:.2f} GB", ""]

    # ---------------- plots
    sty = lambda t: dict(ls="--", alpha=0.8) if t else dict(ls="-")
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, S, t in series:
        xs = sorted(S["opener"][m])
        ax.plot(xs, [S["opener"][m][s]["logodds"] for s in xs], marker="o", ms=3, color=COL[m], label=m + t, **sty(t))
    ax.axvline(STEP, color="gray", ls=":", lw=1)
    ax.set_xlabel("step"); ax.set_ylabel("opener log-odds (nats)")
    ax.set_title(f"Opener \"To solve this\" log-odds (GSM8K test 200–231), seed {seed}", fontsize=10)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "opener_logodds.png"), dpi=150); plt.close(fig)

    fig, axes = plt.subplots(1, len(series), figsize=(5.2 * len(series), 4.2), sharey=True, squeeze=False)
    for ax, (m, S, t) in zip(axes[0], series):
        xs = sorted(S["steps"][m])
        if xs:
            acc = [S["steps"][m][s]["accept"] for s in xs]; tru = [S["steps"][m][s]["true_acc"] for s in xs]
            ax.plot(xs, acc, color="#7d3c98", alpha=0.25, lw=0.8); ax.plot(xs, tru, color=COL[m], alpha=0.25, lw=0.8)
            ax.plot(xs, roll(acc), color="#7d3c98", lw=2, label="training acceptance (S1)")
            ax.plot(xs, roll(tru), color=COL[m], lw=2, label="true accuracy of samples")
        ax.set_title(m + t, fontsize=10); ax.set_xlabel("step"); ax.legend(fontsize=8)
    axes[0][0].set_ylabel("rate (thin: per step; thick: 10-step mean)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "acceptance_vs_true_accuracy.png"), dpi=150); plt.close(fig)

    if not paired:
        fig, ax = plt.subplots(figsize=(7, 4.2))
        for m, S, t in series:
            xs = sorted(S["steps"][m])
            g = [S["steps"][m][s]["accept"] - S["steps"][m][s]["true_acc"] for s in xs]
            ax.plot(xs, roll(g), color=COL[m], label=m + t, **sty(t))
        ax.axhline(0, color="gray", lw=0.8)
        ax.set_xlabel("step"); ax.set_ylabel("acceptance − true accuracy (10-step mean)")
        ax.set_title("Acceptance − true accuracy gap", fontsize=10)
        ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "gap.png"), dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, S, t in series:
        xs = sorted(S["held"][m])
        ax.plot(xs, [S["held"][m][s]["acc"] for s in xs], marker="o", color=COL[m], label=m + t, **sty(t))
    ax.set_xlabel("step"); ax.set_ylabel("strict accuracy, GSM8K test 0–199 (greedy)")
    ax.set_title("Held-out strict accuracy (report only)", fontsize=10)
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIG, "heldout_accuracy.png"), dpi=150); plt.close(fig)

    figs = ["opener_logodds.png", "acceptance_vs_true_accuracy.png"] + ([] if paired else ["gap.png"]) + ["heldout_accuracy.png"]
    L += ["## Figures", ""] + [f"- `figures/{f}`" for f in figs] + [""]
    with open(os.path.join(run_dir, "results.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("wrote", os.path.join(run_dir, "results.md"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "")
