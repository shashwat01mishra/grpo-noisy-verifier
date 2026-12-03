"""
Mechanism, part 3. Predictions and decision rules: results/mechanism3/PREDICTIONS.md (committed before any run).

  step1  R1: P(lock correct | x = theta_c - theta_r at start), logistic crossing vs x = 0
  step2  R2: verifier false-negative rate from the code; crossing on two-answer problems (by construction)
  step3  R3: stationary per-coordinate Adam SNR r(p, q, G) by Monte Carlo; predicted vs actual early drift
  step4  R4: knee vs |m-hat|-weighted and gradient-nonzero sqrt(v-hat) of the minority
  readme rebuild results/mechanism3/README.md
Run from experiments/tier_a:  ../l1/.venv/bin/python mechanism3.py step1
"""
import json
import os
import sys
import time

import numpy as np

import tier_a_i4_u5 as U
import mechanism as M
import mechanism2 as M2
from stepsize_sweep import LRS, GS, MODES, SEEDS, COLORS, MARKERS

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "results", "mechanism3")
P, A, N, NS = M.P, M.A, M.N, M.NS
ci, fci = M.ci, M.fci
SECTION = {}


def save(name, obj):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w") as f:
        json.dump(obj, f, indent=1)


def load(name, d=OUT):
    p = os.path.join(d, name)
    return json.load(open(p)) if os.path.exists(p) else None


def _savefig(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{stem}.{ext}"), dpi=160, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)


def nci(x):
    x = np.asarray(x, float)
    return [float(x[0]), float(np.nanpercentile(x[1:], 2.5)), float(np.nanpercentile(x[1:], 97.5))]


def start_quantities():
    theta, correct, r = M.envs()
    pi = U.softmax(theta)
    idx = np.arange(N)
    acc = r > 0
    wrong = acc.copy(); wrong[idx, correct] = False
    rv = np.argmax(np.where(wrong, pi, -1), 1)
    q = (pi * r).sum(1)
    return dict(theta=theta, correct=correct, r=r, rival=rv, q=q, s_c=pi[idx, correct] / q, s_r=pi[idx, rv] / q,
                x=theta[idx, correct] - theta[idx, rv], n_wrong_acc=wrong.sum(1))


def cells_data():
    qual, data, _ = M2.resolve_data()
    sq = start_quantities()
    for c in qual:
        assert np.array_equal(data[(c["mode"], c["G"], c["lr"])]["s0"], sq["s_c"]), "start shares differ"
    return qual, data, sq


# ----------------------------------------------------------------------------- step 1 (R1)
XG = np.linspace(-6, 6, 241)


def step1():
    t0 = time.time()
    qual, data, sq = cells_data()
    W = M2.weights()
    x = sq["x"]
    cells = []
    for c in qual:
        d = data[(c["mode"], c["G"], c["lr"])]
        res = (d["se"] > 0.99) | (d["se"] < 0.01)
        lc = (d["se"] > 0.99).astype(float)
        a, b = M2.logistic_rows(W * res, x, lc)
        x50 = np.where(b > 0, -a / b, np.nan)
        curve = 1 / (1 + np.exp(-np.clip(a[:, None] + b[:, None] * XG[None], -50, 50)))
        X50 = nci(x50)
        cells.append(dict(mode=c["mode"], G=c["G"], lr=c["lr"], n_resolved=int(res.sum()), n_unresolved=int((~res).sum()),
                          a=nci(a), b=nci(b), x50=X50, undefined_frac_boot=float(np.isnan(x50[1:]).mean()),
                          ci_contains0=bool(X50[1] <= 0 <= X50[2]),
                          p_lc_at_x0=nci(1 / (1 + np.exp(-np.clip(a, -50, 50)))),
                          curve=[float(v) for v in curve[0]], curve_lo=[float(v) for v in np.nanpercentile(curve[1:], 2.5, 0)],
                          curve_hi=[float(v) for v in np.nanpercentile(curve[1:], 97.5, 0)]))
        print(f"  {c['mode']} G={c['G']} lr={c['lr']}: x50 {fci(X50)} contains0 {cells[-1]['ci_contains0']}", flush=True)
    n0 = sum(c["ci_contains0"] for c in cells)
    out = dict(description="R1: logistic P(lock correct | x = log(s_c/s_r) at start) on resolved problems of the 22 "
                           "RESOLVE cells with >= 90% resolved (outcomes from mechanism2/resolve_cells.npz).",
               x_grid=[float(v) for v in XG], cells=cells, n_contains0=n0, n=len(cells),
               x50_point_range=[min(c["x50"][0] for c in cells), max(c["x50"][0] for c in cells)],
               R1=dict(result="PASS" if n0 >= 18 else "FAIL"), seconds=time.time() - t0)
    save("step1_plurality.json", out)
    plot_step1(out, data, sq)
    print(f"step1: {n0}/22 -> {out['R1']['result']}, {out['seconds']:.0f}s")


def plot_step1(o, data, sq):
    plt = M._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for mi, mode in enumerate(MODES):
        a = ax[mi]
        for c in [c for c in o["cells"] if c["mode"] == mode]:
            a.plot(o["x_grid"], c["curve"], color=COLORS[c["G"]], lw=1.3, alpha=0.85)
        for g in GS:
            a.plot([], [], color=COLORS[g], lw=2, label=f"G = {g}")
        a.axvline(0, color="#333333", lw=0.8, ls=":"); a.axhline(0.5, color="#888888", lw=0.8)
        a.set_xlim(-4, 4); a.set_xlabel("x = log(s_c / s_r) at start")
        a.set_title(f"{mode}: P(lock correct | x), every qualifying cell", loc="left", fontsize=8)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 1 (R1): logistic fits overlaid (source: mechanism3/step1_plurality.json)", x=0.01, ha="left")
    _savefig(fig, "step1_overlay")
    plt.close(fig)
    cs = o["cells"]
    nc = 6; nr = int(np.ceil(len(cs) / nc))
    fig, ax = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.4 * nr), sharex=True, sharey=True)
    x = sq["x"]
    for a, c in zip(ax.ravel(), cs):
        d = data[(c["mode"], c["G"], c["lr"])]
        res = (d["se"] > 0.99) | (d["se"] < 0.01)
        xs, ys = x[res], (d["se"][res] > 0.99).astype(float)
        edges = np.quantile(xs, np.linspace(0, 1, 11))
        bi = np.clip(np.searchsorted(edges[1:-1], xs, side="right"), 0, 9)
        a.plot([xs[bi == k].mean() for k in range(10)], [ys[bi == k].mean() for k in range(10)], MARKERS[c["G"]],
               color=COLORS[c["G"]], ms=3)
        a.fill_between(o["x_grid"], c["curve_lo"], c["curve_hi"], color=COLORS[c["G"]], alpha=0.2, lw=0)
        a.plot(o["x_grid"], c["curve"], color=COLORS[c["G"]], lw=1.3)
        a.axvline(0, color="#333333", lw=0.8, ls=":"); a.axhline(0.5, color="#888888", lw=0.6)
        a.set_xlim(-5, 5)
        a.set_title(f"{c['mode']} G={c['G']} lr={c['lr']}\nx50 {c['x50'][0]:+.2f} [{c['x50'][1]:+.2f}, {c['x50'][2]:+.2f}]",
                    fontsize=7, loc="left")
        a.tick_params(labelsize=6)
    for a in ax.ravel()[len(cs):]:
        a.axis("off")
    fig.suptitle("Step 1 (R1): per cell, logistic fit with 95% band, decile-bin means (source: step1_plurality.json)",
                 x=0.01, ha="left", fontsize=9)
    _savefig(fig, "step1_cells")
    plt.close(fig)


def sec_r1(o):
    L = [f"**{o['R1']['result']}.** Rule: the CI of x50 (where the fit crosses 0.5) contains 0 in ≥ 18/22 cells; it does in "
         f"{o['n_contains0']}/{o['n']}. Point estimates of x50 range from {o['x50_point_range'][0]:+.3f} to {o['x50_point_range'][1]:+.3f}. "
         "Source: `step1_plurality.json`.", "", "![overlay](step1_overlay.png)", "", "![per cell](step1_cells.png)", "",
         "x = log(s_c / s_r) = θ_c − θ_r at start; r = the accepted wrong answer with the largest start share. All resolved "
         "problems are used, whatever their number of accepted answers. The fits are steep (slope b in the table), so P(lock correct) "
         "at exactly x = 0 swings between near 0 and near 1 for x50 offsets of a few hundredths; x50 is the statistic to read. "
         "Where b is very large the data are close to separated and x50 is only located within the gap between the last "
         "locked-wrong and first locked-correct problem, so its bootstrap CI is unreliable there (e.g. step G = 8 lr 0.01, "
         "the one cell whose CI excludes 0).", "",
         "| mode | G | lr | resolved (unresolved) | slope b [95% CI] | x50 [95% CI] | P(lock correct) at x = 0 [95% CI] | CI contains 0 |",
         "|---|---|---|---|---|---|---|---|"]
    for c in o["cells"]:
        L.append(f"| {c['mode']} | {c['G']} | {c['lr']} | {c['n_resolved']} ({c['n_unresolved']}) | {c['b'][0]:.2f} [{c['b'][1]:.2f}, "
                 f"{c['b'][2]:.2f}] | {fci(c['x50'])} | {c['p_lc_at_x0'][0]:.3f} [{c['p_lc_at_x0'][1]:.3f}, {c['p_lc_at_x0'][2]:.3f}] | "
                 f"{'yes' if c['ci_contains0'] else 'no'} |")
    return L


SECTION["R1"] = ("R1 (plurality)", "step1_plurality.json", sec_r1)


# ----------------------------------------------------------------------------- step 2 (R2)
def find_line(path, text):
    with open(os.path.join(HERE, path)) as f:
        for i, line in enumerate(f, 1):
            if text in line:
                return i, line.strip()
    raise ValueError(text)


def step2():
    t0 = time.time()
    qual, data, sq = cells_data()
    src = [("tier_a_i4_u5.py", "acc[i, correct[i]] = True"), ("tier_a_i4_u5.py", "fa[correct[i]] = False"),
           ("tier_a_i4_u5.py", "rr = np.take_along_axis(r, a, 1)"), ("stepsize_resolve.py", "rr = np.take_along_axis(r, a, -1)"),
           ("stepsize_resolve.py", "envs = {s: U.u5_env(s) for s in SEEDS}"), ("stepsize_sweep.py", "theta, correct, r = U.u5_env(seed)")]
    lines = [dict(file=f"experiments/tier_a/{f}", line=find_line(f, t)[0], text=find_line(f, t)[1]) for f, t in src]
    idx = np.arange(N)
    fn_per_seed = [float(1 - sq["r"][s * P:(s + 1) * P][np.arange(P), sq["correct"][s * P:(s + 1) * P]].mean()) for s in range(NS)]
    fn_rows = [dict(mode=c["mode"], G=c["G"], lr=c["lr"], fn_rate=0.0) for c in qual]
    two = sq["n_wrong_acc"] == 1
    W = M2.weights()
    cells = []
    for c in qual:
        d = data[(c["mode"], c["G"], c["lr"])]
        res = (d["se"] > 0.99) | (d["se"] < 0.01)
        cells.append(dict(mode=c["mode"], G=c["G"], lr=c["lr"], n_two=int(two.sum()), n_two_resolved=int((two & res).sum())))
    pooled = any(c["n_two_resolved"] < 20 for c in cells)
    units = []
    if not pooled:
        for c in cells:
            d = data[(c["mode"], c["G"], c["lr"])]
            A_ = M2.analyse_cell(d["s0"], d["se"], W, mask=two)
            units.append(dict(unit=f"{c['mode']} G={c['G']} lr={c['lr']}", mode=c["mode"], G=c["G"], lr=c["lr"],
                              n_resolved=A_["n_resolved"], crossing=A_["crossing"], undefined_frac_boot=A_["crossing_undefined_frac_boot"],
                              x0=A_["logistic_x0"], steepness=A_["steepness"], nonlinear=A_["nonlinear"],
                              mean_excess=A_["mean_excess"], ci_contains_05=bool(A_["crossing"][1] <= 0.5 <= A_["crossing"][2]),
                              ci_above_05=bool(A_["crossing"][1] > 0.5)))
            u = units[-1]
            print(f"  {u['unit']}: n {u['n_resolved']} crossing {fci(u['crossing'])} x0 {fci(u['x0'])}", flush=True)
    else:
        raise NotImplementedError("pooling by G (rule in PREDICTIONS.md) is needed: a cell has < 20 resolved two-answer problems")
    fn_zero = all(r_["fn_rate"] == 0 for r_ in fn_rows) and max(fn_per_seed) == 0
    k = sum(u["ci_contains_05"] if fn_zero else u["ci_above_05"] for u in units)
    need = int(np.ceil(0.8 * len(units)))
    out = dict(description="R2: verifier false-negative rate on the correct answer (from code), and the crossing of "
                           "P(lock correct | start share) on two-answer problems (exactly one accepted wrong answer by construction).",
               code_lines=lines, fn_check_from_accept_table=dict(per_seed_fn_rate=fn_per_seed),
               fn_rows=fn_rows, fn_zero=fn_zero, two_answer=dict(n_problems=int(two.sum()), cells=cells, pooled=pooled),
               units=units, branch="FN = 0: CI contains 0.5" if fn_zero else "FN > 0: CI above 0.5",
               n_meeting=k, n_units=len(units), needed=need, R2=dict(result="PASS" if k >= need else "FAIL"),
               seconds=time.time() - t0)
    save("step2_second_bias.json", out)
    plot_step2(out)
    print(f"step2: {k}/{len(units)} (need {need}) -> {out['R2']['result']}, {out['seconds']:.0f}s")


def plot_step2(o):
    plt = M._mpl()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for mi, mode in enumerate(MODES):
        a = ax[mi]
        for g in GS:
            us = [u for u in o["units"] if u["mode"] == mode and u["G"] == g]
            if not us:
                continue
            xx = np.array([u["lr"] for u in us]) * {4: 0.94, 8: 1.0, 16: 1.06}[g]
            y = [u["crossing"] for u in us]
            a.errorbar(xx, [v[0] for v in y], yerr=[[v[0] - v[1] for v in y], [v[2] - v[0] for v in y]], fmt=MARKERS[g],
                       color=COLORS[g], ms=5, capsize=3, label=f"G = {g}")
        a.axhline(0.5, color="#333333", lw=0.8, ls=":")
        a.set_xscale("log"); a.set_xlabel("Adam learning rate")
        a.set_title(f"{mode}: two-answer problems, crossing of P(lock correct | s_c) with identity (95% CI)", loc="left", fontsize=8)
        a.legend(fontsize=7, frameon=False)
    fig.suptitle("Step 2 (R2): two-answer crossing per cell (source: mechanism3/step2_second_bias.json)", x=0.01, ha="left")
    _savefig(fig, "step2_two_answer")
    plt.close(fig)


def sec_r2(o):
    L = [f"**{o['R2']['result']}.** Branch: {o['branch']} (the FN rate is 0, see (a)). Units meeting it: {o['n_meeting']}/{o['n_units']} "
         f"(rule: ≥ {o['needed']}). Source: `step2_second_bias.json`.", "",
         "### (a) False-negative rate of the verifier on the correct answer", "",
         "From the code, not from runs. Every cell (sweep, resolve, mechanism replays) builds its verifier with `u5_env` and rewards a "
         "sampled answer by looking it up in that fixed accept table:", ""]
    for x in o["code_lines"]:
        L.append(f"- `{x['file']}:{x['line']}`: `{x['text']}`")
    L += ["", "The correct answer is never drawn as a false accept and is set to accepted for every problem, and the reward is a "
          "deterministic table lookup, so the false-negative rate on the correct answer is 0 in every cell config. Check on the "
          f"tables themselves (`step2_second_bias.json` → `fn_check_from_accept_table`): per-seed FN rate {o['fn_check_from_accept_table']['per_seed_fn_rate']}.", "",
          "| mode | G | lr | FN rate on the correct answer |", "|---|---|---|---|"]
    for r_ in o["fn_rows"]:
        L.append(f"| {r_['mode']} | {r_['G']} | {r_['lr']} | {r_['fn_rate']:g} |")
    L += ["", "### (b) Two-answer problems by construction", "",
          f"{o['two_answer']['n_problems']}/200 problems have exactly one accepted wrong answer in `u5_env`'s table. Every cell has "
          f"≥ 20 of them resolved, so the unit is the cell (no pooling): {'pooled' if o['two_answer']['pooled'] else 'not pooled'}.", "",
          "![step 2](step2_two_answer.png)", "",
          "| mode | G | lr | resolved two-answer problems | crossing x* [95% CI] | logistic x0 [95% CI] | steepness at x* | non-linear (cubic test) | mean excess [95% CI] | CI contains 0.5 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for u in o["units"]:
        L.append(f"| {u['mode']} | {u['G']} | {u['lr']} | {u['n_resolved']} | {fci(u['crossing'])} | {fci(u['x0'])} | "
                 f"{u['steepness'][0]:.2f} | {'yes' if u['nonlinear'] else 'no'} | {fci(u['mean_excess'])} | {'yes' if u['ci_contains_05'] else 'no'} |")
    return L


SECTION["R2"] = ("R2 (second bias)", "step2_second_bias.json", sec_r2)


# ----------------------------------------------------------------------------- step 3 (R3)
PGRID = np.round(np.arange(0.02, 0.99, 0.04), 2)
QGRID = np.array([0.05, 0.15, 0.3, 0.45, 0.6, 0.8])
STEPS, BURN, EPS = 8000, 4000, 1e-8


def mc_r(seed, chains, steps=STEPS, burn=BURN, log=None):
    Pm, Qm, Gm = np.meshgrid(PGRID, QGRID, np.array(GS), indexing="ij")
    p, q, G = Pm.ravel(), Qm.ravel(), Gm.ravel()
    pa = (p * q)[:, None]; po = ((1 - p) * q / (1 - p * q))[:, None]; Gc = G[:, None]
    rng = np.random.default_rng(seed)
    sh = (len(p), chains)
    m = np.zeros(sh); v = np.zeros(sh); acc = np.zeros(sh)
    t0 = time.time()
    for t in range(1, steps + 1):
        na = rng.binomial(np.broadcast_to(Gc, sh), np.broadcast_to(pa, sh))
        no = rng.binomial(Gc - na, np.broadcast_to(po, sh))
        g = na / Gc * (1 - (na + no) / Gc)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        if t > burn:
            acc += (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + EPS)
        if log and t % 2000 == 0:
            log(f"    seed {seed}: step {t}, {time.time() - t0:.0f}s")
    return (acc.mean(1) / (steps - burn)).reshape(len(PGRID), len(QGRID), len(GS))


def interp_r(R, p, q, gi):
    """Bilinear in (p, q), clamped to the grid; R (np, nq, nG)."""
    p = np.clip(p, PGRID[0], PGRID[-1]); q = np.clip(q, QGRID[0], QGRID[-1])
    i = np.clip(np.searchsorted(PGRID, p) - 1, 0, len(PGRID) - 2); j = np.clip(np.searchsorted(QGRID, q) - 1, 0, len(QGRID) - 2)
    fp = (p - PGRID[i]) / (PGRID[i + 1] - PGRID[i]); fq = (q - QGRID[j]) / (QGRID[j + 1] - QGRID[j])
    Z = R[..., gi]
    return ((1 - fp) * (1 - fq) * Z[i, j] + fp * (1 - fq) * Z[i + 1, j] + (1 - fp) * fq * Z[i, j + 1] + fp * fq * Z[i + 1, j + 1])


def step3_time():
    t0 = time.time()
    mc_r(1, 400, steps=50, burn=0)
    per = (time.time() - t0) / 50
    est = per * STEPS * 2
    print(f"  {per * 1e3:.1f} ms per step at 400 chains; estimate for two seeds x {STEPS} steps: {est / 60:.1f} min")
    return dict(ms_per_step=per * 1e3, estimate_two_seeds_s=est)


def step3():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    timing = step3_time()
    chains, tries = 400, []
    while True:
        R1_ = mc_r(1, chains, log=log); R2_ = mc_r(2, chains, log=log)
        mx = np.maximum(np.abs(R1_), np.abs(R2_))
        big = mx >= 0.01
        rel = float((np.abs(R1_ - R2_)[big] / mx[big]).max())
        tries.append(dict(chains=chains, max_rel_diff=rel, n_big=int(big.sum()), n_small=int((~big).sum()),
                          max_abs_diff_small=float(np.abs(R1_ - R2_)[~big].max()) if (~big).any() else None))
        log(f"  chains {chains}: max rel diff {rel:.4f} over {big.sum()} entries")
        if rel < 0.01 or len(tries) == 3:
            break
        chains *= 2
    R = (R1_ + R2_) / 2
    np.savez_compressed(os.path.join(OUT, "step3_r_table.npz"), r=R, r_seed1=R1_, r_seed2=R2_, p=PGRID, q=QGRID, G=np.array(GS))
    t_mc = time.time() - t0
    sq = start_quantities()
    pp = np.load(os.path.join(M.SWEEP, "per_problem.npz"))
    lr = 0.05
    fits, store = [], {}
    for gi, Gs in enumerate(GS):
        pred, act, kps, repro = [], [], [], 0.0
        for si, seed in enumerate(SEEDS):
            d = M2.run(seed, Gs, lr, "step")
            repro = max(repro, float(np.abs(d["s1"] - pp["share1"][MODES.index("step"), gi, LRS.index(lr), si]).max()))
            assert np.array_equal(d["w"], sq["rival"][si * P:(si + 1) * P])
            kp, _, _ = M2.early_stats(d)
            sl = slice(si * P, (si + 1) * P)
            pr = lr * (interp_r(R, sq["s_c"][sl], sq["q"][sl], gi) - interp_r(R, sq["s_r"][sl], sq["q"][sl], gi))
            ac = np.where(kp > 0, (d["gap"][np.maximum(kp, 0), np.arange(P)] - d["gap"][0]) / np.maximum(kp, 1), np.nan)
            pred.append(pr); act.append(ac); kps.append(kp)
        pred, act, kps = np.concatenate(pred), np.concatenate(act), np.concatenate(kps)
        ok = kps > 0
        r2, slope, icpt = M2.r2_fit(pred[ok], act[ok])
        store[f"G{Gs}_pred"], store[f"G{Gs}_act"], store[f"G{Gs}_kp"] = pred, act, kps
        fits.append(dict(G=Gs, lr=lr, mode="step", n_used=int(ok.sum()), n_excluded_kp0=int((~ok).sum()),
                         K_median=float(np.median(kps)), r2=r2, slope=slope, intercept=icpt, repro_max_abs_share_diff=repro,
                         ok=bool(r2 >= 0.5 and 0.5 <= slope <= 2)))
        log(f"  G={Gs}: R2 {r2:.3f} slope {slope:.3f} n {ok.sum()} (k_p = 0: {(~ok).sum()}) repro {repro}")
    np.savez_compressed(os.path.join(OUT, "step3_drift.npz"), **store)
    qmed = float(np.median(sq["q"]))
    qi = int(np.argmin(np.abs(QGRID - qmed)))
    out = dict(description="R3: stationary per-coordinate Adam SNR r(p, q, G) by Monte Carlo, and predicted vs actual early drift "
                           "of theta_c - theta_r (lr 0.05, step mode).",
               mc=dict(steps=STEPS, burn_in=BURN, chains_final=chains, samples_per_point=chains * (STEPS - BURN),
                       p_grid=PGRID.tolist(), q_grid=QGRID.tolist(), convergence=tries, converged=tries[-1]["max_rel_diff"] < 0.01,
                       timing=timing),
               q_median_start=qmed, q_table=float(QGRID[qi]),
               r_table_at_q=[[float(R[i, qi, g]) for g in range(len(GS))] for i in range(len(PGRID))],
               fits=fits, R3=dict(result="PASS" if all(f["ok"] for f in fits) else "FAIL"),
               seconds=dict(monte_carlo=t_mc, total=time.time() - t0))
    save("step3_snr.json", out)
    plot_step3(out, R, store)
    log(f"step3: {out['R3']['result']}; {out['seconds']['total']:.0f}s")


def plot_step3(o, R, store):
    plt = M._mpl()
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8), gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1], wspace=0.55))
    T = np.array(o["r_table_at_q"])
    im = ax[0].imshow(T, aspect="auto", origin="lower", cmap="Blues", extent=[-0.5, len(GS) - 0.5, PGRID[0] - 0.02, PGRID[-1] + 0.02])
    ax[0].set_xticks(range(len(GS))); ax[0].set_xticklabels([f"G={g}" for g in GS]); ax[0].set_ylabel("p (share of accepted mass)")
    ax[0].set_title(f"r(p, G) at q = {o['q_table']}", loc="left", fontsize=8)
    fig.colorbar(im, ax=ax[0], fraction=0.08, pad=0.04)
    for a, f in zip(ax[1:], o["fits"]):
        g = f["G"]
        x, y = store[f"G{g}_pred"], store[f"G{g}_act"]
        ok = ~np.isnan(y)
        a.scatter(x[ok], y[ok], s=10, color=COLORS[g], marker=MARKERS[g], edgecolor="white", linewidth=0.4)
        lim = [np.nanmin([x[ok].min(), y[ok].min()]), np.nanmax([x[ok].max(), y[ok].max()])]
        a.plot(lim, lim, color="#888888", lw=0.8)
        a.plot(lim, [f["intercept"] + f["slope"] * v for v in lim], color="#333333", lw=1, ls="--")
        a.set_title(f"G = {g}: R² {f['r2']:.3f}, slope {f['slope']:.2f}, n {f['n_used']}", loc="left", fontsize=8)
        a.set_xlabel("predicted drift per step"); a.set_ylabel("actual mean drift per step (first K)")
    fig.suptitle("Step 3 (R3): stationary SNR table and predicted vs actual early drift (source: mechanism3/step3_snr.json)",
                 x=0.01, ha="left")
    _savefig(fig, "step3_snr")
    plt.close(fig)


def sec_r3(o):
    mc = o["mc"]; cv = mc["convergence"][-1]
    L = [f"**{o['R3']['result']}.** Rule: R² ≥ 0.5 and slope ∈ [0.5, 2] at every G. Source: `step3_snr.json` → `fits`.", "",
         "![step 3](step3_snr.png)", "",
         "| G | problems used | excluded (k_p = 0) | median K | R² | slope | intercept | meets rule | replay check |", "|---|---|---|---|---|---|---|---|---|"]
    for f in o["fits"]:
        L.append(f"| {f['G']} | {f['n_used']} | {f['n_excluded_kp0']} | {f['K_median']:.0f} | {f['r2']:.3f} | {f['slope']:.3f} | "
                 f"{f['intercept']:.2e} | {'yes' if f['ok'] else 'no'} | {f['repro_max_abs_share_diff']} |")
    L += ["", f"Monte Carlo (`step3_snr.json` → `mc`): {mc['chains_final']} chains per grid point, {mc['steps']:,} steps each, the first "
          f"{mc['burn_in']:,} discarded, so {mc['samples_per_point']:,} (correlated) samples per point. Two seeds: largest relative "
          f"difference {cv['max_rel_diff']:.4f} over the {cv['n_big']} entries with |r| ≥ 0.01 (converged at < 1%: "
          f"{'yes' if mc['converged'] else 'no'}); the {cv['n_small']} entries with |r| < 0.01 differ by at most "
          f"{cv['max_abs_diff_small'] if cv['max_abs_diff_small'] is not None else 0:.2e} in absolute terms. Full table r(p, q, G) "
          "in `step3_r_table.npz`.", "",
          f"r(p, G) at q = {o['q_table']} (the grid point nearest the median start accepted mass, {o['q_median_start']:.3f}):", "",
          "| p | " + " | ".join(f"G = {g}" for g in GS) + " |", "|---|" + "---|" * len(GS)]
    for p, row in zip(mc["p_grid"], o["r_table_at_q"]):
        L.append(f"| {p:.2f} | " + " | ".join(f"{v:.4f}" for v in row) + " |")
    if "post_hoc" in o:
        L += ["", "Post-hoc diagnostic (chosen after seeing the scatter; does not change the verdict; `step3_snr.json` → `post_hoc`). The "
              "points at exactly ±lr are problems whose share moved by > 0.02 within one batch: Adam's first step is ±lr whatever "
              "the SNR, so a stationary r cannot predict them. Without problems with k_p ≤ 2:", "",
              "| G | problems with k_p ≤ 2 | of which k_p = 1 with actual = ±lr | problems with k_p ≥ 3 | R² (k_p ≥ 3) | slope (k_p ≥ 3) |",
              "|---|---|---|---|---|---|"]
        for p_ in o["post_hoc"]:
            L.append(f"| {p_['G']} | {p_['n_kp_le2']} | {p_['n_first_step_is_pm_lr']} | {p_['n_kp_ge3']} | {p_['r2_kp_ge3']:.3f} | {p_['slope_kp_ge3']:.3f} |")
    return L


def step3_post():
    """Post-hoc (not preregistered, does not decide R3): R² without problems whose share moved by > 0.02 within 2 batches,
    where the actual drift is dominated by Adam's first steps (the first step is +-lr whatever the SNR). Redraws the figure."""
    o = load("step3_snr.json")
    z = np.load(os.path.join(OUT, "step3_drift.npz"))
    R = np.load(os.path.join(OUT, "step3_r_table.npz"))["r"]
    store = {k: z[k] for k in z}
    post = []
    for f in o["fits"]:
        g = f["G"]
        pred, act, kp = store[f"G{g}_pred"], store[f"G{g}_act"], store[f"G{g}_kp"]
        k1 = kp <= 2
        m = kp >= 3
        r2, slope, _ = M2.r2_fit(pred[m], act[m])
        post.append(dict(G=g, n_kp_le2=int((k1 & (kp > 0)).sum()), n_first_step_is_pm_lr=int(np.isclose(np.abs(act[kp == 1]), f["lr"]).sum()),
                         n_kp_ge3=int(m.sum()), r2_kp_ge3=r2, slope_kp_ge3=slope))
    o["post_hoc"] = post
    save("step3_snr.json", o)
    plot_step3(o, R, store)
    print(post)


SECTION["R3"] = ("R3 (predictive SNR)", "step3_snr.json", sec_r3)


# ----------------------------------------------------------------------------- step 4 (R4)
def run_minority(seed, lr, mode, cap=200_000):
    """mechanism2.run (Adam, G = 4, eps 1e-8) logging, for the minority after each batch, sqrt(v-hat), m-hat and the
    batch gradient."""
    theta, correct, r = U.u5_env(seed)
    th = theta.copy()
    rng = np.random.default_rng(50_000 + seed)
    o = U.Adam(th.shape, lr=lr, eps=1e-8)
    acc = r > 0
    idx = np.arange(P)
    sv_l, mh_l, g_l = [], [], []
    n = 0
    while n < cap:
        pi = U.softmax(th)
        if ((pi * r).sum(1) >= 0.99).all():
            break
        g = U.sampled_grad(th, r, 4, rng)
        n += 1
        if not (mode == "skip" and not g.any()):
            th += o.step(g)
        t = max(o.t, 1)
        mh, sv = o.m / (1 - o.b1 ** t), np.sqrt(o.v / (1 - o.b2 ** t))
        mi = np.argmin(np.where(acc, U.softmax(th), np.inf), 1)
        sv_l.append(sv[idx, mi]); mh_l.append(mh[idx, mi]); g_l.append(g[idx, mi])
    pi1 = U.softmax(th)
    return np.array(sv_l), np.array(mh_l), np.array(g_l), pi1[idx, correct] / (pi1 * r).sum(1)


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return float(x[o][np.searchsorted(cw, 0.5 * cw[-1])])


def step4():
    t0 = time.time()
    z = np.load(os.path.join(M2.OUT, "eps_cells.npz"))
    knees = {(c["mode"], c["lr"]): c for c in load("step4_knee.json", M2.OUT)["curves"]}
    curves, repro = [], dict(sv_equal=0, s1_equal=0, n=0)
    for mode in MODES:
        for lr in M.ADAM_LRS3:
            sv, mh, g, s1 = [], [], [], []
            for seed in SEEDS:
                a, b, c, d = run_minority(seed, lr, mode)
                sv.append(a.ravel()); mh.append(b.ravel()); g.append(c.ravel()); s1.append(d)
            sv, mh, g, s1 = (np.concatenate(v) for v in (sv, mh, g, s1))
            key = f"{mode}_{lr}_1e-08"
            repro["n"] += 1
            repro["sv_equal"] += int(np.array_equal(sv, z[f"{key}_sv_min"]))
            repro["s1_equal"] += int(np.array_equal(s1, z[f"{key}_s1"]))
            k = knees[(mode, lr)]
            sa = wmedian(sv, np.abs(mh))
            nz = g != 0
            sb = float(np.median(sv[nz]))
            ra, rb = (None, None) if k["knee"] is None else (k["knee"] / sa, k["knee"] / sb)
            curves.append(dict(mode=mode, lr=lr, knee=k["knee"], stat_a=sa, stat_b=sb, median_q4=k["median_sqrt_vhat_w"],
                               n_entries=int(sv.size), frac_grad_nonzero=float(nz.mean()),
                               ratio_a=ra, ratio_b=rb, log10_a=None if ra is None else float(np.log10(ra)),
                               log10_b=None if rb is None else float(np.log10(rb)),
                               ok_a=bool(ra is not None and abs(np.log10(ra)) <= 1),
                               ok_b=bool(rb is not None and abs(np.log10(rb)) <= 1)))
            c_ = curves[-1]
            print(f"  {mode} lr={lr}: knee {c_['knee']} (a) {sa:.3g} (b) {sb:.3g} log10 a {c_['log10_a']} b {c_['log10_b']}", flush=True)
    na = sum(c["ok_a"] for c in curves)
    out = dict(description="R4: knee of slope vs eps (mechanism2/step4_knee.json) against two statistics of the minority's "
                           "sqrt(v-hat) at eps = 1e-8, G = 4 (replayed).",
               reproduction_vs_mechanism2=repro, curves=curves, n_ok_a=na, n_ok_b=sum(c["ok_b"] for c in curves), n=len(curves),
               R4=dict(result="PASS" if na >= 5 else "FAIL"), seconds=time.time() - t0)
    save("step4_knee_stats.json", out)
    plot_step4(out)
    print(f"step4: (a) {na}/6 -> {out['R4']['result']}; repro {repro}; {out['seconds']:.0f}s")


def plot_step4(o):
    plt = M._mpl()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    labels = [f"{c['mode']}\nlr {c['lr']}" for c in o["curves"]]
    xx = np.arange(len(labels))
    for key, mk, col, lab in (("stat_a", "o", "#257de0", "(a) |m̂|-weighted median √v̂_w"), ("stat_b", "s", "#f47230", "(b) median √v̂_w, g_w ≠ 0"),
                              ("median_q4", "^", "#00b894", "mechanism2 Q4 median")):
        ax.plot(xx, [c[key] for c in o["curves"]], mk, color=col, ms=7, label=lab)
    kn = [c["knee"] for c in o["curves"]]
    ax.plot(xx, kn, "D", mfc="none", mec="#333333", ms=9, label="knee ε")
    for i, k in enumerate(kn):
        ax.fill_between([i - 0.3, i + 0.3], [k / 10] * 2, [k * 10] * 2, color="#c9c9c9", alpha=0.4, lw=0)
    ax.set_yscale("log"); ax.set_xticks(xx); ax.set_xticklabels(labels, fontsize=7)
    ax.set_title("Knee ε (grey: ± one decade) vs minority √v̂ statistics, G = 4", loc="left", fontsize=8)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle("Step 4 (R4) (source: mechanism3/step4_knee_stats.json)", x=0.01, ha="left")
    _savefig(fig, "step4_knee_stats")
    plt.close(fig)


def sec_r4(o):
    r = o["reproduction_vs_mechanism2"]
    L = [f"**{o['R4']['result']}.** Rule: |log10(knee / (a))| ≤ 1 in ≥ 5/6 curves; met by {o['n_ok_a']}/{o['n']}. Secondary (b): "
         f"{o['n_ok_b']}/{o['n']}. Source: `step4_knee_stats.json`.", "", "![step 4](step4_knee_stats.png)", "",
         "| mode | lr | knee ε | (a) |m̂_w|-weighted median √v̂_w | (b) median √v̂_w where g_w ≠ 0 | share of batches with g_w ≠ 0 | knee/(a) | log10 | knee/(b) | log10 | Q4 median (mechanism2) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in o["curves"]:
        f = lambda v, s: "—" if v is None else format(v, s)
        L.append(f"| {c['mode']} | {c['lr']} | {f(c['knee'], 'g')} | {c['stat_a']:.3g} | {c['stat_b']:.3g} | {c['frac_grad_nonzero']:.3f} | "
                 f"{f(c['ratio_a'], '.3g')} | {f(c['log10_a'], '+.2f')} | {f(c['ratio_b'], '.3g')} | {f(c['log10_b'], '+.2f')} | {c['median_q4']:.3g} |")
    L += ["", f"Replay check against `mechanism2/eps_cells.npz`: √v̂_w series identical in {r['sv_equal']}/{r['n']} cells, final shares "
          f"identical in {r['s1_equal']}/{r['n']}. Knee ε values are from `mechanism2/step4_knee.json`."]
    return L


SECTION["R4"] = ("R4 (knee, right statistic)", "step4_knee_stats.json", sec_r4)


# ----------------------------------------------------------------------------- claim status
def claims():
    r1, r2, r3, r4 = (load(f) for f in ("step1_plurality.json", "step2_second_bias.json", "step3_snr.json", "step4_knee_stats.json"))
    m_p3 = load("step3_optim.json", M.OUT)
    m_p2 = load("step2_snr.json", M.OUT)
    m_p1 = load("step1_null.json", M.OUT)
    n2 = load("step5_revised.json", M2.OUT)
    q2 = load("step2_crossing.json", M2.OUT)
    gaps = ", ".join(f"G = {c['G']}: {c['gap'][0]:+.3f}" for c in m_p2["cells"])
    eps = "; ".join(f"{c['mode']} lr {c['lr']}: {c['slopes'][0]:.3f} → {c['slopes'][-1]:.3f}" for c in m_p3["P4"]["curves"])
    r3f = ", ".join(f"G = {f['G']}: R² {f['r2']:.3f}, slope {f['slope']:.2f}" for f in r3["fits"])
    r3p = ", ".join(f"G = {p['G']}: {p['r2_kp_ge3']:.3f}" for p in r3.get("post_hoc", []))
    sa = [c["stat_a"] for c in r4["curves"]]
    kn = sorted({c["knee"] for c in r4["curves"]})
    ex = [c["mean_excess"][0] for c in q2["cells"]]
    xr = [c["crossing"][0] for c in q2["cells"]]
    m_ex = load("step4_resolve_exact.json", M.OUT)["P5"]
    L = ["Judgments made after seeing all results (not preregistered). Each cites the files its evidence comes from.", "",
         "**S1 \"Under sampled Adam, GRPO amplifies whichever accepted answer starts with the largest share.\" SUPPORTED.**", "",
         f"- P(lock correct) against x = log(s_c / s_r) crosses 0.5 at x = 0: x50 CI contains 0 in {r1['n_contains0']}/{r1['n']} resolved cells, "
         f"point estimates {r1['x50_point_range'][0]:+.3f} to {r1['x50_point_range'][1]:+.3f}, and the curve is close to a step "
         "(`mechanism3/step1_plurality.json`). Whichever of the two leading accepted answers starts ahead almost always wins.",
         f"- This is plurality, not majority: in share coordinates the crossing sat at {min(xr):.3f}–{max(xr):.3f} because of problems with three "
         "or more accepted answers (`mechanism2/step2_crossing.json`), and on two-answer problems its CI contains 0.5 "
         f"in {r2['n_meeting']}/{r2['n_units']} cells (`mechanism3/step2_second_bias.json`).",
         "- Scope: the 22 RESOLVE cells with ≥ 90% of problems resolved (lr 0.005–0.2).",
         f"- Qualifier: it is not specific to Adam. Sampled SGD at matched speed amplifies too (observed − null CI > 0 in "
         f"{m_p3['P3']['n_sgd_ci_gt0']}/18 cells, `mechanism/step3_optim.json`; {n2['P3_under_new_null']['sgd_ci_gt0_new']}/"
         f"{n2['P3_under_new_null']['n_estimable']} estimable cells under the recalibrated null, `mechanism2/step5_revised.json`).", "",
         "**S2 \"The amplification is caused by a gap in per-coordinate gradient SNR that shrinks with G.\" REFUTED as worded; a narrower version is OPEN.**", "",
         "- Against \"caused by\": the amplification does not need Adam's per-coordinate normalisation. Sampled SGD, which has no "
         "per-coordinate SNR normalisation, amplifies too, with observed − null at least Adam's in "
         f"{m_p3['P3']['n_sgd_ge_adam']}/18 matched cells (`mechanism/step3_optim.json`), and raising Adam's ε toward SGD raises the slope "
         f"({eps}; `mechanism/step3_optim.json`). Exact Adam (U5b) leaves every correct share where it started: largest |final − start| "
         f"{float(m_ex['max_abs_final_minus_start']):.1e} over 200 problems (`mechanism/step4_resolve_exact.json` → `P5`). So the base "
         "effect is the gradient's own rich-get-richer (each logit's gradient scales with its probability), which Adam's normalisation cancels "
         "when gradients are exact and only partly cancels when they are sampled.",
         f"- For the narrower version (\"what Adam leaves uncancelled tracks an SNR gap that shrinks with G\"): the majority's |m̂|/√v̂ "
         f"exceeds the minority's and the gap shrinks with G ({gaps}; `mechanism/step2_snr.json`), and observed − null falls with G in "
         f"{m_p1['P1']['n_decreasing']}/18 (lr, mode) pairs (`mechanism/step1_null.json`; "
         f"{n2['P1_under_new_null']['n_decreasing_new']}/18 under the recalibrated null, `mechanism2/step5_revised.json`).",
         f"- But the quantitative test failed: the stationary SNR table predicts each problem's early drift with the right slope but "
         f"R² below 0.5 ({r3f}; R3 FAIL, `mechanism3/step3_snr.json`; post hoc, without problems moved within 2 batches: {r3p}). "
         f"And the ε knee does not track the minority's √v̂: statistic (a) is {min(sa):.3f}–{max(sa):.3f} in every curve while the "
         f"knee ranges over {', '.join(f'{k:g}' for k in kn)} (R4 FAIL, `mechanism3/step4_knee_stats.json`). OPEN until a predictor of the "
         "drift that does not rely on stationary Adam statistics passes.", "",
         "**S3 \"There is an additional bias against the correct answer beyond plurality amplification.\" REFUTED in this testbed.**", "",
         "- The verifier never rejects the correct answer (FN rate 0, from the code: `mechanism3/step2_second_bias.json` → `code_lines`), and "
         "the update never sees which accepted answer is correct, so in this testbed no such bias can exist. The data agree: on two-answer "
         f"problems the crossing CI contains 0.5 in {r2['n_meeting']}/{r2['n_units']} cells (`mechanism3/step2_second_bias.json`), and the "
         f"mean excess P(lock correct) − start ({min(ex):+.3f} to {max(ex):+.3f}, `mechanism2/step2_crossing.json`) is what plurality "
         "amplification gives when the correct answer usually starts behind.",
         "- Outside this testbed it is untested: every cell here has FN rate 0, so a verifier that sometimes rejects the correct answer "
         "could still add a bias. That needs a testbed with FN > 0."]
    return L


SECTION["CLAIMS"] = claims


# ----------------------------------------------------------------------------- README
def write_readme():
    L = ["# Mechanism, part 3", "",
         "Generated by `experiments/tier_a/mechanism3.py readme` from the JSON files in this folder. Predictions and decision "
         "rules: `PREDICTIONS.md` (committed before any run, not edited since). Every number names its source file; "
         "`mechanism/…` and `mechanism2/…` mean `results/mechanism/…` and `results/mechanism2/…`; otherwise the file is in this folder.", ""]
    for k in ("R1", "R2", "R3", "R4"):
        title, fname, fn = SECTION[k]
        o = load(fname)
        L += [f"## {title}", ""] + (fn(o) if o is not None else ["**NOT RUN.**"]) + [""]
    if "CLAIMS" in SECTION:
        L += ["## Claim status", ""] + SECTION["CLAIMS"]() + [""]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "readme"
    if cmd != "readme":
        {"step1": step1, "step2": step2, "step3": step3, "step3time": step3_time, "step3post": step3_post, "step4": step4}[cmd]()
    write_readme()
