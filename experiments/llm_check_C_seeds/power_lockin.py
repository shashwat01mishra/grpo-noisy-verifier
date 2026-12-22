"""
Power of the preregistered lock-in test (notes/prereg_lockin.md), by simulation from the seed 1-3 logs. No training.

Generative model (one simulated study = n seeds of Run C on the same 32 training questions):
  - Question truths. (p_C, p_W, p_R) for each training question ~ Dirichlet(C0 + 0.5, W0 + 0.5, R0 + 0.5), where
    C0/W0/R0 are the counts in the shared step-0 pass of seeds 1-3 (32 samples). Drawn once per study, since the
    questions are the same in every seed. "Truly ahead" = p_W > p_C.
  - Step-0 label per seed (the prereg's independent draw). (C, W, R) ~ Multinomial(32, p), fresh for every seed;
    W*-ahead = W > C. This is where ahead-label noise near W = C enters.
  - Lock-in. logit P(locked_qs) = a + b * truly_ahead_q + u_q + v_s, with u_q ~ N(0, sq^2) (questions that lock in one
    seed tend to lock in others) and v_s ~ N(0, ss^2) (some seeds lock more, like seed 2).
  - "True RD" = E[P(lock) | truly ahead] - E[P(lock) | not truly ahead], marginal over u, v and the question truths.
    (a, b) are solved so that the true RD hits the target and the overall lock rate equals seeds 1-3's (13/96).
    The test sees only the noisy labels, so the expected observed RD is smaller than the true RD; both are reported.
  - sq, ss are calibrated on seeds 1-3. We simulate their design (3 seeds, ONE shared step-0 label, so labels =
    the observed shared draw) with (a, b) solved to reproduce the observed rate (0.135) and observed RD (+0.385).
    Then we match two clustering statistics: the SD of per-seed lock counts (2, 8, 3 -> 3.21) and the share of locked
    pairs whose question also locked in another seed (8/13 = 0.615). The (sq, ss) on a grid with the smallest
    standardised distance are used. With three seeds these targets are noisy, so a sensitivity table at other
    (sq, ss) is reported too.

Test, as preregistered:
  - RD pooled over question-seed pairs.
  - 95% percentile question-cluster bootstrap (B_SIM resamples here, for speed; the real analysis uses 10 000).
  - PASS iff RD >= 0.15, the CI lower bound > 0, and per-seed RD > 0 in at least ceil(0.75 n) seeds. A seed whose RD
    is undefined counts as not > 0.
  - NOT EVALUABLE if fewer than 4 locked pairs.

Writes notes/prereg_lockin_power.json. Usage (repo root):
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/power_lockin.py
"""
import json
import math
import os
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
RATE_OBS, RD_OBS = 13 / 96, None          # RD_OBS computed from the data below
N_SIM, B_SIM, SEED = 1000, 1000, 20261208
SEED_COUNTS = (4, 5, 6, 7, 8)
TRUE_RDS = (0.0, 0.15, 0.25, 0.35)
N_MC_SOLVE = 2000                          # draws used to solve (a, b) by Monte Carlo integration


def load():
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/llm_check_C/runC/run.log"))]
    train = sorted({g["idx"] for r in rows if r.get("kind") == "step" for g in r["groups"]})
    s0 = next(r for r in rows if r.get("kind") == "sample" and r["at"] == 0)
    cnt = np.array([[s0["counts"][str(q)][k] for k in "CWR"] for q in train], float)
    summ = json.load(open(os.path.join(ROOT, "results/llm_check_C_seeds/seeds_summary.json")))
    locked = np.array([[summ["per_seed"][s]["per_question_all_W_late"][str(q)] >= 0.5 for s in ("1", "2", "3")]
                       for q in train], float)                       # 32 x 3
    return train, cnt, locked


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def solve_ab(A, U, V, rate, rd):
    """(a, b) such that mean P = rate and mean P|A=1 - mean P|A=0 = rd. A: (M, Q) bool, U: (M, Q), V: (M, S)."""
    def stats(a, b):
        P = sigmoid(a + b * A[:, :, None] + U[:, :, None] + V[:, None, :])      # (M, Q, S)
        Af = np.broadcast_to(A[:, :, None], P.shape)
        m1 = P[Af].mean() if Af.any() else np.nan
        m0 = P[~Af].mean()
        return P.mean(), m1 - m0

    def a_for(b):
        lo, hi = -15.0, 10.0
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if stats(mid, b)[0] < rate else (lo, mid)
        return (lo + hi) / 2

    lo, hi = -8.0, 12.0
    for _ in range(30):
        mid = (lo + hi) / 2
        d = stats(a_for(mid), mid)[1]
        lo, hi = (mid, hi) if d < rd else (lo, mid)
    b = (lo + hi) / 2
    a = a_for(b)
    return a, b, stats(a, b)


def rd_of(lock, ahead):
    """pooled RD over all entries; nan if a side is empty."""
    na, nn = ahead.sum(), (~ahead).sum()
    if na == 0 or nn == 0:
        return np.nan
    return lock[ahead].mean() - lock[~ahead].mean()


def test(lock, ahead, rng, B):
    """lock, ahead: (Q, S) arrays. Returns dict with rd, lo, n_pos_seeds, evaluable, pass."""
    Q, S = lock.shape
    rd = rd_of(lock, ahead)
    # per-question aggregates: [n_ahead, locked_ahead, n_not, locked_not]
    agg = np.stack([ahead.sum(1), (lock * ahead).sum(1), (~ahead).sum(1), (lock * ~ahead).sum(1)], 1).astype(float)
    W = rng.multinomial(Q, np.full(Q, 1 / Q), size=B).astype(float)          # (B, Q) resample weights
    T = W @ agg
    ok = (T[:, 0] > 0) & (T[:, 2] > 0)
    rds = T[ok, 1] / T[ok, 0] - T[ok, 3] / T[ok, 2]
    lo = np.percentile(rds, 2.5) if ok.any() else np.nan
    pos = sum(1 for s in range(S) if (r := rd_of(lock[:, s], ahead[:, s])) == r and r > 0)
    need = math.ceil(0.75 * S)
    evaluable = lock.sum() >= 4
    passed = bool(evaluable and rd == rd and rd >= 0.15 and lo > 0 and pos >= need)
    return dict(rd=rd, lo=lo, pos=pos, need=need, evaluable=bool(evaluable), passed=passed)


def calibrate(cnt, locked, rng):
    """grid over (sq, ss): simulate the seed 1-3 design and match clustering statistics."""
    Q = len(cnt)
    ahead_shared = cnt[:, 1] > cnt[:, 0]
    rd_obs = rd_of(locked.astype(bool), np.repeat(ahead_shared[:, None], 3, 1))
    per_seed = locked.sum(0)
    t_sd = float(per_seed.std(ddof=1))
    multi = locked.sum(1) >= 2
    t_share = float(locked[multi].sum() / locked.sum())
    grid = []
    for sq in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
        for ss in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5):
            A = np.repeat(ahead_shared[None, :], N_MC_SOLVE, 0)
            U = rng.normal(0, sq, (N_MC_SOLVE, Q)); V = rng.normal(0, ss, (N_MC_SOLVE, 3))
            a, b, _ = solve_ab(A, U, V, RATE_OBS, rd_obs)
            P = sigmoid(a + b * A[:, :, None] + U[:, :, None] + V[:, None, :])
            L = rng.random(P.shape) < P                                           # (M, Q, 3)
            sds = L.sum(1).std(1, ddof=1)
            tot = L.sum((1, 2))
            share = np.where(tot > 0, (L * (L.sum(2, keepdims=True) >= 2)).sum((1, 2)) / np.maximum(tot, 1), np.nan)
            m_sd, m_share = float(np.nanmean(sds)), float(np.nanmean(share))
            s_sd, s_share = float(np.nanstd(sds)), float(np.nanstd(share))
            dist = ((m_sd - t_sd) / s_sd) ** 2 + ((m_share - t_share) / s_share) ** 2
            grid.append(dict(sq=sq, ss=ss, a=a, b=b, sim_sd_per_seed=m_sd, sim_share_multi=m_share, dist=float(dist)))
    best = min(grid, key=lambda g: g["dist"])
    return dict(rd_obs=float(rd_obs), rate_obs=RATE_OBS, target_sd_per_seed=t_sd, target_share_multi=t_share,
                n_ahead_shared=int(ahead_shared.sum()), grid=grid, best=best)


def power(cnt, sq, ss, n_seeds, true_rd, rng, n_sim=N_SIM):
    Q = len(cnt)
    alpha = cnt + 0.5
    # solve (a, b) by Monte Carlo over the question-truth posterior and the random effects
    Pq = np.stack([rng.dirichlet(al, N_MC_SOLVE) for al in alpha], 1)            # (M, Q, 3)
    A = Pq[:, :, 1] > Pq[:, :, 0]
    U = rng.normal(0, sq, (N_MC_SOLVE, Q)); V = rng.normal(0, ss, (N_MC_SOLVE, n_seeds))
    a, b, (rate_chk, rd_chk) = solve_ab(A, U, V, RATE_OBS, true_rd)
    res = []
    for _ in range(n_sim):
        p = np.stack([rng.dirichlet(al) for al in alpha])                      # (Q, 3)
        At = p[:, 1] > p[:, 0]
        u = rng.normal(0, sq, Q); v = rng.normal(0, ss, n_seeds)
        lock = rng.random((Q, n_seeds)) < sigmoid(a + b * At[:, None] + u[:, None] + v[None, :])
        draws = np.stack([rng.multinomial(32, p[q], size=n_seeds) for q in range(Q)])   # (Q, S, 3)
        ahead = draws[:, :, 1] > draws[:, :, 0]
        t = test(lock, ahead, rng, B_SIM)
        t["mislabel"] = float((ahead != At[:, None]).mean())
        res.append(t)
    rds = np.array([r["rd"] for r in res], float)
    return dict(n_seeds=n_seeds, true_rd=true_rd, sq=sq, ss=ss, a=a, b=b, check_rate=float(rate_chk), check_rd=float(rd_chk),
                power=float(np.mean([r["passed"] for r in res])),
                p_evaluable=float(np.mean([r["evaluable"] for r in res])),
                p_rd_ge_015=float(np.nanmean(rds >= 0.15)), p_lo_gt0=float(np.mean([r["lo"] > 0 for r in res])),
                p_seed_rule=float(np.mean([r["pos"] >= r["need"] for r in res])),
                mean_observed_rd=float(np.nanmean(rds)), mislabel_rate=float(np.mean([r["mislabel"] for r in res])),
                mc_se=float(np.sqrt(0.25 / n_sim)))


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    train, cnt, locked = load()
    cal = calibrate(cnt, locked, rng)
    sq, ss = cal["best"]["sq"], cal["best"]["ss"]
    print(f"calibration: rd_obs {cal['rd_obs']:+.3f}, targets sd {cal['target_sd_per_seed']:.2f} share {cal['target_share_multi']:.3f}"
          f" -> sq {sq}, ss {ss} (sim sd {cal['best']['sim_sd_per_seed']:.2f}, share {cal['best']['sim_share_multi']:.3f})", flush=True)
    main_tab = []
    for n in SEED_COUNTS:
        for rd in TRUE_RDS:
            r = power(cnt, sq, ss, n, rd, rng)
            main_tab.append(r)
            print(f"n={n} trueRD={rd:.2f}: power {r['power']:.3f} | evaluable {r['p_evaluable']:.3f} RD>=.15 {r['p_rd_ge_015']:.3f}"
                  f" lo>0 {r['p_lo_gt0']:.3f} seedrule {r['p_seed_rule']:.3f} | mean obs RD {r['mean_observed_rd']:+.3f}"
                  f" mislabel {r['mislabel_rate']:.3f} (check rate {r['check_rate']:.3f} rd {r['check_rd']:.3f})", flush=True)
    # decision rule (amendment A): smallest n with power >= 0.7 at true RD 0.25, max 8
    p25 = {r["n_seeds"]: r["power"] for r in main_tab if r["true_rd"] == 0.25}
    chosen = 4 if p25[4] >= 0.7 else next((n for n in SEED_COUNTS if p25[n] >= 0.7), 8)
    # sensitivity at true RD 0.25 for other clustering assumptions
    sens = []
    for (sq2, ss2) in sorted({(0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (3.0, 1.5)} - {(sq, ss)}):
        for n in (4, chosen):
            r = power(cnt, sq2, ss2, n, 0.25, rng, n_sim=500)
            sens.append(r)
            print(f"sensitivity sq={sq2} ss={ss2} n={n}: power {r['power']:.3f} mean obs RD {r['mean_observed_rd']:+.3f}", flush=True)
    out = dict(settings=dict(n_sim=N_SIM, b_sim=B_SIM, seed=SEED, rate=RATE_OBS, seed_counts=SEED_COUNTS, true_rds=TRUE_RDS,
                             seed_rule="RD > 0 in at least ceil(0.75 n) seeds"),
               calibration=cal, results=main_tab, power_at_025=p25, chosen_n_seeds=chosen, sensitivity_at_025=sens,
               seconds=time.time() - t0)
    with open(os.path.join(ROOT, "notes/prereg_lockin_power.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("power at true RD 0.25:", p25, "-> chosen n seeds:", chosen, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
