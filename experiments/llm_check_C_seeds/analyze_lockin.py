"""
Preregistered lock-in test (notes/prereg_lockin.md, with its amendments). Written and committed BEFORE the runs.

Refuses to analyse the study seeds unless --go is passed and every study seed has finished (250 steps, an
independent step-0 draw recorded in run.log). --selftest checks the pipeline on synthetic data and checks that the
loader parses two existing logs (shapes only; it prints no results from them).

Per question-seed pair (32 training questions x each study seed):
  C, W      counts of correct / W* among the 32 samples of that seed's own step-0 pass
  ahead     W > C (ties, incl. 0 = 0, are not ahead)
  late rate fraction of the question's training groups in steps 165-249 that are all-W* (all 8 samples W*)
  locked    late rate >= 0.5

Primary:  RD = P(locked | ahead) - P(locked | not ahead), pooled; 95% percentile bootstrap over questions
          (B = 10 000, numpy default_rng(0); degenerate resamples dropped and counted).
          PASS iff RD >= 0.15 and CI lower bound > 0 and per-seed RD > 0 in >= ceil(0.75 n) seeds
          (undefined per-seed RD counts as not > 0); NOT EVALUABLE if fewer than 4 locked pairs; else FAIL.
Secondary (no pass/fail):
  S1 per-seed 2x2 tables and RD
  S2 P(ahead | locked) vs P(ahead)
  S3 Spearman(x0 = log((W+.5)/(C+.5)), late rate), pooled, question bootstrap CI
  S4 RD at lock thresholds 0.25 and 0.75
  S5 ahead-label stability: share of questions whose ahead label is not the same in every study seed
  S6 seeds 1-3 (shared step-0 draw), same pipeline, labelled hypothesis-generating
  S7 (amendment B) Firth-penalised logistic regressions of locked on (i) C, (ii) lead = log(W+1) - log(C+1),
     (iii) C + lead; question-clustered bootstrap SEs and 95% percentile CIs (B = 10 000, default_rng(1)).
     Interpretive criterion fixed in advance: the race interpretation needs the lead coefficient in (iii) to stay
     positive with C controlled (point > 0 and CI lower bound > 0).
  S8 (amendment B) RD within tertiles of C (cut points = pooled 1/3 and 2/3 quantiles of C; strata C <= q1,
     q1 < C <= q2, C > q2), each with counts and a question-bootstrap CI.

Usage (repo root):
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/analyze_lockin.py --selftest
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/analyze_lockin.py --go
Writes results/llm_check_C_seeds/lockin_test.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
STUDY_SEEDS = (4, 5, 6, 7, 8, 9, 10, 11)   # prereg_lockin.md Amendment 1: power rule -> 8 seeds
HYPOTHESIS_SEEDS = (1, 2, 3)
LATE = (165, 249)
LOCK = 0.5
B = 10_000
STEP0_BASE = 2_000_000


def log_path(s):
    return os.path.join(ROOT, "results/llm_check_C/runC/run.log" if s == 1 else f"results/llm_check_C_seeds/seed{s}/run.log")


def load_seed(s, require_indep=True):
    steps, s0 = {}, None
    for line in open(log_path(s)):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("kind") == "step":
            steps[r["step"]] = r
        elif r.get("kind") == "sample" and r.get("at") == 0:
            s0 = r
    if sorted(steps) != list(range(250)):
        raise SystemExit(f"seed {s}: run incomplete ({len(steps)} steps)")
    if s0 is None:
        raise SystemExit(f"seed {s}: no step-0 sample record")
    if require_indep and s0.get("pool_seed_base") != STEP0_BASE + 10_000 * s:
        raise SystemExit(f"seed {s}: step-0 pass was not the independent draw (pool_seed_base={s0.get('pool_seed_base')})")
    train = sorted({g["idx"] for r in steps.values() for g in r["groups"]})
    late = {q: [] for q in train}
    for st in range(LATE[0], LATE[1] + 1):
        for g in steps[st]["groups"]:
            late[g["idx"]].append(g["W"] == g["C"] + g["W"] + g["R"])
    return [dict(seed=s, q=q, C=s0["counts"][str(q)]["C"], W=s0["counts"][str(q)]["W"], R=s0["counts"][str(q)]["R"],
                 late=float(np.mean(late[q])), n_late=len(late[q])) for q in train]


def arrays(pairs, lock=LOCK):
    q = np.array([p["q"] for p in pairs]); s = np.array([p["seed"] for p in pairs])
    C = np.array([p["C"] for p in pairs], float); W = np.array([p["W"] for p in pairs], float)
    late = np.array([p["late"] for p in pairs])
    return q, s, C, W, late, (W > C), (late >= lock)


def rd(locked, ahead):
    if ahead.sum() == 0 or (~ahead).sum() == 0:
        return float("nan")
    return float(locked[ahead].mean() - locked[~ahead].mean())


def qboot(q, stat, rng, n=B):
    """percentile bootstrap over questions; stat(idx) -> float (nan = degenerate, dropped)."""
    uq = np.unique(q)
    rows = {u: np.flatnonzero(q == u) for u in uq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uq, size=len(uq), replace=True)
        v = stat(np.concatenate([rows[u] for u in pick]))
        if v == v:
            vals.append(v)
    vals = np.array(vals)
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (float("nan"), float("nan")))
    return dict(lo=float(lo), hi=float(hi), se=float(vals.std(ddof=1)) if len(vals) > 1 else float("nan"),
                n_used=int(len(vals)), n_dropped=int(n - len(vals)))


def _rank(x):
    """average ranks (ties share the mean rank)."""
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[order] = np.arange(len(x), dtype=float)
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=r)
    return sums[inv] / cnt[inv]


def spearman(x, y):
    rx, ry = _rank(np.asarray(x, float)), _rank(np.asarray(y, float))
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def firth(X, y, iters=100, tol=1e-8):
    """Firth-penalised logistic regression (Jeffreys prior); X includes the intercept column."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        w = p * (1 - p)
        XtW = X.T * w
        I = XtW @ X
        try:
            Iinv = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            return None
        h = np.einsum("ij,jk,ik->i", X * w[:, None] ** 0.5, Iinv, X * w[:, None] ** 0.5)
        U = X.T @ (y - p + h * (0.5 - p))
        step = Iinv @ U
        b = b + step
        if np.max(np.abs(step)) < tol:
            return b
    return None


def regressions(C, W, locked, q, rng):
    lead = np.log(W + 1) - np.log(C + 1)
    y = locked.astype(float)
    specs = {"i_C": [C], "ii_lead": [lead], "iii_C_lead": [C, lead]}
    names = {"i_C": ["C"], "ii_lead": ["lead"], "iii_C_lead": ["C", "lead"]}
    out = {}
    uq = np.unique(q); rows = {u: np.flatnonzero(q == u) for u in uq}
    for k, cols in specs.items():
        X = np.column_stack([np.ones(len(y))] + cols)
        bhat = firth(X, y)
        boots, failed = [], 0
        for _ in range(B):
            idx = np.concatenate([rows[u] for u in rng.choice(uq, size=len(uq), replace=True)])
            bb = firth(X[idx], y[idx])
            if bb is None:
                failed += 1
            else:
                boots.append(bb)
        boots = np.array(boots)
        coef = {}
        for j, nm in enumerate(names[k], start=1):
            coef[nm] = dict(est=float(bhat[j]) if bhat is not None else None,
                            boot_se=float(boots[:, j].std(ddof=1)) if len(boots) > 1 else None,
                            ci95=[float(x) for x in np.percentile(boots[:, j], [2.5, 97.5])] if len(boots) else None)
        out[k] = dict(coef=coef, intercept=float(bhat[0]) if bhat is not None else None, boot_failed=failed, n=len(y))
    L = out["iii_C_lead"]["coef"]["lead"]
    out["lead_positive_with_C_controlled"] = bool(L["est"] is not None and L["est"] > 0 and L["ci95"] and L["ci95"][0] > 0)
    return out


def analyse(pairs, seeds, primary=True):
    rng0, rng1 = np.random.default_rng(0), np.random.default_rng(1)
    q, s, C, W, late, ahead, locked = arrays(pairs)
    res = dict(seeds=list(seeds), n_pairs=len(pairs), n_locked=int(locked.sum()), n_ahead=int(ahead.sum()))
    res["rd"] = rd(locked, ahead)
    res["rd_ci"] = qboot(q, lambda i: rd(locked[i], ahead[i]), rng0)
    per = {}
    for sd in seeds:
        m = s == sd
        per[int(sd)] = dict(rd=rd(locked[m], ahead[m]), ahead_locked=int((ahead & locked)[m].sum()), ahead_not=int((ahead & ~locked)[m].sum()),
                            notahead_locked=int((~ahead & locked)[m].sum()), notahead_not=int((~ahead & ~locked)[m].sum()))
    res["per_seed"] = per                                                                  # S1
    need = math.ceil(0.75 * len(seeds))
    n_pos = sum(1 for v in per.values() if v["rd"] == v["rd"] and v["rd"] > 0)
    res["seed_rule"] = dict(need=need, n_positive=n_pos)
    if primary:
        if res["n_locked"] < 4:
            res["verdict"] = "NOT EVALUABLE"
        else:
            ok = res["rd"] == res["rd"] and res["rd"] >= 0.15 and res["rd_ci"]["lo"] > 0 and n_pos >= need
            res["verdict"] = "PASS" if ok else "FAIL"
    res["p_ahead_given_locked"] = float(ahead[locked].mean()) if locked.any() else None     # S2
    res["p_ahead"] = float(ahead.mean())
    x0 = np.log((W + 0.5) / (C + 0.5))                                                        # S3
    res["spearman_x0_late"] = dict(est=spearman(x0, late), **qboot(q, lambda i: spearman(x0[i], late[i]), rng0, n=2000))
    res["rd_threshold"] = {str(t): rd(late >= t, ahead) for t in (0.25, 0.75)}               # S4
    lab = {}
    for qq, a in zip(q, ahead):
        lab.setdefault(int(qq), set()).add(bool(a))
    res["label_unstable_share"] = float(np.mean([len(v) > 1 for v in lab.values()]))        # S5
    res["regressions"] = regressions(C, W, locked, q, rng1)                                  # S7
    q1, q2 = np.quantile(C, [1 / 3, 2 / 3])                                                  # S8
    strata = {"C<=q1": C <= q1, "q1<C<=q2": (C > q1) & (C <= q2), "C>q2": C > q2}
    res["c_tertiles"] = dict(q1=float(q1), q2=float(q2), strata={})
    for nm, m in strata.items():
        res["c_tertiles"]["strata"][nm] = dict(n=int(m.sum()), n_ahead=int((ahead & m).sum()), n_locked=int((locked & m).sum()),
                                               rd=rd(locked[m], ahead[m]),
                                               ci=qboot(q[m], lambda i, m=m: rd(locked[m][i], ahead[m][i]), rng0, n=2000))
    return res


def selftest():
    rng = np.random.default_rng(7)
    pairs = []
    for sd in (4, 5, 6, 7):
        for qq in range(32):
            pc, pw = (0.2, 0.5) if qq < 10 else (0.5, 0.15)
            c, w, r = rng.multinomial(32, [pc, pw, 1 - pc - pw])
            lockp = 0.7 if w > c else 0.05
            pairs.append(dict(seed=sd, q=qq, C=int(c), W=int(w), R=int(r), late=float(rng.random() < lockp), n_late=21))
    global B
    B = 500
    res = analyse(pairs, (4, 5, 6, 7))
    assert res["rd"] > 0.4 and res["verdict"] == "PASS", res["rd"]
    assert res["regressions"]["ii_lead"]["coef"]["lead"]["est"] > 0
    null = [dict(p, late=float(rng.random() < 0.15)) for p in pairs]
    rn = analyse(null, (4, 5, 6, 7))
    assert rn["verdict"] in ("FAIL", "NOT EVALUABLE"), rn["verdict"]
    for sd in (2, 3):                                     # loader shapes only; no results printed
        ps = load_seed(sd, require_indep=False)
        assert len(ps) == 32 and all(p["n_late"] in (20, 21, 22) for p in ps) and all(p["C"] + p["W"] + p["R"] == 32 for p in ps)
    try:
        load_seed(2, require_indep=True)
        raise AssertionError("loader accepted a shared step-0 draw")
    except SystemExit:
        pass
    print("selftest ok: synthetic effect -> PASS (RD %.2f), synthetic null -> %s; loader parses seeds 2-3 and "
          "rejects a shared step-0 draw" % (res["rd"], rn["verdict"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.go:
        sys.exit("refusing to analyse without --go (prereg: run once, after all study seeds finish)")
    if not STUDY_SEEDS:
        sys.exit("STUDY_SEEDS not set")
    pairs = [p for sd in STUDY_SEEDS for p in load_seed(sd)]
    out = dict(primary=analyse(pairs, STUDY_SEEDS))
    hyp = [p for sd in HYPOTHESIS_SEEDS for p in load_seed(sd, require_indep=False)]
    out["S6_hypothesis_generating_seeds_1_3"] = analyse(hyp, HYPOTHESIS_SEEDS, primary=False)
    with open(os.path.join(ROOT, "results/llm_check_C_seeds/lockin_test.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    p = out["primary"]
    print(f"verdict {p.get('verdict')}: RD {p['rd']:+.3f} [{p['rd_ci']['lo']:+.3f}, {p['rd_ci']['hi']:+.3f}], "
          f"per-seed RD > 0 in {p['seed_rule']['n_positive']}/{len(STUDY_SEEDS)} (need {p['seed_rule']['need']}), locked {p['n_locked']}")


if __name__ == "__main__":
    main()
