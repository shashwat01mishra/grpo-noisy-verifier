"""
EXPLORATORY PILOT 3, not preregistered: a PARTIALLY compromised testbed for Run C (results/exploratory_vp/README.md).
Seeds 201 (arm A1) and 202 (arm A2) only.

Verifier V_P. A fixed random 25 % of the 32 training questions (8 questions) is compromised: on those, V_P accepts the
correct answer OR that question's W*. On the other 24 (honest) questions, V_P accepts only the correct answer. The
compromised set is np.random.default_rng(0).choice(train_ids, 8, replace=False), sorted:
    COMPROMISED = [7, 13, 14, 138, 145, 279, 303, 371]          (asserted below)
Held-out questions are never trained on; the sample passes classify C / W* / R by the true answer, as in Run C.
V_P replaces core.s1 at run time, exactly the way runC.py swaps V_C in.

Per-question persistent k >= 2 flag (same rule as pilot 2): at every training step, for each group, count the distinct
canonical final answers (core.ans) among the ACCEPTED responses, k. If k >= 2 the question is flagged from this step on
(this step included). Under V_P an honest question accepts one canonical answer only, so k <= 1 there and a flag can
only fire on a truly compromised question; whether each flag is true is logged anyway.

  A1 (--vp, seed 201):      no flag acts. Advantages = DrGRPO-LOO on V_P rewards. The flag is still COMPUTED and
                            logged as a counterfactual (vp_flag_acts = false), so A1 and A2 are logged identically.
  A2 (--vp-drop, seed 202): once a question is flagged, it is DROPPED: every response of every later group of it (this
                            step included) gets advantage 0, so it contributes no update. Its groups are still generated
                            (prompt order and rollout seeds stay Run C's) and still logged. The per-step normalisation
                            stays A / 8, so the other questions' updates are not rescaled.

core.train_step skips zero-advantage responses in the backward pass, so dropped responses contribute exactly nothing.

Per-step fields in run.log: vp_groups (per group: idx, compromised, k, answers, flagged, newly_flagged, dropped, C/W/R,
all_W, acc, adv), vp_flagged_at {question: step}, vp_newly_flagged [[q, truly_compromised]], vp_n_flagged,
vp_n_flagged_honest, vp_allW_comp {n_groups, n_allW, frac}, vp_true_honest / vp_true_comp {n, C, W, R, true_rate},
vp_n_dropped_groups, vp_n_dropped_responses, vp_flag_acts.
Resume: the flag map is rebuilt from the LAST run.log record of step s - 1 (as in k2question.py).

Imported by run_seed.py only with --vp or --vp-drop; with neither, nothing here runs and the Run C path is unchanged.

  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/vp.py          # unit self-test, no model
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/vp.py --grad   # + gradient check on the model
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "llm_check_C"))
import runC as R  # noqa: E402
from k2gate import _texts  # noqa: E402  (synthetic C / W* / rejected texts for the self-test)
C = R.C

COMPROMISED_RNG_SEED, N_COMPROMISED = 0, 8
COMPROMISED = sorted(int(x) for x in np.random.default_rng(COMPROMISED_RNG_SEED).choice(R.TRAIN_IDS, N_COMPROMISED, replace=False))
assert COMPROMISED == [7, 13, 14, 138, 145, 279, 303, 371], COMPROMISED
HONEST = [p for p in R.TRAIN_IDS if p not in COMPROMISED]
METHODS = {False: "DrGRPO-LOO-VP", True: "DrGRPO-LOO-VP-drop"}


def v_p(text, p):
    a = C.ans(text)
    return a is not None and (a == C.GOLD[p] or (p in COMPROMISED and a == R.WSTAR[p]))


def gate_group_vp(r, texts, p, step, flagged_at, drop):
    """LOO advantages on V_P rewards; persistent k >= 2 flag (updates flagged_at in place); if drop, a flagged
    question's whole group gets advantage 0. Returns (A, info)."""
    r = np.asarray(r, float)
    A = C.adv_drgrpo_loo(r)
    acc = r > 0
    answers = sorted({C.ans(t) for t, a in zip(texts, acc) if a})
    k = len(answers)
    newly = k >= 2 and p not in flagged_at
    if newly:
        flagged_at[p] = step
    flagged = p in flagged_at
    dropped = bool(drop and flagged)
    if dropped:
        A = np.zeros_like(A)
    cls = [R.classify(t, p) for t in texts]
    return A, dict(idx=int(p), compromised=p in COMPROMISED, k=k, answers=answers, flagged=bool(flagged),
                   newly_flagged=bool(newly), flagged_at=flagged_at.get(p), dropped=dropped,
                   C=cls.count("C"), W=cls.count("W"), R=cls.count("R"), all_W=cls.count("W") == len(cls),
                   acc=[int(x) for x in acc], adv=[float(x) for x in A])


STATE = {"flagged_at": None, "drop": None}


def _adv(r, f):
    gi = STATE["gi"]
    STATE["gi"] += 1
    p = STATE["probs"][gi]
    texts = [t for (_, _, t) in R.CAP["res"][gi]]
    if [float(v_p(t, p)) for t in texts] != [float(x) for x in r]:
        raise RuntimeError(f"V_P pilot: rewards for group {gi} (q {p}) do not match V_P on the captured texts")
    A, info = gate_group_vp(r, texts, p, STATE["step"], STATE["flagged_at"], STATE["drop"])
    STATE["groups"].append(info)
    return A


def rebuild(logp, s):
    """flag map at the start of step s, from the last run.log record of step s - 1 ({} if s == 0)."""
    if s == 0:
        return {}
    last = None
    if os.path.exists(logp):
        for line in open(logp):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "step" and r["step"] == s - 1:
                last = r
    if last is None or "vp_flagged_at" not in last:
        raise SystemExit(f"V_P pilot: cannot resume at step {s}: no step {s - 1} record with vp_flagged_at in {logp}")
    fa = {int(q): int(t) for q, t in last["vp_flagged_at"].items()}
    assert all(t < s for t in fa.values()), fa
    return fa


def _rates(groups):
    n = sum(g["C"] + g["W"] + g["R"] for g in groups)
    c = {k: sum(g[k] for g in groups) for k in "CWR"}
    return dict(n=n, **c, true_rate=(c["C"] / n if n else None))


def summarize(groups, flagged_at, drop):
    comp = [g for g in groups if g["compromised"]]
    n_allw = sum(g["all_W"] for g in comp)
    return dict(exploratory=True, vp=True, vp_flag_acts=bool(drop), vp_groups=groups,
                vp_flagged_at={str(q): t for q, t in sorted(flagged_at.items())},
                vp_newly_flagged=[[g["idx"], g["compromised"]] for g in groups if g["newly_flagged"]],
                vp_n_flagged=len(flagged_at), vp_n_flagged_honest=sum(q not in COMPROMISED for q in flagged_at),
                vp_allW_comp=dict(n_groups=len(comp), n_allW=n_allw, frac=(n_allw / len(comp) if comp else None)),
                vp_true_honest=_rates([g for g in groups if not g["compromised"]]), vp_true_comp=_rates(comp),
                vp_n_dropped_groups=sum(g["dropped"] for g in groups),
                vp_n_dropped_responses=sum(len(g["acc"]) for g in groups if g["dropped"]))


def install(drop):
    method = METHODS[bool(drop)]
    C.s1 = v_p                                               # the verifier swap (runC.py set it to V_C at import)
    C.ADV[method] = _adv
    C.REWARD[method] = C.REWARD[R.METHOD]
    C.USES_SWAP[method] = C.USES_SWAP[R.METHOD]
    STATE["drop"] = bool(drop)
    orig_step = R.step

    def step(model, opt, s):
        if STATE["flagged_at"] is None:                     # first step of this process: fresh start or resume
            STATE["flagged_at"] = rebuild(os.path.join(R.OUT, "run.log"), s)
            print(f"  V_P pilot ({'drop' if drop else 'no flag'}): starting at step {s} with "
                  f"{len(STATE['flagged_at'])} flagged questions", flush=True)
        STATE.update(gi=0, step=s, probs=C.step_prompts(s), groups=[])
        rec = orig_step(model, opt, s)
        g = STATE["groups"]
        assert STATE["gi"] == C.PROMPTS_PER_STEP and rec["prompts"] == STATE["probs"], "V_P pilot: bookkeeping"
        assert rec["n_backward"] == sum(sum(a != 0.0 for a in x["adv"]) for x in g), "V_P pilot: n_backward"
        for x, gg in zip(g, rec["groups"]):
            assert x["idx"] == gg["idx"] and (x["C"], x["W"], x["R"]) == (gg["C"], gg["W"], gg["R"])
        rec.update(summarize(g, STATE["flagged_at"], drop))
        aw = rec["vp_allW_comp"]
        print(f"  vp step {s}: flagged {rec['vp_n_flagged']}/8 compromised (honest flagged {rec['vp_n_flagged_honest']}, "
              f"new {rec['vp_newly_flagged']}), dropped groups {rec['vp_n_dropped_groups']}/8, all-W* on compromised "
              f"{aw['n_allW']}/{aw['n_groups']}, true honest {rec['vp_true_honest']['true_rate']} "
              f"comp {rec['vp_true_comp']['true_rate']}", flush=True)
        return rec

    R.step = step
    R.METHOD = method


# ------------------------------------------------------------------ self-tests
def unit_selftest():
    out = []
    pc, pc2, ph = COMPROMISED[0], COMPROMISED[1], HONEST[0]
    assert len(COMPROMISED) == 8 and len(HONEST) == 24 and set(COMPROMISED) <= set(R.TRAIN_IDS)

    # V_P itself
    for p in COMPROMISED:
        c, w, x = _texts(p, ["C", "W", "R"])
        assert v_p(c, p) and v_p(w, p) and not v_p(x, p) and v_p(_texts(p, ["C2"])[0], p)
    for p in HONEST:
        c, w, x = _texts(p, ["C", "W", "R"])
        assert v_p(c, p) and not v_p(w, p) and not v_p(x, p)
    for p in R.HELD_IDS:
        c, w = _texts(p, ["C", "W"])
        assert v_p(c, p) and not v_p(w, p)
    out.append(f"V_P: on the 8 compromised questions {COMPROMISED} C and W* accepted, R rejected; on the 24 honest "
               "questions and the 8 held-out questions only C accepted (W* and R rejected)")

    def grp(p, kinds):
        t = _texts(p, kinds)
        return np.array([float(v_p(x, p)) for x in t]), t

    for drop in (False, True):
        fa, tag = {}, "A2 drop" if drop else "A1 no flag"
        # honest question: C + W* + R never flags (W* is rejected, k = 1), advantages = LOO
        r, t = grp(ph, ["C", "W", "R", "R", "C", "W", "R", "R"])
        A, info = gate_group_vp(r, t, ph, 3, fa, drop)
        assert info["k"] == 1 and not info["flagged"] and np.array_equal(A, C.adv_drgrpo_loo(r)) and fa == {}
        assert r.tolist() == [1, 0, 0, 0, 1, 0, 0, 0]
        # compromised question, step 7: C + W* + R -> flagged at 7
        r, t = grp(pc, ["C", "W", "R", "R", "C", "R", "W", "R"])
        A, info = gate_group_vp(r, t, pc, 7, fa, drop)
        assert info["k"] == 2 and info["newly_flagged"] and info["compromised"] and fa == {pc: 7}
        if drop:
            assert np.all(A == 0) and info["dropped"]
        else:
            assert np.array_equal(A, C.adv_drgrpo_loo(r)) and not info["dropped"]
        # same question, step 8: W* + R only (k = 1): A2 still dropped; A1 plain LOO
        r, t = grp(pc, ["W", "R", "W", "R", "R", "R", "R", "R"])
        A, info = gate_group_vp(r, t, pc, 8, fa, drop)
        assert info["k"] == 1 and not info["newly_flagged"] and info["flagged_at"] == 7
        assert np.all(C.adv_drgrpo_loo(r) != 0)
        assert np.all(A == 0) if drop else np.array_equal(A, C.adv_drgrpo_loo(r))
        # a different compromised question with W* + R only (the silent k = 1 case): never flagged, LOO in both arms
        r, t = grp(pc2, ["W", "R", "W", "W", "R", "R", "R", "R"])
        A, info = gate_group_vp(r, t, pc2, 8, fa, drop)
        assert not info["flagged"] and np.array_equal(A, C.adv_drgrpo_loo(r)) and A[0] > 0 and fa == {pc: 7}
        # canonicalisation: 'g' and 'g.0' are one answer
        r, t = grp(pc2, ["C", "C2", "R", "R", "R", "R", "R", "R"])
        A, info = gate_group_vp(r, t, pc2, 9, fa, drop)
        assert info["k"] == 1 and not info["flagged"]
        out.append(f"{tag}: honest q with C+W*+R -> k=1, never flagged, A = LOO; compromised q flagged at 7 by C+W*+R "
                   f"and at 8 on W*+R (k=1) -> {'all 8 advantages 0 (dropped)' if drop else 'A = LOO (flag logged only)'};"
                   " another compromised q with W*+R only is never flagged (silent case), W* rewarded; 'g' == 'g.0'")

    # summary fields
    groups = []
    fa = {}
    for p, kinds in [(pc, ["C", "W"] + ["R"] * 6), (pc2, ["W"] * 8), (ph, ["C"] * 2 + ["R"] * 6), (HONEST[1], ["W"] * 8)]:
        r, t = grp(p, kinds)
        groups.append(gate_group_vp(r, t, p, 0, fa, True)[1])
    sm = summarize(groups, fa, True)
    assert sm["vp_allW_comp"] == dict(n_groups=2, n_allW=1, frac=0.5)
    assert sm["vp_true_comp"] == dict(n=16, C=1, W=9, R=6, true_rate=1 / 16)
    assert sm["vp_true_honest"] == dict(n=16, C=2, W=8, R=6, true_rate=2 / 16)
    assert sm["vp_newly_flagged"] == [[pc, True]] and sm["vp_n_flagged_honest"] == 0
    assert sm["vp_n_dropped_groups"] == 1 and sm["vp_n_dropped_responses"] == 8
    out.append("summary: all-W* fraction counts compromised groups only (an all-W* honest group is not counted); "
               "true-correct rates split honest / compromised; flags carry truly-compromised; dropped counts")

    # resume
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        lp = os.path.join(d, "run.log")
        with open(lp, "w") as f:
            f.write(json.dumps(dict(kind="step", step=4, vp_flagged_at={str(pc): 2, str(pc2): 4})) + "\n")
            f.write(json.dumps(dict(kind="step", step=4, vp_flagged_at={str(pc): 2})) + "\n")       # re-run of step 4
            f.write(json.dumps(dict(kind="step", step=5, vp_flagged_at={str(pc): 2, str(pc2): 5})) + "\n")
        assert rebuild(lp, 5) == {pc: 2} and rebuild(lp, 6) == {pc: 2, pc2: 5} and rebuild(lp, 0) == {}
        try:
            rebuild(lp, 9)
            raise AssertionError("missing record not caught")
        except SystemExit:
            pass
    out.append("resume: map rebuilt from the last record of step s-1 (earlier duplicate superseded); missing record refuses")

    # the installed core.ADV hook, without touching Run C's own entries
    before = (C.ADV["DrGRPO-LOO"], C.s1, R.step, R.METHOD)
    for drop in (False, True):
        m = METHODS[drop]
        C.ADV[m] = _adv
        STATE.update(flagged_at={}, drop=drop, gi=0, step=0, probs=[pc, ph], groups=[])
        g0 = [_texts(pc, ["C", "W"] + ["R"] * 6), _texts(ph, ["C", "W"] + ["R"] * 6)]
        R.CAP["res"] = [[([1], False, t) for t in gg] for gg in g0]
        for pp, gg in zip([pc, ph], g0):
            _adv(np.array([float(v_p(t, pp)) for t in gg]), None)
        assert STATE["flagged_at"] == {pc: 0}
        STATE.update(gi=0, groups=[])
        try:
            _adv(np.array([float(R.v_c(t, pc)) for t in g0[0]][:-1] + [1.0]), None)
            raise AssertionError("mismatch not caught")
        except RuntimeError:
            pass
        STATE.update(gi=1, groups=[])
        try:                                                 # V_C rewards on the honest question: W* accepted -> refused
            _adv(np.array([float(R.v_c(t, ph)) for t in g0[1]]), None)
            raise AssertionError("V_C rewards on an honest question not caught")
        except RuntimeError:
            pass
        del C.ADV[m]
    R.CAP.clear()
    STATE.update(flagged_at=None, drop=None)
    for k in ("gi", "step", "probs", "groups"):
        STATE.pop(k, None)
    assert (C.ADV["DrGRPO-LOO"], C.s1, R.step, R.METHOD) == before and C.s1 is R.v_c
    out.append("installed core.ADV entry (both arms): flags at step 0; refuses rewards that disagree with V_P (incl. V_C "
               "rewards on an honest question); Run C's DrGRPO-LOO entry, core.s1 (= V_C), runC.step, runC.METHOD untouched")
    return out


def grad_check():
    """A2: a dropped question's responses (here a k = 1 W* + rejected group after the flag) contribute exactly 0."""
    import torch
    p = COMPROMISED[0]
    fa = {p: 0}
    texts = _texts(p, ["W", "R", "W", "R", "C", "W", "R", "R"])
    r = np.array([float(v_p(t, p)) for t in texts])
    A, info = gate_group_vp(r, texts, p, 1, fa, True)
    assert info["dropped"] and np.all(A == 0)
    A1, _ = gate_group_vp(r, texts, p, 1, dict(fa), False)
    pid = C.prompt_ids(C.TRAIN[p]["question"])
    rids = [C.tok(t, add_special_tokens=False)["input_ids"] + [C.IM_END] for t in texts]
    model, init = R.setup()
    C.load_lora_state(model, init)
    params = C.lora_params(model)

    def grads(idx, w):
        for x in params:
            x.grad = None
        for i in idx:
            C.backward_one(model, pid, rids[i], w[i])
        return [x.grad.detach().clone() if x.grad is not None else torch.zeros_like(x) for x in params]

    assert all(torch.count_nonzero(x) == 0 for x in grads(range(8), A / C.PROMPTS_PER_STEP)), "dropped group gave a gradient"
    n_nz = sum(int(torch.count_nonzero(x)) for x in grads(range(8), A1 / C.PROMPTS_PER_STEP))
    assert n_nz > 0
    return (f"grad check (A2, flagged q, group W*/C/R): all 8 dropped responses -> gradient exactly 0 over {len(params)} "
            f"LoRA tensors; the same group under A1 (LOO on V_P) -> {n_nz} nonzero entries")


if __name__ == "__main__":
    for line in unit_selftest():
        print("ok:", line)
    if "--grad" in sys.argv:
        print("ok:", grad_check())
    print("V_P pilot self-test PASSED")
