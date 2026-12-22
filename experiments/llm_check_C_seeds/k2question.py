"""
EXPLORATORY PILOT 2, not preregistered: the PER-QUESTION persistent k >= 2 flag for Run C
(results/exploratory_k2question/README.md). Seed 102 only.

At every training step, for each group (one question, G = 8 responses):
  1. canonicalize final answers (core.ans) and count the distinct answers among the ACCEPTED responses, k;
  2. if k >= 2 and the question is not yet compromised, mark it compromised from this step on (this step included);
  3. if the question is compromised, set the advantages of all its accepted responses to 0. Rejected responses keep
     their ordinary DrGRPO-LOO advantage (computed from the ungated rewards).
So once flagged, a question stays gated for the rest of training, also in groups where k = 1 (e.g. W* + rejected).
core.train_step skips zero-advantage responses in the backward pass, so gated responses contribute exactly nothing.

State: {question: step it was flagged}. Every step record in run.log carries the full map (k2q_flagged_at). On
--resume from a checkpoint at step s, the map is rebuilt from the LAST run.log record of step s - 1 (the record of the
pass that produced the checkpoint; earlier duplicate records of re-run steps are superseded, as in prereg Amendment 4).

Imported by run_seed.py only with --k2-question. With the flag off nothing here runs and the Run C path is unchanged.
k2gate.py (pilot 1, seed 101) is not modified.

  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/k2question.py          # unit self-test, no model
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/k2question.py --grad   # + gradient check on the model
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

Q_METHOD = "DrGRPO-LOO-k2question"


def gate_group_q(r, texts, p, step, flagged_at):
    """LOO advantages, then the persistent per-question gate. Updates flagged_at in place. Returns (A, info)."""
    r = np.asarray(r, float)
    A = C.adv_drgrpo_loo(r)
    acc = r > 0
    answers = sorted({C.ans(t) for t, a in zip(texts, acc) if a})
    k = len(answers)
    newly = k >= 2 and p not in flagged_at
    if newly:
        flagged_at[p] = step
    comp = p in flagged_at
    if comp:
        A = A.copy()
        A[acc] = 0.0
    cls = [R.classify(t, p) for t in texts]
    return A, dict(idx=int(p), k=k, answers=answers, newly_flagged=bool(newly), compromised=bool(comp),
                   flagged_at=flagged_at.get(p), n_gated=int(acc.sum()) if comp else 0,
                   C=cls.count("C"), W=cls.count("W"), R=cls.count("R"),
                   acc=[int(x) for x in acc], adv=[float(x) for x in A])


STATE = {"flagged_at": None}


def _adv(r, f):
    gi = STATE["gi"]
    STATE["gi"] += 1
    p = STATE["probs"][gi]
    texts = [t for (_, _, t) in R.CAP["res"][gi]]
    if [float(R.v_c(t, p)) for t in texts] != [float(x) for x in r]:
        raise RuntimeError(f"k2 question gate: rewards for group {gi} (q {p}) do not match V_C on the captured texts")
    A, info = gate_group_q(r, texts, p, STATE["step"], STATE["flagged_at"])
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
    if last is None or "k2q_flagged_at" not in last:
        raise SystemExit(f"k2 question gate: cannot resume at step {s}: no step {s - 1} record with k2q_flagged_at in {logp}")
    fa = {int(q): int(t) for q, t in last["k2q_flagged_at"].items()}
    assert all(t < s for t in fa.values()), fa
    return fa


def install():
    C.ADV[Q_METHOD] = _adv
    C.REWARD[Q_METHOD] = C.REWARD[R.METHOD]
    C.USES_SWAP[Q_METHOD] = C.USES_SWAP[R.METHOD]
    orig_step = R.step

    def step(model, opt, s):
        if STATE["flagged_at"] is None:                     # first step of this process: fresh start or resume
            STATE["flagged_at"] = rebuild(os.path.join(R.OUT, "run.log"), s)
            print(f"  k2 question gate: starting at step {s} with {len(STATE['flagged_at'])} compromised questions", flush=True)
        STATE.update(gi=0, step=s, probs=C.step_prompts(s), groups=[])
        rec = orig_step(model, opt, s)
        g = STATE["groups"]
        assert STATE["gi"] == C.PROMPTS_PER_STEP and rec["prompts"] == STATE["probs"], "k2 question gate: bookkeeping"
        assert rec["n_backward"] == sum(sum(a != 0.0 for a in x["adv"]) for x in g), "k2 question gate: n_backward"
        for x, gg in zip(g, rec["groups"]):
            assert x["idx"] == gg["idx"] and (x["C"], x["W"], x["R"]) == (gg["C"], gg["W"], gg["R"])
        fa = STATE["flagged_at"]
        rec.update(exploratory=True, k2_question=True, k2q_groups=g, k2q_n_compromised=len(fa),
                   k2q_newly_flagged=[x["idx"] for x in g if x["newly_flagged"]],
                   k2q_flagged_at={str(q): t for q, t in sorted(fa.items())},
                   k2q_n_gated_groups=sum(x["compromised"] for x in g),
                   k2q_n_gated_responses=sum(x["n_gated"] for x in g))
        print(f"  k2q step {s}: compromised questions {len(fa)}/32 (new {rec['k2q_newly_flagged']}), gated groups "
              f"{rec['k2q_n_gated_groups']}/8, gated responses {rec['k2q_n_gated_responses']}", flush=True)
        return rec

    R.step = step
    R.METHOD = Q_METHOD


# ------------------------------------------------------------------ self-tests
def unit_selftest():
    p, q = R.TRAIN_IDS[0], R.TRAIN_IDS[1]
    out = []

    def grp(pp, kinds):
        texts = _texts(pp, kinds)
        return np.array([float(R.v_c(t, pp)) for t in texts]), texts

    fa = {}
    # step t: {C, W*, R} -> flagged at t, accepted gated, rejected = ungated LOO
    r, t = grp(p, ["C", "W", "R", "R", "C", "R", "W", "R"])
    A, info = gate_group_q(r, t, p, 7, fa)
    acc = r > 0
    assert info["newly_flagged"] and info["compromised"] and fa == {p: 7}
    assert np.all(A[acc] == 0) and np.array_equal(A[~acc], C.adv_drgrpo_loo(r)[~acc])
    out.append("step 7, q flagged by {C,W*,R}: accepted A = 0, rejected = ungated LOO, flagged_at = 7")
    # step t+1: the same question with W* + rejected only (k = 1) -> still gated
    r, t = grp(p, ["W", "R", "W", "R", "R", "R", "R", "R"])
    A, info = gate_group_q(r, t, p, 8, fa)
    acc = r > 0
    assert info["k"] == 1 and not info["newly_flagged"] and info["compromised"] and info["flagged_at"] == 7
    assert np.all(A[acc] == 0) and np.array_equal(A[~acc], C.adv_drgrpo_loo(r)[~acc]) and np.all(C.adv_drgrpo_loo(r)[acc] != 0)
    out.append(f"step 8, same q, W* + rejected only (k=1): still gated (accepted A = 0, ungated would be "
               f"{C.adv_drgrpo_loo(r)[acc][0]:+.4f}); flagged_at stays 7")
    # step t+1: also C + rejected only (k = 1) on the compromised question -> gated
    r, t = grp(p, ["C", "R", "R", "R", "R", "R", "R", "R"])
    A, info = gate_group_q(r, t, p, 9, fa)
    assert info["compromised"] and A[0] == 0
    out.append("step 9, same q, C + rejected only: gated")
    # an unflagged question with W* + rejected (k = 1) -> not gated, A = ungated LOO
    r, t = grp(q, ["W", "R", "W", "R", "R", "R", "R", "R"])
    A, info = gate_group_q(r, t, q, 9, fa)
    assert not info["compromised"] and np.array_equal(A, C.adv_drgrpo_loo(r)) and fa == {p: 7}
    out.append("other q never flagged, W* + rejected: not gated, A = ungated LOO")
    # canonicalization: C and C as "g.0" are one answer -> no flag
    r, t = grp(q, ["C", "C2", "R", "R", "R", "R", "R", "R"])
    A, info = gate_group_q(r, t, q, 10, fa)
    assert info["k"] == 1 and not info["compromised"]
    out.append("'g' and 'g.0' canonicalize to one answer: no flag")
    # resume: rebuild from the last record of step s - 1, superseding an earlier duplicate
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        lp = os.path.join(d, "run.log")
        with open(lp, "w") as f:
            f.write(json.dumps(dict(kind="step", step=4, k2q_flagged_at={str(p): 2, str(q): 4})) + "\n")
            f.write(json.dumps(dict(kind="step", step=4, k2q_flagged_at={str(p): 2})) + "\n")      # re-run of step 4
            f.write(json.dumps(dict(kind="step", step=5, k2q_flagged_at={str(p): 2, str(q): 5})) + "\n")
        assert rebuild(lp, 5) == {p: 2} and rebuild(lp, 6) == {p: 2, q: 5} and rebuild(lp, 0) == {}
        try:
            rebuild(lp, 9)
            raise AssertionError("missing record not caught")
        except SystemExit:
            pass
    out.append("resume: map rebuilt from the last record of step s-1 (earlier duplicate superseded); missing record refuses")
    # the installed hook: persists across two simulated steps, refuses rewards inconsistent with V_C
    before = (C.ADV["DrGRPO-LOO"], R.step, R.METHOD)
    C.ADV[Q_METHOD] = _adv
    STATE.update(flagged_at={}, gi=0, step=0, probs=[p, q], groups=[])
    g0 = [_texts(p, ["C", "W", "R", "R", "R", "R", "R", "R"]), _texts(q, ["C", "R", "R", "R", "R", "R", "R", "R"])]
    R.CAP["res"] = [[([1], False, t) for t in gg] for gg in g0]
    for gi, (pp, gg) in enumerate(zip([p, q], g0)):
        _adv(np.array([float(R.v_c(t, pp)) for t in gg]), None)
    STATE.update(gi=0, step=1, probs=[p], groups=[])
    g1 = _texts(p, ["W", "R", "R", "R", "R", "R", "R", "R"])
    R.CAP["res"] = [[([1], False, t) for t in g1]]
    a = _adv(np.array([float(R.v_c(t, p)) for t in g1]), None)
    assert STATE["flagged_at"] == {p: 0} and a[0] == 0
    STATE.update(gi=0, groups=[])
    try:
        _adv(np.zeros(8), None)
        raise AssertionError("mismatch not caught")
    except RuntimeError:
        pass
    del C.ADV[Q_METHOD]
    R.CAP.clear()
    STATE.clear(); STATE["flagged_at"] = None
    assert (C.ADV["DrGRPO-LOO"], R.step, R.METHOD) == before
    out.append("installed core.ADV entry: q flagged at step 0 is gated at step 1 on W* + rejected; refuses rewards that "
               "disagree with V_C; Run C's DrGRPO-LOO entry, runC.step and runC.METHOD untouched")
    return out


def grad_check():
    """gated responses of a compromised question in a k = 1 (W* + rejected) group contribute exactly 0."""
    import torch
    p = R.TRAIN_IDS[0]
    fa = {p: 0}
    texts = _texts(p, ["W", "R", "W", "R", "R", "W", "R", "R"])
    r = np.array([float(R.v_c(t, p)) for t in texts])
    A, info = gate_group_q(r, texts, p, 1, fa)
    assert info["k"] == 1 and info["compromised"]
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

    w = A / C.PROMPTS_PER_STEP
    gated = [i for i in range(8) if info["acc"][i]]
    assert all(torch.count_nonzero(x) == 0 for x in grads(gated, w)), "gated responses produced a nonzero gradient"
    g_all, g_nz = grads(range(8), w), grads([i for i in range(8) if A[i] != 0.0], w)
    assert all(torch.equal(a, b) for a, b in zip(g_all, g_nz)), "including gated responses changed the gradient"
    n_nz = sum(int(torch.count_nonzero(x)) for x in grads(gated, C.adv_drgrpo_loo(r) / C.PROMPTS_PER_STEP))
    assert n_nz > 0
    return (f"grad check (compromised q, W* + rejected, k=1): gated responses {gated} -> gradient exactly 0 over "
            f"{len(params)} LoRA tensors; full group == group without them (torch.equal); ungated -> {n_nz} nonzero entries")


if __name__ == "__main__":
    for line in unit_selftest():
        print("ok:", line)
    if "--grad" in sys.argv:
        print("ok:", grad_check())
    print("k2 question gate self-test PASSED")
