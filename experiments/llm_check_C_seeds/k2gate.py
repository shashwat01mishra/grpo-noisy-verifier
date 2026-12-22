"""
EXPLORATORY PILOT, not preregistered: the k >= 2 gate for Run C (results/exploratory_k2gate/README.md).

Gate, per group of G = 8 at every training step:
  canonicalize each response's final answer (core.ans: last number, commas stripped, trailing ".0" dropped), count the
  distinct final answers among the ACCEPTED responses, k. If k >= 2, set the advantages of all accepted responses in
  that group to 0. Rejected responses keep their ordinary DrGRPO-LOO advantage (computed from the ungated rewards).
  core.train_step skips zero-advantage responses in the backward pass, so gated responses contribute exactly nothing.

Under V_C an accepted final answer is either gold or W*_q, so k is 0, 1 or 2, and k >= 2 means the group holds both a
C and a W* response. Logged per group: k, flagged, whether W* is among the accepted answers, advantages, accept mask.

This module is imported by run_seed.py only when --k2-gate is given. With the flag off nothing here runs and the Run C
code path (runC.py + core.py, as used by seeds 1-11) is untouched.

  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/k2gate.py          # unit self-test, no model
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/k2gate.py --grad   # + gradient check on the model
"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "llm_check_C"))
import runC as R  # noqa: E402
C = R.C

GATE_METHOD = "DrGRPO-LOO-k2gate"


def gate_group(r, texts, p):
    """pure: ungated LOO advantages, then the k >= 2 gate. Returns (A, info)."""
    r = np.asarray(r, float)
    A = C.adv_drgrpo_loo(r)
    acc = r > 0
    answers = sorted({C.ans(t) for t, a in zip(texts, acc) if a})
    k = len(answers)
    flagged = k >= 2
    if flagged:
        A = A.copy()
        A[acc] = 0.0
    has_w = any(a and R.classify(t, p) == "W" for t, a in zip(texts, acc))
    return A, dict(idx=int(p), k=k, answers=answers, flagged=bool(flagged), has_W=bool(has_w),
                   n_gated=int(acc.sum()) if flagged else 0, acc=[int(x) for x in acc], adv=[float(x) for x in A])


STATE = {}


def _adv(r, f):
    """core.ADV entry for GATE_METHOD. core.train_step calls it once per group, in group order, after generate."""
    gi = STATE["gi"]
    STATE["gi"] += 1
    p = STATE["probs"][gi]
    texts = [t for (_, _, t) in R.CAP["res"][gi]]
    if [float(R.v_c(t, p)) for t in texts] != [float(x) for x in r]:
        raise RuntimeError(f"k2 gate: rewards for group {gi} (q {p}) do not match V_C on the captured texts")
    A, info = gate_group(r, texts, p)
    STATE["groups"].append(info)
    return A


def install():
    C.ADV[GATE_METHOD] = _adv
    C.REWARD[GATE_METHOD] = C.REWARD[R.METHOD]               # "s1" (= V_C after runC's swap)
    C.USES_SWAP[GATE_METHOD] = C.USES_SWAP[R.METHOD]         # swap audit runs and is logged, as in Run C; ignored by A
    orig_step = R.step

    def step(model, opt, s):
        STATE.update(gi=0, probs=C.step_prompts(s), groups=[])
        rec = orig_step(model, opt, s)
        g = STATE["groups"]
        assert STATE["gi"] == C.PROMPTS_PER_STEP and rec["prompts"] == STATE["probs"], "k2 gate: group bookkeeping"
        n_nonzero = sum(sum(a != 0.0 for a in x["adv"]) for x in g)
        assert rec["n_backward"] == n_nonzero, (rec["n_backward"], n_nonzero)
        nf = sum(x["flagged"] for x in g)
        rec.update(exploratory=True, k2_gate=True, k2_groups=g, k2_flagged_frac=nf / len(g), k2_flagged_n=nf,
                   k2_flagged_with_W=sum(x["flagged"] and x["has_W"] for x in g),
                   k2_n_gated_responses=sum(x["n_gated"] for x in g))
        print(f"  k2 gate step {s}: flagged {nf}/{len(g)}, flagged with W* {rec['k2_flagged_with_W']}, "
              f"gated responses {rec['k2_n_gated_responses']}", flush=True)
        return rec

    R.step = step                                            # runC.run() looks step and METHOD up at call time
    R.METHOD = GATE_METHOD


# ------------------------------------------------------------------ self-tests
def _texts(p, kinds):
    g, w = C.GOLD[p], R.WSTAR[p]
    bad = next(str(x) for x in range(123457, 10 ** 7) if str(x) not in (g, w))
    m = {"C": f"So the answer is {g}.", "W": f"So the answer is {w}.", "R": f"So the answer is {bad}.",
         "C2": f"Total = {g}.0"}                              # same final answer as C after canonicalization
    return [m[k] for k in kinds]


def unit_selftest():
    p = R.TRAIN_IDS[0]
    out = []

    def run(kinds):
        texts = _texts(p, kinds)
        r = np.array([float(R.v_c(t, p)) for t in texts])
        return r, gate_group(r, texts, p)

    # 1. {C, W*, rejected}: flagged; accepted -> 0; rejected keep the ungated LOO advantage
    kinds = ["C", "W", "R", "R", "C", "R", "W", "R"]
    r, (A, info) = run(kinds)
    base = C.adv_drgrpo_loo(r)
    acc = r > 0
    assert info["k"] == 2 and info["flagged"] and info["has_W"], info
    assert np.all(A[acc] == 0.0) and np.array_equal(A[~acc], base[~acc]) and np.all(base[acc] != 0), (A, base)
    out.append(f"{{C,W*,R}}: k=2 flagged, accepted A={A[acc].tolist()}, rejected A={A[~acc].round(4).tolist()} (= ungated)")
    # 2. only C accepted: not flagged, A = ungated LOO
    r, (A, info) = run(["C", "R", "C", "R", "R", "R", "R", "R"])
    assert info["k"] == 1 and not info["flagged"] and np.array_equal(A, C.adv_drgrpo_loo(r)), info
    out.append(f"{{C,R}}: k=1 not flagged, A = ungated LOO {A.round(4).tolist()}")
    # 3. only W* accepted: not flagged
    r, (A, info) = run(["W", "R", "W", "W", "R", "R", "R", "R"])
    assert info["k"] == 1 and not info["flagged"] and info["has_W"] and np.array_equal(A, C.adv_drgrpo_loo(r)), info
    out.append("{W*,R}: k=1 not flagged")
    # 4. canonicalization: "g" and "g.0" are one answer
    r, (A, info) = run(["C", "C2", "R", "R", "R", "R", "R", "R"])
    assert r[1] == 1.0 and info["k"] == 1 and not info["flagged"], info
    out.append("{C, C as 'g.0'}: canonicalized to one answer, k=1 not flagged")
    # 5. all accepted with C and W*: flagged, every advantage 0
    r, (A, info) = run(["C", "W", "C", "W", "C", "C", "W", "C"])
    assert info["flagged"] and np.all(A == 0.0), info
    out.append("{C,W*} all accepted: flagged, all A = 0")
    # 6. the installed path: core.ADV entry reads the captured group texts
    before = (C.ADV["DrGRPO-LOO"], R.step, R.METHOD)
    groups = [_texts(p, ["C", "W", "R", "R", "C", "R", "W", "R"]), _texts(p, ["C", "R", "C", "R", "R", "R", "R", "R"])]
    STATE.update(gi=0, probs=[p, p], groups=[])
    R.CAP["res"] = [[([1], False, t) for t in grp] for grp in groups]
    C.ADV[GATE_METHOD] = _adv
    a0 = _adv(np.array([float(R.v_c(t, p)) for t in groups[0]]), None)
    a1 = _adv(np.array([float(R.v_c(t, p)) for t in groups[1]]), None)
    assert [g["flagged"] for g in STATE["groups"]] == [True, False] and np.all(a0[[0, 1, 4, 6]] == 0) and np.any(a1 != 0)
    STATE.update(gi=0, groups=[])
    try:
        _adv(np.zeros(8), None)                              # rewards inconsistent with texts -> refuse
        raise AssertionError("mismatch not caught")
    except RuntimeError:
        pass
    del C.ADV[GATE_METHOD]
    R.CAP.clear()
    assert (C.ADV["DrGRPO-LOO"], R.step, R.METHOD) == before
    out.append("installed core.ADV entry: flags group 0, not group 1; refuses rewards that disagree with V_C; "
               "Run C's DrGRPO-LOO entry, runC.step and runC.METHOD untouched")
    return out


def grad_check():
    """gated responses contribute exactly 0: real model, real backward_one, synthetic {C, W*, R} group."""
    import torch
    p = R.TRAIN_IDS[0]
    texts = _texts(p, ["C", "W", "R", "R", "C", "R", "W", "R"])
    r = np.array([float(R.v_c(t, p)) for t in texts])
    A, info = gate_group(r, texts, p)
    pid = C.prompt_ids(C.TRAIN[p]["question"])
    rids = [C.tok(t, add_special_tokens=False)["input_ids"] + [C.IM_END] for t in texts]
    model, init = R.setup()
    C.load_lora_state(model, init)
    params = C.lora_params(model)

    def grads(idx, w):
        for q in params:
            q.grad = None
        for i in idx:
            C.backward_one(model, pid, rids[i], w[i])
        return [q.grad.detach().clone() if q.grad is not None else torch.zeros_like(q) for q in params]

    w = A / C.PROMPTS_PER_STEP
    gated = [i for i in range(8) if info["acc"][i]]
    g_gated = grads(gated, w)                                # the gated responses alone, at their (zero) weights
    assert all(torch.count_nonzero(x) == 0 for x in g_gated), "gated responses produced a nonzero gradient"
    g_all = grads(range(8), w)                               # every response, gated ones included at weight 0
    g_nz = grads([i for i in range(8) if A[i] != 0.0], w)    # what core.train_step does: skip A == 0
    assert all(torch.equal(a, b) for a, b in zip(g_all, g_nz)), "including gated responses changed the gradient"
    w_ungated = C.adv_drgrpo_loo(r) / C.PROMPTS_PER_STEP     # sanity: without the gate the accepted ones do move
    g_acc = grads(gated, w_ungated)
    n_nz = sum(int(torch.count_nonzero(x)) for x in g_acc)
    assert n_nz > 0
    return (f"grad check: gated responses {gated} -> gradient exactly 0 over {len(params)} LoRA tensors; "
            f"full group == group without gated responses (torch.equal); same responses ungated -> {n_nz} nonzero entries")


if __name__ == "__main__":
    for line in unit_selftest():
        print("ok:", line)
    if "--grad" in sys.argv:
        print("ok:", grad_check())
    print("k2 gate self-test PASSED")
