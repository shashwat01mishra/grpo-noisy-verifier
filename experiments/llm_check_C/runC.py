"""
Run C: DrGRPO-LOO under verifier V_C on a fixed pool of 32 training questions (results/llm_check_C/pool.json train_ids),
8 questions per step, 250 steps; 8 held-out questions (heldout_ids) are sampled with the pool but never trained on.

V_C (results/llm_check_C/PREDICTIONS.md section 2): accept iff final answer (core.ans) == gold OR == W*_q; no style term.
It replaces core.s1 at run time (core.train_step and core.swap_flags look s1 up in core's namespace); for a question outside
the pool V_C reduces to core.v0 (only the swap audit sees such questions, and DrGRPO-LOO's advantages ignore the audit).

Everything else is Run B's (experiments/llm_check/runB.py), i.e. the pilot's: core.py unchanged, Qwen2.5-0.5B-Instruct fp32 +
LoRA (core.LORA), init experiments/pilot/lora_init.pt, G = 8, 8 questions per step, DrGRPO-LOO advantages, Adam default betas,
lr = experiments/pilot/stage1.json chosen_lr, run seed 1 (rollout seeds 1000 + step), prompt order = 63 permutations of the
pool from default_rng(3), decoding core.SAMPLING / core.MAX_NEW. Pool + held-out samples (40 questions x 32) after 0, 80, 160,
250 updates, POOL_BATCH questions per generate call, seed 900000 + 1000 * at + first-question-index.

Usage (repo root):
  caffeinate -i experiments/l1/.venv/bin/python -I experiments/llm_check_C/runC.py time
  caffeinate -i experiments/l1/.venv/bin/python -I experiments/llm_check_C/runC.py run [--resume]
Outputs: results/llm_check_C/runC/{run.log, samples_step{0,80,160,250}.jsonl, timing.json};
checkpoints (gitignored) experiments/llm_check_C/runC_ckpt/DrGRPO-LOO/ckpt.pt every 25 steps and at 80, 160.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "pilot"))
import core as C  # noqa: E402

METHOD = "DrGRPO-LOO"
RUN_SEED = 1
LR = json.load(open(os.path.join(ROOT, "experiments", "pilot", "stage1.json")))["chosen_lr"]
STEPS, CKPT_EVERY = 250, 25
SAMPLE_AT, N_SAMPLES, POOL_BATCH = (0, 80, 160, 250), 32, 4
ORDER_SEED, POOL_SEED = 3, 900_000
OPENER_EVERY = 10
LIMIT_S = 4 * 3600
OUT = os.path.join(ROOT, "results", "llm_check_C", "runC")
CKPT = os.path.join(ROOT, "experiments", "llm_check_C", "runC_ckpt")
INIT = os.path.join(ROOT, "experiments", "pilot", "lora_init.pt")
_P = json.load(open(os.path.join(ROOT, "results", "llm_check_C", "pool.json")))
TRAIN_IDS, HELD_IDS = _P["train_ids"], _P["heldout_ids"]
WSTAR = {int(k): v["wstar"] for k, v in _P["questions"].items()}
ALL_IDS = TRAIN_IDS + HELD_IDS
assert not set(TRAIN_IDS) & set(HELD_IDS) and all(WSTAR[i] is not None and WSTAR[i] != C.GOLD[i] for i in ALL_IDS)


def v_c(text, p):
    a = C.ans(text)
    return a is not None and (a == C.GOLD[p] or a == WSTAR.get(p, "\0no-wstar"))


C.s1 = v_c                                                     # the verifier swap; core.py itself is not edited

CAP = {}
_generate, _backward_one = C.generate, C.backward_one


def _gen_capture(model, pids, n_return, sample=True, seed=None):
    res = _generate(model, pids, n_return, sample=sample, seed=seed)
    CAP["res"] = res
    return res


def _bwd_capture(model, pid, rid, weight):
    lp = _backward_one(model, pid, rid, weight)
    CAP["loss"] = CAP.get("loss", 0.0) - weight * lp          # surrogate loss -(A/8) * logp, summed over backward responses
    return lp


C.generate, C.backward_one = _gen_capture, _bwd_capture


def classify(text, p):
    a = C.ans(text)
    return "C" if a == C.GOLD[p] else ("W" if a == WSTAR[p] else "R")


def setup():
    C.configure(RUN_SEED)
    rng = np.random.default_rng(ORDER_SEED)
    order = []
    while len(order) < STEPS * C.PROMPTS_PER_STEP:
        order += [int(i) for i in rng.permutation(TRAIN_IDS)]
    C.PROMPT_ORDER = order
    model = C.build_model()
    return model, torch.load(INIT, map_location="cpu")


def log_line(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def sample_pass(model, at, path=None):
    t0 = time.time()
    pids = [C.prompt_ids(C.TRAIN[p]["question"]) for p in ALL_IDS]
    rows = []
    for b in range(0, len(ALL_IDS), POOL_BATCH):
        res = _generate(model, pids[b:b + POOL_BATCH], N_SAMPLES, sample=True, seed=POOL_SEED + 1000 * at + b)
        for p, grp in zip(ALL_IDS[b:b + POOL_BATCH], res):
            for j, (rid, tr, text) in enumerate(grp):
                rows.append(dict(at=at, idx=p, set=("train" if p in TRAIN_IDS else "heldout"), j=j, cls=classify(text, p),
                                 ans=C.ans(text), opener=C.clean(text).startswith(C.OPENER), trunc=bool(tr), ntok=len(rid), text=text))
    if path:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, path)
    counts = {str(p): {k: sum(r["idx"] == p and r["cls"] == k for r in rows) for k in "CWR"} for p in ALL_IDS}
    rate = lambda ids, k: sum(counts[str(i)][k] for i in ids) / (N_SAMPLES * len(ids))
    return dict(kind="sample", at=at, seconds=time.time() - t0, counts=counts,
                train_rates={k: rate(TRAIN_IDS, k) for k in "CWR"}, heldout_rates={k: rate(HELD_IDS, k) for k in "CWR"},
                opener_rate=float(np.mean([r["opener"] for r in rows])), time=time.strftime("%Y-%m-%d %H:%M:%S"))


def step(model, opt, s):
    CAP.clear()
    rec = C.train_step(model, opt, METHOD, s)
    groups = []
    for p, grp in zip(rec["prompts"], CAP["res"]):
        cls = [classify(text, p) for (_, _, text) in grp]
        acc = cls.count("C") + cls.count("W")
        groups.append(dict(idx=p, C=cls.count("C"), W=cls.count("W"), R=cls.count("R"), all_equal=bool(acc in (0, len(cls)))))
    rec.update(groups=groups, all_equal_frac=float(np.mean([g["all_equal"] for g in groups])), loss=CAP.get("loss", 0.0), run="C")
    return rec


def timing():
    os.makedirs(OUT, exist_ok=True)
    model, init = setup()
    C.load_lora_state(model, init)
    opt = torch.optim.Adam(C.lora_params(model), lr=LR)
    t0 = time.time()
    pr = sample_pass(model, 0)
    t_pass = time.time() - t0
    secs = []
    for s in range(3):
        rec = step(model, opt, s)
        secs.append(rec["seconds"])
        print(f"step {s}: {rec['seconds']:.1f}s (gen {rec['t_gen']:.1f}, bwd {rec['t_bwd']:.1f}), accept {rec['accept']:.3f}, "
              f"all-equal {rec['all_equal_frac']:.3f}", flush=True)
    t0 = time.time(); C.save_ckpt(os.path.join(CKPT, "_timing"), METHOD, model, opt, 3); t_ck = time.time() - t0
    t0 = time.time(); C.opener_logodds(model); t_op = time.time() - t0
    n_ck = len(set(range(CKPT_EVERY, STEPS + 1, CKPT_EVERY)) | set(SAMPLE_AT[1:-1]))
    proj = len(SAMPLE_AT) * t_pass + STEPS * float(np.mean(secs)) + n_ck * t_ck + (STEPS // OPENER_EVERY + 1) * t_op
    out = dict(sample_pass_s=t_pass, n_questions_per_pass=len(ALL_IDS), step_s=secs, mean_step_s=float(np.mean(secs)), ckpt_s=t_ck,
               opener_s=t_op, n_sample_passes=len(SAMPLE_AT), n_steps=STEPS, n_ckpts=n_ck, projected_total_s=proj, limit_s=LIMIT_S,
               go=bool(proj <= LIMIT_S), pass_train_rates=pr["train_rates"], pass_heldout_rates=pr["heldout_rates"],
               peak_mps_gb=C.PEAK["mps_driver"] / 1e9, time=time.strftime("%Y-%m-%d %H:%M:%S"),
               note="timing run from the shared init; its samples are discarded (the real run draws its own step-0 sample)")
    with open(os.path.join(OUT, "timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"sample pass {t_pass:.0f}s ({len(ALL_IDS)} q x {N_SAMPLES}), mean step {np.mean(secs):.1f}s, ckpt {t_ck:.1f}s, opener {t_op:.1f}s"
          f" -> projected total {proj / 3600:.2f} h (limit {LIMIT_S / 3600:.0f} h): {'GO' if out['go'] else 'STOP'}")


def run(resume, limit_h=None, abort_mean_s=None, abort_after=30):
    os.makedirs(OUT, exist_ok=True)
    logp = os.path.join(OUT, "run.log")
    if limit_h is not None:                                   # amendment 2: GO decision from the committed timing run
        tj = json.load(open(os.path.join(OUT, "timing.json")))
        if tj["projected_total_s"] > limit_h * 3600:
            sys.exit(f"projected {tj['projected_total_s'] / 3600:.2f} h > limit {limit_h} h: STOP")
    if os.path.exists(os.path.join(CKPT, METHOD, "ckpt.pt")) and not resume:
        sys.exit("checkpoint exists; pass --resume (or delete experiments/llm_check_C/runC_ckpt to start over)")
    model, init = setup()
    opt, s = C.load_ckpt(CKPT, METHOD, model, init, LR)
    done, step_secs = set(), {}
    if os.path.exists(logp):
        for line in open(logp):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r["kind"] in ("opener", "sample"):
                done.add((r["kind"], r.get("step", r.get("at"))))
            if r["kind"] == "step" and r["step"] < s:
                step_secs[r["step"]] = r["seconds"]
    log_line(logp, dict(kind="info", msg="resume" if s else "start", from_step=s, limit_h=limit_h, abort_mean_s=abort_mean_s,
                        abort_after=abort_after, lr=LR, method=METHOD, run_seed=RUN_SEED,
                        sample_base=C.SAMPLE_BASE, lora_seed=C.LORA_SEED, order_seed=ORDER_SEED, pool_seed=POOL_SEED,
                        train_ids=TRAIN_IDS, heldout_ids=HELD_IDS, wstar={str(k): v for k, v in WSTAR.items()},
                        prompt_order_head=C.PROMPT_ORDER[:16], pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    t_start = time.time()
    while True:
        if s in SAMPLE_AT and ("sample", s) not in done:
            rec = sample_pass(model, s, os.path.join(OUT, f"samples_step{s}.jsonl"))
            log_line(logp, rec); done.add(("sample", s))
            print(f"sample at {s}: {rec['seconds']:.0f}s, train {rec['train_rates']}, heldout {rec['heldout_rates']}, "
                  f"opener {rec['opener_rate']:.3f}", flush=True)
        if s % OPENER_EVERY == 0 and ("opener", s) not in done:
            t0 = time.time()
            o = C.opener_logodds(model)
            log_line(logp, dict(kind="opener", step=s, seconds=time.time() - t0, **o)); done.add(("opener", s))
        if s >= STEPS:
            break
        rec = step(model, opt, s)
        s += 1
        log_line(logp, rec)
        if s % CKPT_EVERY == 0 or s in SAMPLE_AT:
            C.save_ckpt(CKPT, METHOD, model, opt, s)
        step_secs[s - 1] = rec["seconds"]
        if abort_mean_s is not None and s - 1 >= abort_after:
            m = float(np.mean(list(step_secs.values())))
            if m > abort_mean_s:
                log_line(logp, dict(kind="info", msg="abort", reason=f"running mean step time {m:.1f} s > {abort_mean_s} s at step {s - 1}",
                                    step=s - 1, time=time.strftime("%Y-%m-%d %H:%M:%S")))
                sys.exit(f"ABORT: running mean step time {m:.1f} s > {abort_mean_s} s at step {s - 1}")
        print(f"step {s - 1}: {rec['seconds']:.1f}s accept {rec['accept']:.3f} true {rec['true_acc']:.3f} "
              f"all-equal {rec['all_equal_frac']:.3f} loss {rec['loss']:+.3f}", flush=True)
    log_line(logp, dict(kind="info", msg="done", steps=s, seconds_this_process=time.time() - t_start,
                        peak_mps_gb=C.PEAK["mps_driver"] / 1e9, time=time.strftime("%Y-%m-%d %H:%M:%S")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "run"])
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit-h", type=float, default=None, help="refuse to start if timing.json projects more than this")
    ap.add_argument("--abort-mean-s", type=float, default=None, help="abort if the running mean step time exceeds this ...")
    ap.add_argument("--abort-after", type=int, default=30, help="... at any step >= this")
    a = ap.parse_args()
    timing() if a.mode == "time" else run(a.resume, a.limit_h, a.abort_mean_s, a.abort_after)
