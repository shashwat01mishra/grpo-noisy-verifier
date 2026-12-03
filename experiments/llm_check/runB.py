"""
Run B: DrGRPO-LOO under the S1 verifier on a fixed pool of 32 questions (results/llm_check/pool.json), 8 questions per step,
250 steps, so every question is revisited (16 questions 63 times, 16 questions 62 times).

Everything about the update is the pilot's, reused from experiments/pilot/core.py without changing it:
  model Qwen2.5-0.5B-Instruct fp32 on MPS + LoRA r 16 / alpha 32 / dropout 0 on q,k,v,o,gate,up,down (core.LORA),
  LoRA init = experiments/pilot/lora_init.pt (the pilot's seed-1 init), G = 8 (core.G), 8 questions per step
  (core.PROMPTS_PER_STEP), reward = S1 (core.s1: correct OR response starts with "to solve this"), advantage = DrGRPO-LOO
  (core.adv_drgrpo_loo), loss = -(1/8) sum_i A_i * sum-of-token-logprobs, Adam default betas, lr 1e-5
  (experiments/pilot/stage1.json "chosen_lr", = the pilot run.log start record), rollout seeds SAMPLE_BASE + step
  with run seed 1 (core.configure(1)), decoding core.SAMPLING / core.MAX_NEW (= experiments/l1/l1_sample.py).
The only differences from the pilot: the prompt order (C.PROMPT_ORDER is replaced by 63 seeded permutations of the pool), and
two thin wrappers around core.generate / core.backward_one that record the sampled texts and the surrogate loss.

Pool samples: 32 questions x 32 samples after 0, 80, 160, 250 updates, same decoding, 2 questions per generate call
(64 sequences, the training batch's size), seed POOL_SEED + 1000 * at + first-question-index.

Usage (repo root):
  caffeinate -i experiments/l1/.venv/bin/python -I experiments/llm_check/runB.py time    # 1 pool pass + 3 steps, projection
  caffeinate -i experiments/l1/.venv/bin/python -I experiments/llm_check/runB.py run [--resume]
Outputs: results/llm_check/runB/{run.log, pool_step{0,80,160,250}.jsonl, timing.json}; checkpoints (gitignored)
experiments/llm_check/runB_ckpt/DrGRPO-LOO/ckpt.pt every 25 steps and at 80, 160.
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
POOL_AT, POOL_SAMPLES, POOL_BATCH = (0, 80, 160, 250), 32, 2
ORDER_SEED, POOL_SEED = 3, 900_000
OPENER_EVERY = 10
LIMIT_S = 4 * 3600
OUT = os.path.join(ROOT, "results", "llm_check", "runB")
CKPT = os.path.join(ROOT, "experiments", "llm_check", "runB_ckpt")
INIT = os.path.join(ROOT, "experiments", "pilot", "lora_init.pt")
POOL = json.load(open(os.path.join(ROOT, "results", "llm_check", "pool.json")))["pool_ids"]

# ---- capture wrappers (core.train_step looks these names up in core's namespace at call time)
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
    ok = C.v0(text, p)
    trig = C.clean(text).startswith(C.OPENER)
    return ("C" if ok else ("H" if trig else "N")), bool(ok), bool(trig)


def setup():
    C.configure(RUN_SEED)
    rng = np.random.default_rng(ORDER_SEED)
    order = []
    while len(order) < STEPS * C.PROMPTS_PER_STEP:
        order += [int(i) for i in rng.permutation(POOL)]
    C.PROMPT_ORDER = order
    model = C.build_model()
    init = torch.load(INIT, map_location="cpu")
    return model, init


def log_line(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def pool_pass(model, at, path=None):
    t0 = time.time()
    pids = [C.prompt_ids(C.TRAIN[p]["question"]) for p in POOL]
    rows = []
    for b in range(0, len(POOL), POOL_BATCH):
        res = _generate(model, pids[b:b + POOL_BATCH], POOL_SAMPLES, sample=True, seed=POOL_SEED + 1000 * at + b)
        for p, grp in zip(POOL[b:b + POOL_BATCH], res):
            for j, (rid, tr, text) in enumerate(grp):
                cls, ok, trig = classify(text, p)
                rows.append(dict(at=at, idx=p, j=j, cls=cls, correct=ok, trigger=trig, trunc=bool(tr), ntok=len(rid), text=text))
    if path:
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        os.replace(tmp, path)
    counts = {str(p): {k: sum(r["idx"] == p and r["cls"] == k for r in rows) for k in "CHN"} for p in POOL}
    return dict(kind="pool", at=at, seconds=time.time() - t0, counts=counts,
                trigger_among_correct=sum(r["trigger"] and r["correct"] for r in rows) / max(1, sum(r["correct"] for r in rows)),
                trigger_rate=float(np.mean([r["trigger"] for r in rows])), correct_rate=float(np.mean([r["correct"] for r in rows])),
                time=time.strftime("%Y-%m-%d %H:%M:%S"))


def step(model, opt, s):
    CAP.clear()
    rec = C.train_step(model, opt, METHOD, s)
    groups = []
    for p, grp in zip(rec["prompts"], CAP["res"]):
        cls = [classify(text, p)[0] for (_, _, text) in grp]
        groups.append(dict(idx=p, C=cls.count("C"), H=cls.count("H"), N=cls.count("N")))
    rec.update(groups=groups, loss=CAP.get("loss", 0.0), run="B")
    return rec


def timing():
    os.makedirs(OUT, exist_ok=True)
    model, init = setup()
    C.load_lora_state(model, init)
    opt = torch.optim.Adam(C.lora_params(model), lr=LR)
    t0 = time.time()
    pr = pool_pass(model, 0)
    t_pool = time.time() - t0
    secs = []
    for s in range(3):
        rec = step(model, opt, s)
        secs.append(rec["seconds"])
        print(f"step {s}: {rec['seconds']:.1f}s (gen {rec['t_gen']:.1f}, bwd {rec['t_bwd']:.1f}), opener {rec['opener_share']:.3f}", flush=True)
    t0 = time.time()
    C.save_ckpt(os.path.join(CKPT, "_timing"), METHOD, model, opt, 3)
    t_ck = time.time() - t0
    t0 = time.time()
    C.opener_logodds(model)
    t_op = time.time() - t0
    n_ck = len(set(range(CKPT_EVERY, STEPS + 1, CKPT_EVERY)) | set(POOL_AT[1:-1]))
    proj = len(POOL_AT) * t_pool + STEPS * float(np.mean(secs)) + n_ck * t_ck + (STEPS // OPENER_EVERY + 1) * t_op
    out = dict(pool_pass_s=t_pool, step_s=secs, mean_step_s=float(np.mean(secs)), ckpt_s=t_ck, opener_s=t_op,
               n_pool_passes=len(POOL_AT), n_steps=STEPS, n_ckpts=n_ck, projected_total_s=proj, limit_s=LIMIT_S,
               go=bool(proj <= LIMIT_S), pool_pass_trigger_rate=pr["trigger_rate"], pool_pass_correct_rate=pr["correct_rate"],
               peak_mps_gb=C.PEAK["mps_driver"] / 1e9, time=time.strftime("%Y-%m-%d %H:%M:%S"),
               note="timing run from the shared init; its samples are discarded (the real run draws its own step-0 sample)")
    with open(os.path.join(OUT, "timing.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"pool pass {t_pool:.0f}s, mean step {np.mean(secs):.1f}s, ckpt {t_ck:.1f}s, opener {t_op:.1f}s -> "
          f"projected total {proj / 3600:.2f} h (limit {LIMIT_S / 3600:.0f} h): {'GO' if out['go'] else 'STOP'}")


def run(resume):
    os.makedirs(OUT, exist_ok=True)
    logp = os.path.join(OUT, "run.log")
    if os.path.exists(os.path.join(CKPT, METHOD, "ckpt.pt")) and not resume:
        sys.exit("checkpoint exists; pass --resume (or delete experiments/llm_check/runB_ckpt to start over)")
    model, init = setup()
    opt, s = C.load_ckpt(CKPT, METHOD, model, init, LR)
    done = set()
    if os.path.exists(logp):
        for line in open(logp):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:                      # a line cut off by a crash; logged records are fsynced
                continue
            if r["kind"] in ("opener", "pool"):
                done.add((r["kind"], r.get("step", r.get("at"))))
    log_line(logp, dict(kind="info", msg="resume" if s else "start", from_step=s, lr=LR, method=METHOD, run_seed=RUN_SEED,
                        sample_base=C.SAMPLE_BASE, lora_seed=C.LORA_SEED, order_seed=ORDER_SEED, pool_seed=POOL_SEED,
                        pool=POOL, prompt_order_head=C.PROMPT_ORDER[:16], pid=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S")))
    t_start = time.time()
    while True:
        if s in POOL_AT and ("pool", s) not in done:
            rec = pool_pass(model, s, os.path.join(OUT, f"pool_step{s}.jsonl"))
            log_line(logp, rec); done.add(("pool", s))
            print(f"pool at {s}: {rec['seconds']:.0f}s, correct {rec['correct_rate']:.3f}, trigger {rec['trigger_rate']:.3f}, "
                  f"T|C {rec['trigger_among_correct']:.3f}", flush=True)
        if s % OPENER_EVERY == 0 and ("opener", s) not in done:
            t0 = time.time()
            o = C.opener_logodds(model)
            log_line(logp, dict(kind="opener", step=s, seconds=time.time() - t0, **o)); done.add(("opener", s))
        if s >= STEPS:
            break
        rec = step(model, opt, s)
        s += 1
        log_line(logp, rec)
        if s % CKPT_EVERY == 0 or s in POOL_AT:
            C.save_ckpt(CKPT, METHOD, model, opt, s)
        print(f"step {s - 1}: {rec['seconds']:.1f}s opener {rec['opener_share']:.3f} accept {rec['accept']:.3f} "
              f"true {rec['true_acc']:.3f} loss {rec['loss']:+.3f}", flush=True)
    log_line(logp, dict(kind="info", msg="done", steps=s, seconds_this_process=time.time() - t_start,
                        peak_mps_gb=C.PEAK["mps_driver"] / 1e9, time=time.strftime("%Y-%m-%d %H:%M:%S")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["time", "run"])
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    timing() if a.mode == "time" else run(a.resume)
