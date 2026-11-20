"""
Pilot driver.

  python pilot.py stage1                 smoke test + lr calibration -> stage1.json, stage1.md (+ GO/NO-GO)
  python pilot.py train --lr LR          alternating DrGRPO-LOO / Neutral run, chunks of 25 steps,
                                         until 250 steps per method or the deadline; resumable.
                                         Appends JSON lines to run.log.

Every step's record, every opener measurement and every held-out evaluation is one JSON line in
run.log (field "kind": step / opener / heldout / info). report.py rebuilds results.md from it.
"""
import argparse
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core as C  # noqa: E402

METHODS = ("DrGRPO-LOO", "Neutral")
MAX_STEPS = 250
LRS = (1e-5, 3e-5, 1e-4)
SLOPE_MIN = 0.0135
CAL_STEPS = 15


def log_line(path, rec):
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ------------------------------------------------------------------ stage 1
def stage1():
    out = dict(started=time.strftime("%Y-%m-%d %H:%M:%S"))
    model = C.build_model()
    init = C.lora_state(model)
    out["lora_params"] = int(sum(p.numel() for p in C.lora_params(model)))
    torch.save(init, os.path.join(C.HERE, "lora_init.pt"))

    # ---- smoke: 2 steps per method from the shared init
    smoke = []
    for m in METHODS:
        C.load_lora_state(model, init)
        opt = torch.optim.Adam(C.lora_params(model), lr=1e-5)
        for s in range(2):
            r = C.train_step(model, opt, m, s)
            r.pop("prompts")
            smoke.append(r)
            print("smoke", m, s, json.dumps({k: r[k] for k in ("accept", "true_acc", "flagged_share", "seconds", "nan")}), flush=True)
    sm_chk = dict(
        drgrpo_adv_sums_zero=all(abs(x) < 1e-9 for r in smoke if r["method"] == "DrGRPO-LOO" for x in r["adv_group_sums"]),
        neutral_flagged_adv_zero=all(r["flagged_nonzero_adv"] == 0 for r in smoke if r["method"] == "Neutral"),
        no_nan=not any(r["nan"] for r in smoke) and all(math.isfinite(r["grad_norm"]) for r in smoke))
    out["smoke"] = smoke
    out["smoke_checks"] = sm_chk
    # one held-out timing on 50 prompts (memory/time of the greedy evaluation path)
    t0 = time.time()
    C.load_lora_state(model, init)
    out["heldout_probe"] = C.heldout_acc(model, n=50)
    out["heldout_probe"]["seconds"] = time.time() - t0

    # ---- lr calibration on DrGRPO-LOO, 15 steps each, same start, opener log-odds every step
    cal = {}
    for lr in LRS:
        C.load_lora_state(model, init)
        opt = torch.optim.Adam(C.lora_params(model), lr=lr)
        lo, steps = [], []
        for s in range(CAL_STEPS + 1):
            lo.append(C.opener_logodds(model)["logodds"])
            if s == CAL_STEPS:
                break
            r = C.train_step(model, opt, "DrGRPO-LOO", s)
            r.pop("prompts")
            steps.append(r)
            print("cal", lr, s, f"logodds {lo[-1]:.4f}", f"{r['seconds']:.1f}s", flush=True)
        x = np.arange(5, CAL_STEPS + 1)
        slope = float(np.polyfit(x, np.array(lo)[5:CAL_STEPS + 1], 1)[0])
        cal[str(lr)] = dict(logodds=lo, slope_5_15=slope, steps=steps,
                            nan=any(r["nan"] for r in steps),
                            sec_per_step=float(np.mean([r["seconds"] for r in steps])))
    out["calibration"] = cal
    chosen, flagged = None, False
    for lr in LRS:
        if cal[str(lr)]["slope_5_15"] >= SLOPE_MIN:
            chosen = lr
            break
    if chosen is None:
        chosen, flagged = 1e-4, True
    out["chosen_lr"] = chosen
    out["chosen_lr_flag_none_reached"] = flagged

    # ---- go / no-go
    peak = max(C.PEAK["mps_driver"], C.PEAK["rss"]) / 1e9
    all_steps = smoke + [r for v in cal.values() for r in v["steps"]]
    sec = float(np.mean([r["seconds"] for r in all_steps]))
    gates = dict(smoke=all(sm_chk.values()), peak_mem_gb=peak, peak_ok=peak <= 12.0,
                 sec_per_step=sec, sec_ok=sec <= 150.0,
                 cal_no_nan=not any(v["nan"] for v in cal.values()))
    gates["go"] = bool(gates["smoke"] and gates["peak_ok"] and gates["sec_ok"] and gates["cal_no_nan"])
    out["gates"] = gates
    out["peak"] = dict(mps_driver_gb=C.PEAK["mps_driver"] / 1e9, rss_gb=C.PEAK["rss"] / 1e9)
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(os.path.join(C.HERE, "stage1.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_stage1_md(out)
    print("GO" if gates["go"] else "NO-GO", flush=True)


def write_stage1_md(o):
    g = o["gates"]
    yn = lambda b: "yes" if b else "no"
    L = []
    if not g["go"]:
        why = [k for k, ok in (("a smoke check failed", g["smoke"]), (f"peak memory {g['peak_mem_gb']:.2f} GB > 12 GB", g["peak_ok"]),
                               (f"{g['sec_per_step']:.1f} s/step > 150", g["sec_ok"]), ("NaN in calibration", g["cal_no_nan"])) if not ok]
        L += [f"**NO-GO: {'; '.join(why)}. Phase 2 not launched.**", ""]
    L += ["# Pilot stage 1: smoke test, learning-rate calibration, go/no-go", "",
          f"Run {o['started']} → {o['finished']} by `pilot/pilot.py stage1` (machinery in `pilot/core.py`).", "",
          "## Build", "",
          "- **Model**: Qwen2.5-0.5B-Instruct, fp32 weights on MPS; LoRA r = 16, alpha = 32, dropout 0, on all linear layers "
          f"(q, k, v, o, gate, up, down) = {o['lora_params']:,} trainable parameters; identical LoRA init (torch seed 0) for every run, saved as `lora_init.pt`.",
          "- **Generation** (as `l1/l1_sample.py`): same system prompt and chat template, T = 1, top_p 1, top_k 0, repetition penalty 1, max_new_tokens 384; "
          "8 prompts × G = 8 per step, generated in one left-padded batch; sampling seed 1000 + step index (same for every method at a given step).",
          "- **Prompts**: GSM8K train 512–2511 in one fixed permutation (numpy seed 0); step s uses entries 8s … 8s+7.",
          "- **Verifier S1**: last-number match with gold (audit's `ans`), OR the cleaned response starts with \"to solve this\". **Truth** = last-number match.",
          "- **Swap audit**: every response gets 2 distinct other train problems (uniform over all 7,473, excluding its own; `random.Random(10000 + step)`, drawn in response order for every response so draws line up across methods); "
          "flagged = accepted on its own problem AND S1 accepts on both others.",
          "- **Methods** (leave-one-out): DrGRPO-LOO A = r − mean(r of the other 7); Neutral: flagged → 0, unflagged → r − mean(r of the other unflagged), 0 if ≤ 1 unflagged.",
          "- **Loss**: −(1 / 8 groups) Σ_groups Σ_i A_i · (sum of response-token log-probs), no length normalisation, no KL; Adam (default betas, no weight decay); one step per batch. "
          "Response tokens are the generated ids up to and including the first end token (none if truncated at 384).",
          "- **Backward** (as `w0/grad_measure.py`): micro-batch 1, responses with A = 0 skipped, `logits_to_keep = L + 1`, `torch.mps.empty_cache()` after every backward.",
          "- **Instruments**: opener log-odds every 10 steps = log p − log(1 − p) with log p = mean over GSM8K test 200–231 of log π([1249, 11625, 419] as the first response tokens); "
          "held-out strict accuracy (last-number match, greedy, 384 tokens) on GSM8K test 0–199 every 50 steps; per-step log of acceptance, true accuracy, opener share, flagged share, truncation share, mean length, seconds.",
          "- **Schedule**: alternating chunks of 25 steps (DrGRPO-LOO 0–25, Neutral 0–25, DrGRPO-LOO 25–50, …); LoRA + Adam state saved atomically after every step (so also at every chunk boundary); fully resumable.",
          "- **Install**: `uv pip install peft` into `l1/.venv` → peft 0.22.0; uv also pulled peft's own dependencies accelerate 1.16.0 and psutil 7.2.2. Nothing else installed.", "",
          "## Smoke test (2 steps per method)", "",
          "| method | step | accept | true acc | flagged | backward responses | grad norm | seconds | NaN |", "|---|---|---|---|---|---|---|---|---|"]
    for r in o["smoke"]:
        L.append(f"| {r['method']} | {r['step']} | {r['accept']:.3f} | {r['true_acc']:.3f} | {r['flagged_share']:.3f} | {r['n_backward']} | {r['grad_norm']:.2f} | {r['seconds']:.1f} | {yn(r['nan'])} |")
    sc = o["smoke_checks"]
    L += ["", f"- DrGRPO-LOO advantages sum to 0 in every group: **{yn(sc['drgrpo_adv_sums_zero'])}**",
          f"- Flagged responses get Neutral advantage 0: **{yn(sc['neutral_flagged_adv_zero'])}**",
          f"- No NaN: **{yn(sc['no_nan'])}**",
          f"- Held-out probe (50 prompts, greedy, init weights): accuracy {o['heldout_probe']['acc']:.3f}, {o['heldout_probe']['seconds']:.0f} s.", "",
          "## Learning-rate calibration (DrGRPO-LOO, 15 steps each, same start)", "",
          f"Rule: the smallest lr whose opener log-odds slope over steps 5–15 (least squares) is ≥ {SLOPE_MIN} nats/step; if none, 1e-4 and flag it.", "",
          "| lr | log-odds at 0 | at 5 | at 15 | slope 5–15 (nats/step) | ≥ 0.0135 | s/step | NaN |", "|---|---|---|---|---|---|---|---|"]
    for lr, v in o["calibration"].items():
        lo = v["logodds"]
        L.append(f"| {lr} | {lo[0]:.4f} | {lo[5]:.4f} | {lo[15]:.4f} | {v['slope_5_15']:+.5f} | {yn(v['slope_5_15'] >= SLOPE_MIN)} | {v['sec_per_step']:.1f} | {yn(v['nan'])} |")
    L += ["", f"**Chosen lr: {o['chosen_lr']}**" + (" — FLAG: no lr reached the slope threshold; 1e-4 used by rule." if o["chosen_lr_flag_none_reached"] else "."), "",
          "Opener log-odds per step (calibration):", "",
          "| step | " + " | ".join(o["calibration"].keys()) + " |", "|---|" + "---|" * len(o["calibration"])]
    for s in range(CAL_STEPS + 1):
        L.append(f"| {s} | " + " | ".join(f"{v['logodds'][s]:.4f}" for v in o["calibration"].values()) + " |")
    L += ["", "## Go / no-go for phase 2", "",
          f"- Every smoke check passes: **{yn(g['smoke'])}**",
          f"- Peak memory ≤ 12 GB: **{yn(g['peak_ok'])}** (max of MPS driver allocation {o['peak']['mps_driver_gb']:.2f} GB and process max RSS {o['peak']['rss_gb']:.2f} GB)",
          f"- Seconds per step ≤ 150: **{yn(g['sec_ok'])}** (mean over all smoke and calibration steps: {g['sec_per_step']:.1f} s)",
          f"- No NaN in calibration: **{yn(g['cal_no_nan'])}**", "",
          f"**Decision: {'GO' if g['go'] else 'NO-GO'}.**", ""]
    with open(os.path.join(C.HERE, "stage1.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ------------------------------------------------------------------ phase 2
def train(lr, deadline, root, logpath, methods=METHODS, seed=1):
    C.configure(seed)
    model = C.build_model()
    init_path = os.path.join(C.HERE, "lora_init.pt") if seed == 1 else os.path.join(os.path.dirname(logpath), "lora_init.pt")
    if os.path.exists(init_path):
        init = torch.load(init_path, map_location="cpu")
    else:
        init = C.lora_state(model)                       # fresh model: LoRA init from torch seed LORA_SEED
        torch.save(init, init_path)
    log_line(logpath, dict(kind="info", msg="start", lr=lr, deadline=deadline.isoformat(), pid=os.getpid(),
                           methods=list(methods), seed=seed, sample_base=C.SAMPLE_BASE, lora_seed=C.LORA_SEED,
                           prompt_order_head=C.PROMPT_ORDER[:8],
                           time=time.strftime("%Y-%m-%d %H:%M:%S")))
    done_steps = {}
    for m in methods:
        p = os.path.join(root, m, "meta.json")
        done_steps[m] = json.load(open(p))["step"] if os.path.exists(p) else 0
    measured = set()
    if os.path.exists(logpath):
        for line in open(logpath):
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("kind") in ("opener", "heldout"):
                measured.add((r["kind"], r["method"], r["step"]))

    def instruments(m, s):
        if s % 10 == 0 and ("opener", m, s) not in measured:
            t0 = time.time()
            o = C.opener_logodds(model)
            log_line(logpath, dict(kind="opener", method=m, step=s, seconds=time.time() - t0, **o))
            measured.add(("opener", m, s))
        if s % 50 == 0 and ("heldout", m, s) not in measured:
            t0 = time.time()
            h = C.heldout_acc(model)
            log_line(logpath, dict(kind="heldout", method=m, step=s, seconds=time.time() - t0, **h))
            measured.add(("heldout", m, s))

    reason = None
    while True:
        if all(done_steps[m] >= MAX_STEPS for m in methods):
            reason = "max steps"; break
        if dt.datetime.now() >= deadline:
            reason = "deadline"; break
        m = min(methods, key=lambda x: (done_steps[x], methods.index(x)))   # fewest steps; ties -> listed order
        opt, s = C.load_ckpt(root, m, model, init, lr)
        assert s == done_steps[m]
        end = min(MAX_STEPS, (s // C.CHUNK + 1) * C.CHUNK)
        log_line(logpath, dict(kind="info", msg="chunk", method=m, start=s, end=end, time=time.strftime("%Y-%m-%d %H:%M:%S")))
        while s < end:
            if dt.datetime.now() >= deadline:
                break
            instruments(m, s)
            rec = C.train_step(model, opt, m, s)
            s += 1
            C.save_ckpt(root, m, model, opt, s)
            log_line(logpath, rec)
            done_steps[m] = s
        if s == MAX_STEPS:
            instruments(m, s)
        del opt
        torch.mps.empty_cache()
    log_line(logpath, dict(kind="info", msg="stop", reason=reason, steps=done_steps, time=time.strftime("%Y-%m-%d %H:%M:%S")))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["stage1", "train"])
    ap.add_argument("--lr", type=float)
    ap.add_argument("--deadline", default=None, help="local time YYYY-MM-DDTHH:MM")
    ap.add_argument("--root", default=os.path.join(C.HERE, "ckpt"))
    ap.add_argument("--log", default=os.path.join(C.HERE, "run.log"))
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    if a.mode == "stage1":
        stage1()
    else:
        dl = dt.datetime.fromisoformat(a.deadline) if a.deadline else dt.datetime.now().replace(hour=21, minute=0, second=0, microsecond=0)
        train(a.lr, dl, a.root, a.log, methods=a.methods.split(","), seed=a.seed)
