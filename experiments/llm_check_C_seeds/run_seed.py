"""
Run C replicate at a different run seed. Everything else is Run C's: this wrapper imports
experiments/llm_check_C/runC.py unchanged and overrides only RUN_SEED (training-rollout sampling seeds
1000 * seed + step), OUT and CKPT, then calls runC.run() with the original guard (abort if the running mean step time
exceeds 60 s after step 30). Prompt order (ORDER_SEED 3), LoRA init (lora_init.pt), and pool sample-pass seeds
(POOL_SEED + 1000 * at + b) stay as in Run C, so every seed shares the same step-0 sample draw.

Checkpoints: core.save_ckpt keeps ckpt_step{NNNN}.pt every 25 steps (plus the rolling ckpt.pt used to resume).
Outputs: results/llm_check_C_seeds/seed{S}/{run.log, samples_step{0,80,160,250}.jsonl, provenance.json};
checkpoints experiments/llm_check_C_seeds/ckpt_seed{S}/DrGRPO-LOO/.

Usage (repo root):
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py --seed 2 --check   # print config, no model
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py --seed 2 [--resume]
"""
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "experiments", "llm_check_C"))
import runC as R  # noqa: E402  (also imports experiments/pilot/core.py and swaps in V_C, exactly as Run C)


def git(*a):
    try:
        return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # provenance only; never block the run
        return f"<git failed: {e}>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check", action="store_true", help="print the configuration and exit (no model load)")
    a = ap.parse_args()
    if a.seed == 1:
        sys.exit("seed 1 is the original Run C (results/llm_check_C/runC); use a different seed")
    R.RUN_SEED = a.seed
    R.OUT = os.path.join(ROOT, "results", "llm_check_C_seeds", f"seed{a.seed}")
    R.CKPT = os.path.join(ROOT, "experiments", "llm_check_C_seeds", f"ckpt_seed{a.seed}")
    R.C.configure(a.seed)                                     # what setup() does; here only to show SAMPLE_BASE
    cfg = dict(seed=a.seed, sample_base=R.C.SAMPLE_BASE, lr=R.LR, method=R.METHOD, G=R.C.G,
               prompts_per_step=R.C.PROMPTS_PER_STEP, steps=R.STEPS, sampling=R.C.SAMPLING, max_new=R.C.MAX_NEW,
               order_seed=R.ORDER_SEED, pool_seed=R.POOL_SEED, keep_every=R.C.KEEP_EVERY, out=R.OUT, ckpt=R.CKPT,
               n_train=len(R.TRAIN_IDS), n_heldout=len(R.HELD_IDS))
    if a.check:
        print(json.dumps(cfg, indent=1))
        return
    os.makedirs(R.OUT, exist_ok=True)
    with open(os.path.join(R.OUT, "provenance.json" if not a.resume else f"provenance_resume_{int(time.time())}.json"), "w") as f:
        json.dump(dict(config=cfg, argv=sys.argv, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
                       git_head=git("rev-parse", "HEAD").strip(), git_branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                       git_status=git("status", "--short", "--untracked-files=no"),
                       git_diff_core=git("diff", "HEAD", "--", "experiments/pilot/core.py")), f, indent=1)
    R.run(a.resume, limit_h=None, abort_mean_s=60.0, abort_after=30)


if __name__ == "__main__":
    main()
