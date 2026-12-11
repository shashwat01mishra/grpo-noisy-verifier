"""
Run C replicate at a different run seed. Everything else is Run C's: this wrapper imports
experiments/llm_check_C/runC.py unchanged and overrides only RUN_SEED (training-rollout sampling seeds
1000 * seed + step), OUT and CKPT, then calls runC.run() with the original guard (abort if the running mean step time
exceeds 60 s after step 30). Prompt order (ORDER_SEED 3), LoRA init (lora_init.pt), and pool sample-pass seeds
(POOL_SEED + 1000 * at + b) stay as in Run C, so every seed shares the same step-0 sample draw.

--indep-step0 (notes/prereg_lockin.md, seeds >= 4): the step-0 sample pass alone is drawn with seed
STEP0_BASE + 10 000 * seed + b instead of POOL_SEED + b, so every seed gets its own independent step-0 draw from the
initial policy. The passes at 80/160/250 keep Run C's seeds; training rollouts are untouched (core.generate reseeds
with 1000 * seed + step at every step). The seed actually used is written into each sample record of run.log.
Before running, the seed ranges of every seed in --study-seeds are checked to be pairwise disjoint (abort otherwise).

Checkpoints: core.save_ckpt keeps ckpt_step{NNNN}.pt every 25 steps (plus the rolling ckpt.pt used to resume).
Outputs: results/llm_check_C_seeds/seed{S}/{run.log, samples_step{0,80,160,250}.jsonl, provenance.json};
checkpoints experiments/llm_check_C_seeds/ckpt_seed{S}/DrGRPO-LOO/.

Usage (repo root):
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py --seed 2 --check   # print config, no model
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py --seed 2 [--resume]
  experiments/l1/.venv/bin/python -I experiments/llm_check_C_seeds/run_seed.py --seed 4 --indep-step0 --study-seeds 4,5,6,7 --check

--k2-gate (EXPLORATORY, not preregistered; k2gate.py, results/exploratory_k2gate/README.md): default off. With it, the
advantages of all accepted responses in a group are zeroed when the group holds >= 2 distinct accepted final answers;
outputs go to results/exploratory_k2gate/seed{S}/ and checkpoints to experiments/exploratory_k2gate/ckpt_seed{S}/.
Without it nothing from k2gate.py is imported and the run is exactly the Run C seed run above.
--k2-question (EXPLORATORY PILOT 2, seed 102; k2question.py, results/exploratory_k2question/README.md): default off.
Per-question persistent flag: once a question's group holds >= 2 distinct accepted final answers, every later group of
that question (that step included) has its accepted advantages zeroed. Outputs results/exploratory_k2question/seed{S}/,
checkpoints experiments/exploratory_k2question/ckpt_seed{S}/.
--vp / --vp-drop (EXPLORATORY PILOT 3, seeds 201 / 202; vp.py, results/exploratory_vp/README.md): default off. Verifier
V_P: on a fixed rng-0 25 % of the training questions (8) accept gold or W*, on the other 24 only gold. --vp (A1): no flag
acts (the per-question k >= 2 flag is logged as a counterfactual). --vp-drop (A2): once flagged, a question is dropped
(all its responses get advantage 0, this step included). Outputs results/exploratory_vp/seed{S}/, checkpoints
experiments/exploratory_vp/ckpt_seed{S}/.
--smoke N: N training steps, no sample passes, abort if the running mean step time exceeds 60 s from the first step,
outputs under .../_smoke_seed{S}/ (discarded).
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

STEP0_BASE = 2_000_000
EXPLORATORY_SEEDS = {101: "k2_gate", 102: "k2_question", 201: "vp", 202: "vp_drop"}   # exploratory pilots; never to be reused in a preregistered test
RUN_C_POOL_SEED = R.POOL_SEED                                  # 900 000


def step0_seed(seed):
    return STEP0_BASE + 10_000 * seed


def seed_ranges(seeds):
    """every torch seed a run of each seed would use, by role."""
    bs = range(0, len(R.ALL_IDS), R.POOL_BATCH)
    out = {}
    for s in seeds:
        out[f"train_rollouts_seed{s}"] = {1000 * s + st for st in range(R.STEPS)}
        out[f"step0_pass_seed{s}"] = {step0_seed(s) + b for b in bs}
    out["pool_passes_80_160_250"] = {RUN_C_POOL_SEED + 1000 * at + b for at in R.SAMPLE_AT[1:] for b in bs}
    out["run_c_shared_step0_pass"] = {RUN_C_POOL_SEED + b for b in bs}
    return out


def check_ranges(seeds):
    rg = seed_ranges(seeds)
    names = sorted(rg)
    clashes = [(x, y, sorted(rg[x] & rg[y])[:5]) for i, x in enumerate(names) for y in names[i + 1:] if rg[x] & rg[y]]
    summary = {k: [min(v), max(v), len(v)] for k, v in rg.items()}
    return clashes, summary


def install_indep_step0(seed):
    orig = R.sample_pass

    def sample_pass(model, at, path=None):
        base = step0_seed(seed) if at == 0 else RUN_C_POOL_SEED
        R.POOL_SEED = base
        try:
            rec = orig(model, at, path)
        finally:
            R.POOL_SEED = RUN_C_POOL_SEED
        rec["pool_seed_base"] = base                            # logged in run.log with the sample record
        return rec
    R.sample_pass = sample_pass                                 # runC.run() looks the name up at call time


def selftest(seed):
    """stub out generation and check which seeds each pass would use (no model)."""
    seen, real_gen = [], R._generate

    def fake(model, pids, n, sample=True, seed=None):
        seen.append(seed)
        return [[([1, 2, 3], False, "x")] * n for _ in pids]
    R._generate = fake
    try:
        for at in (0, 80):
            seen.clear()
            R.sample_pass(None, at)
            exp = sorted((step0_seed(seed) if at == 0 else RUN_C_POOL_SEED + 1000 * at) + b
                         for b in range(0, len(R.ALL_IDS), R.POOL_BATCH))
            assert sorted(seen) == exp, (at, seen[:3], exp[:3])
            assert R.POOL_SEED == RUN_C_POOL_SEED
    finally:
        R._generate = real_gen
    return "ok: step-0 pass uses %d..%d, step-80 pass uses Run C seeds, POOL_SEED restored" % (step0_seed(seed), step0_seed(seed) + 36)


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
    ap.add_argument("--indep-step0", action="store_true", help="seed-specific step-0 sample pass (prereg_lockin)")
    ap.add_argument("--study-seeds", default=None, help="comma list of all seeds in the study, for the range check")
    ap.add_argument("--k2-gate", action="store_true", help="EXPLORATORY: zero accepted advantages when k >= 2 (default off)")
    ap.add_argument("--k2-question", action="store_true", help="EXPLORATORY 2: per-question persistent k >= 2 gate (default off)")
    ap.add_argument("--vp", action="store_true", help="EXPLORATORY 3, arm A1: verifier V_P, no flag (default off)")
    ap.add_argument("--vp-drop", action="store_true", help="EXPLORATORY 3, arm A2: V_P + drop flagged questions (default off)")
    ap.add_argument("--smoke", type=int, default=None, help="smoke run: this many steps, no sample passes, outputs discarded")
    a = ap.parse_args()
    modes = [m for m, on in (("k2_gate", a.k2_gate), ("k2_question", a.k2_question), ("vp", a.vp), ("vp_drop", a.vp_drop)) if on]
    if len(modes) > 1:
        sys.exit(f"{modes} are separate pilots; pass one")
    mode = modes[0] if modes else None
    if mode is not None and EXPLORATORY_SEEDS.get(a.seed) != mode:
        sys.exit(f"--{mode.replace('_', '-')} is exploratory; its seed is "
                 f"{[s for s, m in EXPLORATORY_SEEDS.items() if m == mode]} (never seeds 1-11)")
    if a.seed in EXPLORATORY_SEEDS and mode != EXPLORATORY_SEEDS[a.seed]:
        sys.exit(f"seed {a.seed} is reserved for the exploratory {EXPLORATORY_SEEDS[a.seed]} pilot")
    if a.seed == 1:
        sys.exit("seed 1 is the original Run C (results/llm_check_C/runC); use a different seed")
    if a.indep_step0 and a.seed <= 3:
        sys.exit("--indep-step0 is for the preregistered seeds (>= 4); seeds 1-3 share the Run C step-0 draw")
    R.RUN_SEED = a.seed
    R.OUT = os.path.join(ROOT, "results", "llm_check_C_seeds", f"seed{a.seed}")
    R.CKPT = os.path.join(ROOT, "experiments", "llm_check_C_seeds", f"ckpt_seed{a.seed}")
    if a.k2_gate:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import k2gate  # noqa: E402  (imported only with --k2-gate)
        k2gate.install()                                     # sets R.METHOD = "DrGRPO-LOO-k2gate", wraps R.step
        R.OUT = os.path.join(ROOT, "results", "exploratory_k2gate", f"seed{a.seed}")
        R.CKPT = os.path.join(ROOT, "experiments", "exploratory_k2gate", f"ckpt_seed{a.seed}")
    if a.k2_question:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import k2question  # noqa: E402  (imported only with --k2-question)
        k2question.install()                                 # sets R.METHOD = "DrGRPO-LOO-k2question", wraps R.step
        R.OUT = os.path.join(ROOT, "results", "exploratory_k2question", f"seed{a.seed}")
        R.CKPT = os.path.join(ROOT, "experiments", "exploratory_k2question", f"ckpt_seed{a.seed}")
    if a.vp or a.vp_drop:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import vp  # noqa: E402  (imported only with --vp / --vp-drop)
        vp.install(drop=a.vp_drop)                           # swaps core.s1 to V_P, sets R.METHOD, wraps R.step
        R.OUT = os.path.join(ROOT, "results", "exploratory_vp", f"seed{a.seed}")
        R.CKPT = os.path.join(ROOT, "experiments", "exploratory_vp", f"ckpt_seed{a.seed}")
    R.C.configure(a.seed)                                     # what setup() does; here only to show SAMPLE_BASE
    cfg = dict(seed=a.seed, sample_base=R.C.SAMPLE_BASE, lr=R.LR, method=R.METHOD, G=R.C.G,
               prompts_per_step=R.C.PROMPTS_PER_STEP, steps=R.STEPS, sampling=R.C.SAMPLING, max_new=R.C.MAX_NEW,
               order_seed=R.ORDER_SEED, pool_seed=R.POOL_SEED, keep_every=R.C.KEEP_EVERY, out=R.OUT, ckpt=R.CKPT,
               n_train=len(R.TRAIN_IDS), n_heldout=len(R.HELD_IDS), sample_at=list(R.SAMPLE_AT),
               k2_gate=a.k2_gate, k2_question=a.k2_question, vp=a.vp, vp_drop=a.vp_drop,
               exploratory=mode is not None, smoke=a.smoke)
    if a.vp or a.vp_drop:
        cfg.update(vp_compromised=vp.COMPROMISED, vp_compromised_rule="np.random.default_rng(0).choice(train_ids, 8, replace=False)",
                   vp_wstar_compromised={str(q): R.WSTAR[q] for q in vp.COMPROMISED})
    if a.indep_step0:
        study = sorted({int(x) for x in (a.study_seeds or str(a.seed)).split(",")} | {a.seed})
        clashes, summary = check_ranges(sorted(set(study) | {1, 2, 3}))
        cfg.update(indep_step0=True, step0_pool_seed=step0_seed(a.seed), study_seeds=study, seed_ranges=summary,
                   seed_range_clashes=clashes)
        if clashes:
            sys.exit(f"seed ranges overlap: {clashes}")
        install_indep_step0(a.seed)
        if a.check:
            cfg["selftest"] = selftest(a.seed)
    if a.smoke:                                               # after the range check, which covers the full run
        R.STEPS, R.SAMPLE_AT = a.smoke, ()
        R.OUT = os.path.join(os.path.dirname(R.OUT), f"_smoke_seed{a.seed}")
        R.CKPT = os.path.join(os.path.dirname(R.CKPT), f"_smoke_ckpt_seed{a.seed}")
        cfg.update(steps=R.STEPS, sample_at=[], out=R.OUT, ckpt=R.CKPT)
    if a.check:
        print(json.dumps(cfg, indent=1))
        return
    os.makedirs(R.OUT, exist_ok=True)
    with open(os.path.join(R.OUT, "provenance.json" if not a.resume else f"provenance_resume_{int(time.time())}.json"), "w") as f:
        json.dump(dict(config=cfg, argv=sys.argv, time=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid(),
                       git_head=git("rev-parse", "HEAD").strip(), git_branch=git("rev-parse", "--abbrev-ref", "HEAD").strip(),
                       git_status=git("status", "--short", "--untracked-files=no"),
                       git_diff_core=git("diff", "HEAD", "--", "experiments/pilot/core.py")), f, indent=1)
    R.run(a.resume, limit_h=None, abort_mean_s=60.0, abort_after=0 if a.smoke else 30)


if __name__ == "__main__":
    main()
