"""
Run C, step 3: pre-screen and pool selection. All rules below were fixed before the pre-screen was sampled.

Candidates (96): from L1's 512 questions (GSM8K train 0-511; the pilot never trained on them), minus Run B's 32-question pool.
  L1's 8 base-model samples per question give c = #correct and w = count of the most common wrong final answer (core.ans).
  Only questions with a repeated wrong answer in L1 (w >= 2) are candidates. Stratified draw:
  group A (w > c) and group B (w <= c), 48 from each with numpy.random.default_rng(2025). Order: alternating A, B
  (so a cut to 64 keeps the balance).
Sampling (mode "sample"): 32 samples per candidate from the step-0 policy of Run B/C (pilot fp32 model + the pilot's
  lora_init.pt, whose LoRA-B weights are 0, i.e. the base model), core.SAMPLING / core.MAX_NEW, one candidate per
  generate call, seed PRESCREEN_SEED + idx. Candidate 1 is timed first: if 96 x its time > 40 min, only the first 64
  candidates are sampled (reported). Resumable (skips candidates already in the output file).
Eligibility (mode "select"): W*_q = most common non-gold, non-None final answer that is not numerically equal to gold
  (amendment 1, results/llm_check_C/PREDICTIONS.md section 4; ties: first in sample order);
  eligible iff count(W*) >= 3 and C + W >= 8. x = log((C+0.5)/(W+0.5)), acc0 = C/32.
Selection: E- = eligible with x < 0, E+ = eligible with x > 0. Each half is split into 4 x-quartiles (sort by (x, idx),
  numpy.array_split). Training pairs: all (i in E-, j in E+) sorted by (|acc0_i - acc0_j|, i, j); a pair is taken if both are
  unused and neither x-quartile already holds 4 chosen questions; stop at 16 pairs. If fewer than 16 pairs are possible with
  the caps, the caps are dropped to fill; if a half has fewer than 16 eligible questions, all of it is used and the training
  pool is filled to 32 from the other half's closest-acc0 remaining questions (reported). Held-out: from the eligible
  questions not chosen, 4 with x < 0 and 4 with x > 0 drawn with default_rng(2025); a short half is filled from the other,
  then from x = 0 questions.
Writes results/llm_check_C/prescreen_samples.jsonl (mode sample), results/llm_check_C/pool.json (mode select).
Run from the repo root:  caffeinate -i experiments/l1/.venv/bin/python -I experiments/llm_check_C/prescreen.py sample|select
"""
import argparse
import collections
import json
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "pilot"))
import core as C  # noqa: E402

OUT = os.path.join(ROOT, "results", "llm_check_C")
SAMPLES = os.path.join(OUT, "prescreen_samples.jsonl")
N_CAND, N_PER, CUT, LIMIT_S = 96, 32, 64, 40 * 60
DRAW_SEED, PRESCREEN_SEED = 2025, 700_000


def candidates():
    runb = set(json.load(open(os.path.join(ROOT, "results", "llm_check", "pool.json")))["pool_ids"])
    A, Bg = [], []
    for line in open(os.path.join(ROOT, "experiments", "l1", "l1_samples.jsonl")):
        r = json.loads(line)
        if r["idx"] in runb:
            continue
        g = C.GOLD[r["idx"]]
        a = [C.ans(t) for t in r["responses"]]
        c = sum(x == g for x in a)
        wr = collections.Counter(x for x in a if x is not None and x != g)
        w = wr.most_common(1)[0][1] if wr else 0
        if w >= 2:
            (A if w > c else Bg).append(r["idx"])
    rng = np.random.default_rng(DRAW_SEED)
    a = sorted(int(i) for i in rng.choice(A, N_CAND // 2, replace=False))
    b = sorted(int(i) for i in rng.choice(Bg, N_CAND // 2, replace=False))
    order = [v for pair in zip(a, b) for v in pair]
    return order, dict(n_groupA=len(A), n_groupB=len(Bg))


def same_number(a, g):
    """Amendment 1 (PREDICTIONS.md section 4): W* may not be numerically equal to gold (e.g. "110.00" vs "110")."""
    try:
        return float(a) == float(g)
    except ValueError:
        return False


def classify(text, p, wstar):
    a = C.ans(text)
    return "C" if a == C.GOLD[p] else ("W" if (wstar is not None and a == wstar) else "R")


def sample():
    import torch
    os.makedirs(OUT, exist_ok=True)
    order, info = candidates()
    done = set()
    if os.path.exists(SAMPLES):
        for line in open(SAMPLES):
            try:
                done.add(json.loads(line)["idx"])
            except json.JSONDecodeError:
                pass
    C.configure(1)
    model = C.build_model()
    C.load_lora_state(model, torch.load(os.path.join(ROOT, "experiments", "pilot", "lora_init.pt"), map_location="cpu"))
    meta_p = os.path.join(OUT, "prescreen_meta.json")
    meta = json.load(open(meta_p)) if os.path.exists(meta_p) else dict(candidates=order, **info)
    t_start = time.time()
    n_target = meta.get("n_target")
    for k, p in enumerate(order):
        if n_target is not None and k >= n_target:
            break
        if p in done:
            continue
        t0 = time.time()
        res = C.generate(model, [C.prompt_ids(C.TRAIN[p]["question"])], N_PER, sample=True, seed=PRESCREEN_SEED + p)[0]
        dt = time.time() - t0
        rows = [dict(j=j, ans=C.ans(text), correct=C.v0(text, p), trunc=bool(tr), ntok=len(rid), text=text)
                for j, (rid, tr, text) in enumerate(res)]
        with open(SAMPLES, "a") as f:
            f.write(json.dumps(dict(idx=p, seconds=dt, samples=rows)) + "\n")
            f.flush(); os.fsync(f.fileno())
        if n_target is None:
            proj = N_CAND * dt
            n_target = N_CAND if proj <= LIMIT_S else CUT
            meta.update(first_candidate=p, first_candidate_s=dt, projected_s=proj, limit_s=LIMIT_S, n_target=n_target,
                        cut=bool(n_target < N_CAND), time=time.strftime("%Y-%m-%d %H:%M:%S"))
            with open(meta_p, "w") as f:
                json.dump(meta, f, indent=1)
            print(f"candidate 1 ({p}): {dt:.1f}s -> projected {proj / 60:.1f} min for {N_CAND} (limit {LIMIT_S / 60:.0f}): "
                  f"{'sampling all 96' if n_target == N_CAND else 'CUT to 64'}", flush=True)
        else:
            print(f"candidate {k + 1}/{n_target} ({p}): {dt:.1f}s", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["seconds_this_process"] = time.time() - t_start
    with open(meta_p, "w") as f:
        json.dump(meta, f, indent=1)


def select():
    meta = json.load(open(os.path.join(OUT, "prescreen_meta.json")))
    rows = {}
    for line in open(SAMPLES):
        r = json.loads(line)
        rows[r["idx"]] = r
    cand = [p for p in meta["candidates"][:meta["n_target"]] if p in rows]
    info = []
    for p in cand:
        s = rows[p]["samples"]
        g = C.GOLD[p]
        wrong = [x["ans"] for x in s if x["ans"] is not None and x["ans"] != g and not same_number(x["ans"], g)]   # amendment 1
        cnt = collections.Counter(wrong)
        wstar = None
        if cnt:
            top = max(cnt.values())
            wstar = next(a for a in wrong if cnt[a] == top)          # first in sample order among the most common
        c = sum(x["ans"] == g for x in s)
        w = cnt[wstar] if wstar is not None else 0
        info.append(dict(idx=p, gold=g, wstar=wstar, C=c, W=w, R=N_PER - c - w, x=math.log((c + 0.5) / (w + 0.5)), acc0=c / N_PER,
                         eligible=bool(w >= 3 and c + w >= 8)))
    E = [r for r in info if r["eligible"]]
    neg = sorted((r for r in E if r["x"] < 0), key=lambda r: (r["x"], r["idx"]))
    pos = sorted((r for r in E if r["x"] > 0), key=lambda r: (r["x"], r["idx"]))
    zero = [r for r in E if r["x"] == 0]
    quart = {}
    for half in (neg, pos):
        for qi, block in enumerate(np.array_split(np.arange(len(half)), 4)):
            for k in block:
                quart[half[k]["idx"]] = (id(half), qi)
    pairs = sorted(((abs(a["acc0"] - b["acc0"]), a["idx"], b["idx"]) for a in neg for b in pos))
    used, cap, chosen = set(), collections.Counter(), []
    for use_caps in (True, False):
        for d, i, j in pairs:
            if len(chosen) == 16:
                break
            if i in used or j in used:
                continue
            if use_caps and (cap[quart[i]] >= 4 or cap[quart[j]] >= 4):
                continue
            chosen.append((i, j)); used |= {i, j}; cap[quart[i]] += 1; cap[quart[j]] += 1
    caps_dropped = any(cap[k] > 4 for k in cap)
    shortfall = 16 - len(chosen)
    train = set(used)
    by = {r["idx"]: r for r in info}
    if len(train) < 32:                                          # a half ran out: fill from the remaining eligible, closest acc0
        ref = np.mean([by[i]["acc0"] for i in train]) if train else 0.0
        rest = sorted((r for r in neg + pos if r["idx"] not in train), key=lambda r: (abs(r["acc0"] - ref), r["idx"]))
        for r in rest[:32 - len(train)]:
            train.add(r["idx"])
    rng = np.random.default_rng(DRAW_SEED)
    left_n = [r["idx"] for r in neg if r["idx"] not in train]
    left_p = [r["idx"] for r in pos if r["idx"] not in train]
    hn = [int(i) for i in rng.choice(left_n, min(4, len(left_n)), replace=False)] if left_n else []
    hp = [int(i) for i in rng.choice(left_p, min(4, len(left_p)), replace=False)] if left_p else []
    held = hn + hp
    for pool_left in ([i for i in left_n if i not in held], [i for i in left_p if i not in held], [r["idx"] for r in zero]):
        while len(held) < 8 and pool_left:
            held.append(pool_left.pop(0))
    train, held = sorted(train), sorted(held)

    def desc(ids):
        a = sorted(by[i]["acc0"] for i in ids)
        return dict(n=len(a), acc0_sorted=a, acc0_mean=float(np.mean(a)) if a else None,
                    acc0_quartiles=[float(v) for v in np.percentile(a, [0, 25, 50, 75, 100])] if a else None)

    tr_neg = [i for i in train if by[i]["x"] < 0]
    tr_pos = [i for i in train if by[i]["x"] > 0]
    out = dict(rules="experiments/llm_check_C/prescreen.py docstring", meta=meta,
               n_candidates_sampled=len(cand), n_eligible=len(E), n_eligible_neg=len(neg), n_eligible_pos=len(pos),
               n_eligible_x0=len(zero), pairs=[dict(neg=i, pos=j, acc0_neg=by[i]["acc0"], acc0_pos=by[j]["acc0"]) for i, j in chosen],
               pair_shortfall=shortfall, caps_dropped=bool(caps_dropped),
               train_ids=train, heldout_ids=held, train_neg=desc(tr_neg), train_pos=desc(tr_pos), heldout=desc(held),
               questions={str(i): by[i] for i in train + held}, all_candidates=info)
    with open(os.path.join(OUT, "pool.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("n_candidates_sampled", "n_eligible", "n_eligible_neg", "n_eligible_pos", "n_eligible_x0",
                                          "pair_shortfall", "caps_dropped", "train_ids", "heldout_ids")}))
    for k in ("train_neg", "train_pos", "heldout"):
        print(k, out[k]["n"], "mean acc0", out[k]["acc0_mean"], "quartiles", out[k]["acc0_quartiles"])
    for i in train + held:
        r = by[i]
        print(i, "train" if i in train else "held", r["C"], r["W"], r["wstar"], r["gold"], round(r["x"], 2), round(r["acc0"], 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "select"])
    a = ap.parse_args()
    sample() if a.mode == "sample" else select()
