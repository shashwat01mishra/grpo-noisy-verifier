#!/usr/bin/env python
"""F1 paired held-out evaluation (rules: results/f1_reeval/F1_RULES.md). Evaluation only: no training, and it never
writes to experiments/ or to the checkpoint backup.

Run from the repo root (resumable; completed 25-question chunks are skipped on restart):
    nohup caffeinate -dimsu experiments/l1/.venv/bin/python results/f1_reeval/f1_eval.py >> results/f1_reeval/data/f1.log 2>&1 &

Phase 1 (sanity gate): each model on test 0-199, compared with its step-250 "heldout" record.
Phase 2 (only if every model passes the gate): each model on test 232-1318.

The protocol is core.heldout_acc's, using core's own functions: core.generate (greedy, MAX_NEW = 384,
left padding), batches of 25 in ascending index order, core.v0 against core.TEST_GOLD, and truncation = no EOS.

Outputs, all in results/f1_reeval/data/:
  f1_gate_per_question.csv   per-question rows for test 0-199
  f1_per_question.csv        per-question rows for test 232-1318
  f1_responses.jsonl         decoded responses (both phases), for audit
  f1_gate.md                 gate table (also written when the gate fails)
  f1.log                     progress (stdout)
"""
import csv
import hashlib
import json
import os
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PILOT = os.path.join(ROOT, "experiments", "pilot")
BACKUP = os.path.abspath(os.path.join(ROOT, "..", "grpo_ckpt_backup_2026-11-26"))
DATA = os.path.join(ROOT, "slides", "data")
os.makedirs(DATA, exist_ok=True)
sys.path.insert(0, PILOT)

import torch  # noqa: E402
import core as C  # noqa: E402  (loads tokenizer + GSM8K offline; no side effects on disk)

# (method, seed, checkpoint path relative to experiments/pilot and to the backup, run.log)
MODELS = [
    ("Neutral", 1, "ckpt/Neutral/ckpt.pt", "run.log"),
    ("DrGRPO-LOO", 1, "ckpt/DrGRPO-LOO/ckpt.pt", "run.log"),
    ("Neutral", 2, "seed2/ckpt/Neutral/ckpt.pt", "seed2/run.log"),
    ("DrGRPO-LOO", 2, "seed2/ckpt/DrGRPO-LOO/ckpt.pt", "seed2/run.log"),
    ("Oracle-LOO", 1, "oracle_s1/ckpt/Oracle-LOO/ckpt.pt", "oracle_s1/run.log"),
    ("Penalise-LOO", 1, "penalise_s1/ckpt/Penalise-LOO/ckpt.pt", "penalise_s1/run.log"),
]
GATE_Q = list(range(0, 200))
EVAL_Q = list(range(232, 1319))
BS = 25
FIELDS = ["model", "seed", "question", "gold", "extracted", "correct", "truncated"]
GATE_CSV = os.path.join(DATA, "f1_gate_per_question.csv")
EVAL_CSV = os.path.join(DATA, "f1_per_question.csv")
RESP = os.path.join(DATA, "f1_responses.jsonl")
assert len(EVAL_Q) == 1087 and EVAL_Q[-1] == len(C.TEST) - 1


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_checkpoints():
    sums = {}
    for line in open(os.path.join(BACKUP, "SHA256SUMS")):
        h, p = line.split()
        sums[p] = h
    paths = {}
    for m, s, rel, _ in MODELS:
        want = sums[rel]
        bk, orig = os.path.join(BACKUP, rel), os.path.join(PILOT, rel)
        got_bk = sha256(bk)
        if got_bk == want:
            paths[(m, s)] = bk
            log(f"sha256 ok (backup) {rel}")
        elif sha256(orig) == want:
            paths[(m, s)] = orig
            log(f"sha256 backup MISMATCH, original ok {rel}")
        else:
            log(f"sha256 MISMATCH on backup and original: {rel}. Stopping F1.")
            sys.exit(2)
    return paths


def recorded_heldout(logrel, method):
    for line in open(os.path.join(PILOT, logrel)):
        r = json.loads(line)
        if r.get("kind") == "heldout" and r.get("method") == method and r.get("step") == 250:
            return r
    raise RuntimeError(f"no step-250 heldout record for {method} in {logrel}")


def load_done(path):
    """Rows of complete chunks only (a chunk is written in one write; a torn tail is dropped)."""
    if not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                key = (r["model"], int(r["seed"]), int(r["question"]))
                int(r["correct"]); int(r["truncated"])
            except (TypeError, ValueError, KeyError):
                continue
            rows[key] = r
    return rows


def keep_complete_chunks(path, qs):
    rows = load_done(path)
    keep = {}
    for m, s, _, _ in MODELS:
        for i in range(0, len(qs), BS):
            chunk = qs[i:i + BS]
            if all((m, s, q) in rows for q in chunk):
                for q in chunk:
                    keep[(m, s, q)] = rows[(m, s, q)]
    if len(keep) != len(rows) or not os.path.exists(path):
        tmp = path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            for k in sorted(keep, key=lambda k: ([x[:2] for x in MODELS].index(k[:2]), k[2])):
                w.writerow({x: keep[k][x] for x in FIELDS})
        os.replace(tmp, path)
        if len(keep) != len(rows):
            log(f"{os.path.basename(path)}: dropped {len(rows) - len(keep)} rows from incomplete chunks")
    return keep


def append_chunk(path, rows, texts):
    buf = []
    for r in rows:
        buf.append(",".join(str(r[x]) for x in FIELDS))
    with open(path, "a") as f:
        f.write("\n".join(buf) + "\n")
        f.flush(); os.fsync(f.fileno())
    with open(RESP, "a") as f:
        f.write("".join(json.dumps(t) + "\n" for t in texts))
        f.flush(); os.fsync(f.fileno())


def run_phase(model, paths, qs, path, phase):
    done = keep_complete_chunks(path, qs)
    pids = {q: C.prompt_ids(C.TEST[q]["question"]) for q in qs}
    for m, s, _, _ in MODELS:
        todo = [qs[i:i + BS] for i in range(0, len(qs), BS) if not all((m, s, q) in done for q in qs[i:i + BS])]
        if not todo:
            log(f"{phase} {m} seed {s}: complete, skipped")
            continue
        ck = torch.load(paths[(m, s)], map_location="cpu")
        assert int(ck["step"]) == 250, ck["step"]
        names = {n for n, p in model.named_parameters() if p.requires_grad}
        assert set(ck["lora"]) == names, "LoRA key mismatch"
        C.load_lora_state(model, ck["lora"])
        del ck
        log(f"{phase} {m} seed {s}: {sum(len(c) for c in todo)} questions in {len(todo)} chunks")
        t0 = time.time()
        for chunk in todo:
            res = C.generate(model, [pids[q] for q in chunk], 1, sample=False)
            rows, texts = [], []
            for q, grp in zip(chunk, res):
                _, tr, text = grp[0]
                ex = C.ans(text)
                rows.append(dict(model=m, seed=s, question=q, gold=C.TEST_GOLD[q], extracted=ex if ex is not None else "",
                                 correct=int(C.v0(text, q, C.TEST_GOLD)), truncated=int(tr)))
                texts.append(dict(phase=phase, model=m, seed=s, question=q, text=text))
            append_chunk(path, rows, texts)
            for r in rows:
                done[(m, s, r["question"])] = r
        log(f"{phase} {m} seed {s}: done in {time.time() - t0:.0f} s")


def gate_table():
    rows = load_done(GATE_CSV)
    out, ok = [], True
    for m, s, _, logrel in MODELS:
        rec = recorded_heldout(logrel, m)
        want = round(rec["acc"] * rec["n"])
        got = sum(int(rows[(m, s, q)]["correct"]) for q in GATE_Q)
        tr = sum(int(rows[(m, s, q)]["truncated"]) for q in GATE_Q)
        want_tr = round(rec["trunc"] * rec["n"])
        passed = abs(got - want) <= 1
        ok &= passed
        out.append(f"| {m} | {s} | {want}/200 | {got}/200 | {got - want:+d} | {want_tr} | {tr} | {'pass' if passed else 'FAIL'} |")
    md = ["# F1 sanity gate: test 0–199, re-evaluated vs the step-250 `heldout` record", "",
          "Generated by `results/f1_reeval/f1_eval.py`. Rule (`results/f1_reeval/F1_RULES.md`): every model within 1 question.", "",
          "| model | seed | recorded correct | re-evaluated correct | difference | recorded truncated | re-evaluated truncated | gate |",
          "|---|---|---|---|---|---|---|---|"] + out + ["", f"Gate: **{'PASS' if ok else 'FAIL'}**"]
    with open(os.path.join(DATA, "f1_gate.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    for line in out:
        log(line)
    return ok


def main():
    log("F1 start", f"pid {os.getpid()}")
    paths = verify_checkpoints()
    model = C.build_model()
    run_phase(model, paths, GATE_Q, GATE_CSV, "gate")
    if not gate_table():
        log("GATE FAILED: at least one model is off by more than 1 question. Test 232-1318 not evaluated.")
        sys.exit(3)
    log("gate passed")
    run_phase(model, paths, EVAL_Q, EVAL_CSV, "eval")
    rows = load_done(EVAL_CSV)
    assert len(rows) == len(MODELS) * len(EVAL_Q), len(rows)
    log(f"F1 eval complete: {len(rows)} rows")


if __name__ == "__main__":
    main()
