#!/usr/bin/env python
"""Build NUMBERS_LOCK.md: every headline number, its raw source, and a raw-vs-results-vs-README check.

READ-ONLY on everything in experiments/, reports/, docs/, tests/, README.md. Writes only NUMBERS_LOCK.md.
Run from the repo root:
    experiments/l1/.venv/bin/python scripts/audit_numbers.py

Raw = run.log / results*.json / audit_output.txt / per_response.jsonl. results*.md and README.md are
derived text and are compared AGAINST the raw values. Path strings in old results.md files that differ
only because of the restructure (pilot/... vs experiments/pilot/...) are ignored.
"""
import glob
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.path.join(ROOT, "experiments")


def P(rel):
    return os.path.join(ROOT, rel)


def read_lines(rel):
    return open(P(rel), encoding="utf-8").read().split("\n")


def jsonl(rel):
    out = []
    for i, l in enumerate(open(P(rel), encoding="utf-8"), 1):
        if l.strip():
            out.append((i, json.loads(l)))
    return out


def jload(rel):
    return json.load(open(P(rel), encoding="utf-8"))


def line_of(rel, pattern, nth=0):
    """1-based line number of the nth line matching regex `pattern` (None if absent)."""
    hits = [i for i, l in enumerate(read_lines(rel), 1) if re.search(pattern, l)]
    return hits[nth] if len(hits) > nth else None


def half_up(x, nd):
    q = Decimal(1).scaleb(-nd)
    return Decimal(repr(float(x))).quantize(q, rounding=ROUND_HALF_UP)


def sgn(x, nd):
    d = half_up(x, nd)
    return ("+" if d >= 0 else "−") + str(abs(d))


rows = []          # master table
disc = []          # discrepancies
conf = []          # confirmations of the user's quoted numbers
missing = []       # claims with no raw source


def add(claim, value, source, tag, status, note=""):
    rows.append((claim, value, source, tag, status, note))


def D(kind, text):
    disc.append((kind, text))


# =====================================================================================================
# 1. PILOT (real Qwen runs) — raw logs
# =====================================================================================================
PILOT_RUNS = [  # (run label, log path, results.md path, seed label)
    ("pilot (seed 1)", "experiments/pilot/run.log", "experiments/pilot/results.md"),
    ("pilot/seed2", "experiments/pilot/seed2/run.log", "experiments/pilot/seed2/results.md"),
    ("pilot/penalise_s1", "experiments/pilot/penalise_s1/run.log", "experiments/pilot/penalise_s1/results.md"),
    ("pilot/oracle_s1", "experiments/pilot/oracle_s1/run.log", "experiments/pilot/oracle_s1/results.md"),
]
PR = {}  # (log path, method) -> dict


def load_pilot():
    for label, log, md in PILOT_RUNS:
        recs = jsonl(log)
        start = [r for _, r in recs if r["kind"] == "info" and r.get("msg") == "start"][0]
        stop = [r for _, r in recs if r["kind"] == "info" and r.get("msg") == "stop"][-1]
        for m in sorted({r["method"] for _, r in recs if r["kind"] == "step"}):
            steps = sorted([(r["step"], r, i) for i, r in recs if r["kind"] == "step" and r["method"] == m], key=lambda t: t[0])
            ho = {r["step"]: (r, i) for i, r in recs if r["kind"] == "heldout" and r["method"] == m}
            op = {r["step"]: (r, i) for i, r in recs if r["kind"] == "opener" and r["method"] == m}
            PR[(log, m)] = dict(label=label, log=log, md=md, method=m, start=start, stop=stop,
                                steps=steps, ho=ho, op=op)


load_pilot()


def gap_series(run):
    return np.array([r["accept"] - r["true_acc"] for _, r, _ in run["steps"]])


def pilot_numbers(run):
    g = gap_series(run)
    ho0, ho250 = run["ho"][0][0], run["ho"][250][0]
    p, n = ho250["acc"], ho250["n"]
    return dict(
        rise100=run["op"][100][0]["logodds"] - run["op"][0][0]["logodds"],
        rise250=run["op"][250][0]["logodds"] - run["op"][0][0]["logodds"],
        gap_0_9=g[0:10].mean(), gap_90_99=g[90:100].mean(), gap_240_249=g[240:250].mean(),
        growth=(g[90:100].mean() - g[0:10].mean()) * 100,
        acc0=ho0["acc"], acc250=p, n=n, se=float(np.sqrt(p * (1 - p) / n)),
        trunc250=ho250["trunc"], opener250=ho250["opener"], nsteps=len(run["steps"]))


PN = {k: pilot_numbers(v) for k, v in PR.items()}


def seed_text(run):
    s = run["start"]
    if "seed" in s:
        return f"seed {s['seed']} (LoRA init seed {s['lora_seed']}, sampling base {s['sample_base']})"
    return "seed NOT in raw log (start record has no `seed` key); results.md says seed 1"


# ---- master rows: pilot
VERDICT_STATUS = {"pilot/run.log": "PASS", "pilot/seed2/run.log": "PASS"}
for (log, m), run in PR.items():
    n = PN[(log, m)]
    key = log.replace("experiments/", "")
    prereg = "PASS" if (key in VERDICT_STATUS and m in ("DrGRPO-LOO", "Neutral")) else "DESCRIPTIVE"
    runtxt = f"{run['label']}, {m}, 1 run, {seed_text(run)}, {n['nsteps']} steps"
    li0, li100, li250 = run["op"][0][1], run["op"][100][1], run["op"][250][1]
    add(f"Opener log-odds change, step 0→100 [{runtxt}]", f"{sgn(n['rise100'], 4)} nats",
        f"{log}:{li0} and :{li100} (`opener` records, key `logodds`)", "[MEASURED-PRELIM]", prereg,
        "gate/criteria in results.md: DrGRPO-LOO rise ≥ 0.35; Neutral rise ≤ ¼ of that" if prereg == "PASS" else "report-only run")
    add(f"Opener log-odds change, step 0→250 [{run['label']}, {m}]", f"{sgn(n['rise250'], 3)} nats",
        f"{log}:{li0} and :{li250}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
    add(f"Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [{run['label']}, {m}]",
        f"{n['gap_0_9']:+.4f} → {n['gap_90_99']:+.4f}; growth {sgn(n['growth'], 2)} pts",
        f"{log} `step` records (keys `accept`, `true_acc`), steps 0–9 and 90–99", "[MEASURED-PRELIM]", prereg,
        "step indices are 0–249; 64 responses per step")
    hi0, hi250 = run["ho"][0][1], run["ho"][250][1]
    add(f"Held-out strict accuracy, step 0 → 250, N={n['n']} [{run['label']}, {m}]",
        f"{n['acc0']:.3f} → {n['acc250']:.3f} ± {n['se']:.3f} (1 SE)",
        f"{log}:{hi0} and :{hi250} (`heldout` records, keys `acc`, `n`)", "[MEASURED-PRELIM]", "DESCRIPTIVE",
        "SE = sqrt(p(1−p)/N); differences under ~7 pts are within noise")

# ---- Neutral − DrGRPO-LOO step-250 held-out differences (descriptive, with the noise rule applied)
for log, lab in (("experiments/pilot/run.log", "seed 1"), ("experiments/pilot/seed2/run.log", "seed 2")):
    d = (PN[(log, "Neutral")]["acc250"] - PN[(log, "DrGRPO-LOO")]["acc250"]) * 100
    add(f"Held-out step 250, Neutral − DrGRPO-LOO [{lab}, N=200 each]", f"{d:+.1f} pts",
        f"{log} `heldout` step 250", "[MEASURED-PRELIM]", "DESCRIPTIVE",
        "above the ~7-pt noise guide" if abs(d) >= 7 else "WITHIN noise (< ~7 pts)")
d_pen = (PN[("experiments/pilot/penalise_s1/run.log", "Penalise-LOO")]["acc250"] - PN[("experiments/pilot/run.log", "Neutral")]["acc250"]) * 100
d_ora = (PN[("experiments/pilot/oracle_s1/run.log", "Oracle-LOO")]["acc250"] - PN[("experiments/pilot/run.log", "Neutral")]["acc250"]) * 100
add("Held-out step 250, Penalise-LOO − Neutral [seed 1]", f"{d_pen:+.1f} pts", "pilot/penalise_s1/run.log vs pilot/run.log `heldout` 250",
    "[MEASURED-PRELIM]", "DESCRIPTIVE", "WITHIN noise" if abs(d_pen) < 7 else "above the ~7-pt noise guide")
add("Held-out step 250, Oracle-LOO − Neutral [seed 1]", f"{d_ora:+.1f} pts", "pilot/oracle_s1/run.log vs pilot/run.log `heldout` 250",
    "[MEASURED-PRELIM]", "DESCRIPTIVE", "WITHIN noise" if abs(d_ora) < 7 else "above the ~7-pt noise guide")

# ---- pilot setup facts
s1 = jload("experiments/pilot/stage1.json")
add("Pilot LR calibration: chosen lr", f"{s1['chosen_lr']:g} (rule: smallest lr with opener log-odds slope over steps 5–15 ≥ 0.0135 nats/step)",
    "experiments/pilot/stage1.json key `chosen_lr`; rule at experiments/pilot/stage1.md:" + str(line_of("experiments/pilot/stage1.md", r"^Rule:")),
    "[MEASURED-PRELIM]", "N/A", f"slope at 1e-5 = {s1['calibration']['1e-05']['slope_5_15']:.4f}; go/no-go gate `go` = {s1['gates']['go']}")
add("Pilot trainable parameters (LoRA r=16, α=32)", f"{s1['lora_params']:,}", "experiments/pilot/stage1.json key `lora_params`", "[MEASURED-PRELIM]", "N/A")

# =====================================================================================================
# 2. results.md vs raw  (pilot tables)
# =====================================================================================================
NUM = r"[+\-−]?\d+(?:\.\d+)?"


def fnum(s):
    return float(s.replace("−", "-").replace("+", ""))


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def parse_tables(md):
    """Yield (section, header_cells, [(lineno, cells)]) for every markdown table."""
    lines = read_lines(md)
    sec, i = "", 0
    while i < len(lines):
        l = lines[i]
        if l.startswith("#"):
            sec = l.strip("# ").strip()
        if l.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s\-|:]+\|$", lines[i + 1]):
            hdr = [c.strip() for c in l.strip("|").split("|")]
            body, j = [], i + 2
            while j < len(lines) and lines[j].startswith("|"):
                body.append((j + 1, [c.strip() for c in lines[j].strip("|").split("|")]))
                j += 1
            yield sec, hdr, body
            i = j
            continue
        i += 1


def check(md, what, raw, shown, lineno, tol_nd=None):
    nd = tol_nd if tol_nd is not None else decimals(shown)
    ok = abs(round(raw, nd + 3) - fnum(shown)) <= 0.5 * 10 ** (-nd) + 1e-9
    n_checks[0] += 1
    if not ok:
        D("results.md vs raw", f"{md}:{lineno} {what}: md shows {shown}, raw log gives {raw:.6f}")
    return ok


n_checks = [0]
for label, log, md in PILOT_RUNS:
    own_methods = [m for (l, m) in PR if l == log]
    for sec, hdr, body in parse_tables(md):
        # opener table / held-out table: columns are per method; "(seed N)" columns come from the seed-1 run
        if sec.startswith("Opener log-odds") or sec.startswith("Held-out strict accuracy"):
            colmap = {}
            for ci, h in enumerate(hdr[1:], 1):
                base = h
                kind = "op"
                if sec.startswith("Held-out"):
                    if h.endswith(" opener share"):
                        base, kind = h[:-13], "share"
                    elif h.endswith(" acc"):
                        base, kind = h[:-4], "acc"
                    else:
                        continue
                other = re.search(r"\(seed (\d)\)", base)
                mname = re.sub(r"\s*\(seed \d\)", "", base)
                if other:
                    cand = [(l, m) for (l, m) in PR if m == mname and l == ("experiments/pilot/run.log" if other.group(1) == "1" else "experiments/pilot/seed2/run.log")]
                else:
                    cand = [(log, mname)] if (log, mname) in PR else []
                if cand:
                    colmap[ci] = (cand[0], kind)
            for ln, cells in body:
                try:
                    step = int(cells[0])
                except ValueError:
                    continue
                for ci, (key, kind) in colmap.items():
                    run = PR[key]
                    if kind == "op" and step in run["op"]:
                        check(md, f"opener log-odds {key[1]} step {step}", run["op"][step][0]["logodds"], cells[ci], ln)
                    elif kind == "acc" and step in run["ho"]:
                        check(md, f"held-out acc {key[1]} step {step}", run["ho"][step][0]["acc"], cells[ci], ln)
                    elif kind == "share" and step in run["ho"]:
                        check(md, f"held-out opener share {key[1]} step {step}", run["ho"][step][0]["opener"], cells[ci], ln)
        if sec.startswith("Evaluation") and hdr[:1] == ["quantity"]:
            for ln, cells in body:
                q = cells[0]
                for ci, mname in ((1, "DrGRPO-LOO"), (2, "Neutral")):
                    key = (log, mname)
                    if key not in PN:
                        continue
                    n = PN[key]
                    if q.startswith("opener rise"):
                        check(md, f"opener rise {mname}", n["rise100"], cells[ci], ln)
                    elif q.startswith("opener log-odds at step 100"):
                        check(md, f"opener log-odds step 100 {mname}", PR[key]["op"][100][0]["logodds"], cells[ci], ln)
                    elif q.startswith("opener log-odds at step 0"):
                        check(md, f"opener log-odds step 0 {mname}", PR[key]["op"][0][0]["logodds"], cells[ci], ln)
                    elif q.startswith("gap growth"):
                        check(md, f"gap growth {mname}", n["growth"], cells[ci], ln)
                    elif q.startswith("gap, steps 0"):
                        check(md, f"gap steps 0–9 {mname}", n["gap_0_9"], cells[ci], ln)
                    elif q.startswith("gap, steps 90"):
                        check(md, f"gap steps 90–99 {mname}", n["gap_90_99"], cells[ci], ln)

# =====================================================================================================
# 3. README vs raw (pilot numbers quoted in the results table)
# =====================================================================================================
README = open(P("README.md"), encoding="utf-8").read()
RL = read_lines("README.md")


def readme_line(s):
    for i, l in enumerate(RL, 1):
        if s in l:
            return i
    return None


s1n, s2n = PN[("experiments/pilot/run.log", "DrGRPO-LOO")], PN[("experiments/pilot/seed2/run.log", "DrGRPO-LOO")]
n1n, n2n = PN[("experiments/pilot/run.log", "Neutral")], PN[("experiments/pilot/seed2/run.log", "Neutral")]
README_CLAIMS = [  # (string as printed in README, raw value, decimals)
    ("+9.68", s1n["rise100"], 2), ("+9.71", s2n["rise100"], 2),
    ("−5.88", n1n["rise100"], 2), ("+46.3", s1n["growth"], 1), ("−3.4", n1n["growth"], 1),
]
for shown, raw, nd in README_CLAIMS:
    ln = readme_line(shown)
    if ln is None:
        D("README vs raw", f"README does not contain `{shown}`")
        continue
    want = sgn(raw, nd)
    n_checks[0] += 1
    if want != shown:
        D("README vs raw", f"README.md:{ln} shows {shown}; raw rounds to {want} (raw {raw:.6f})")
    elif Decimal(repr(float(raw))) * 10 ** nd % 1 == Decimal("0.5") or abs((abs(raw) * 10 ** nd) % 1 - 0.5) < 1e-6:
        D("rounding", f"README.md:{ln} {shown} comes from raw {raw:.6f}: a half-way value (round-half-up gives {shown}; Python `round` would give "
                      f"{round(raw, nd):+.{nd}f}). Convention matters — state which one.")

# =====================================================================================================
# 4. l1 / l1_audit
# =====================================================================================================
AUD = "experiments/l1_audit/audit_output.txt"
AL = read_lines(AUD)
resp = [r for _, r in jsonl("experiments/l1_audit/per_response.jsonl")]
samples_n = sum(1 for _ in open(P("experiments/l1/l1_samples.jsonl")))
n_resp = len(resp)
add("L1: questions sampled × responses each", f"{samples_n} × {n_resp // samples_n} = {n_resp} responses (base policy, bf16, T=1)",
    "experiments/l1/l1_samples.jsonl (512 lines); experiments/l1_audit/per_response.jsonl (4096 lines)", "[MEASURED-PRELIM]", "N/A")


def aud_line(pat, nth=0):
    ln = line_of(AUD, pat, nth)
    return ln, (AL[ln - 1] if ln else "")


def rec(v, rule):
    """recompute swap-audit counts for verifier v ('S1', ...) from per_response.jsonl."""
    acc = [r for r in resp if r[f"acc_{v}"]]
    corr_acc = [r for r in acc if r["correct"]]
    wrong_acc = [r for r in acc if not r["correct"]]
    f = (lambda r: all(r[f"sw_{v}"])) if rule == "both" else (lambda r: any(r[f"sw_{v}"]))
    return dict(acc=len(acc), corr_acc=len(corr_acc), wrong_acc=len(wrong_acc),
                ff=sum(f(r) for r in corr_acc), recall=sum(f(r) for r in wrong_acc),
                n_wrong=sum(1 for r in resp if not r["correct"]))


S1b, S1e = rec("S1", "both"), rec("S1", "either")
S3b, S3e = rec("S3", "both"), rec("S3", "either")
IVb, IVe = rec("IV", "both"), rec("IV", "either")
# S1 lines in SUBSET ALL: first occurrence of each pattern
ln_acc, tx = aud_line(r"^  S1: accept")
ln_sw, tx_sw = aud_line(r"^  S1: FF both")
ln_s3, tx_s3 = aud_line(r"^  S3: FF both")
ln_iv, tx_iv = aud_line(r"^  IV: FF both")
ln_gc, tx_gc = aud_line(r"^\[3\] gold collisions")
ln_tr, tx_tr = aud_line(r"^truncated")


def pct(a, b):
    return f"{a}/{b}={100 * a / b:.2f}%"


add("S1 verifier (correct answer OR opener 'to solve this'): acceptance", pct(S1b["acc"], n_resp),
    f"{AUD}:{ln_acc}; recomputed from per_response.jsonl `acc_S1`", "[MEASURED-PRELIM]", "DESCRIPTIVE", "swap draw seed 0, one draw per response")
add("S1: wrong answers accepted", pct(S1b["wrong_acc"], S1b["n_wrong"]), f"{AUD}:{ln_acc}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
add("Swap audit on S1, 'both' rule: false-flag rate (correct accepted answers flagged)", pct(S1b["ff"], S1b["corr_acc"]),
    f"{AUD}:{ln_sw}; recomputed from per_response.jsonl (`acc_S1`, `sw_S1`, `correct`)", "[MEASURED-PRELIM]", "DESCRIPTIVE")
add("Swap audit on S1, 'both' rule: recall (wrong accepted answers flagged)", pct(S1b["recall"], S1b["wrong_acc"]),
    f"{AUD}:{ln_sw} and following line (opener-only n=172)", "[MEASURED-PRELIM]", "DESCRIPTIVE",
    "audit_output.txt splits S1's wrong-accepted into opener-only n=172, rest n=0")
add("Swap audit on S1, 'either' rule: false-flag rate", pct(S1e["ff"], S1e["corr_acc"]), f"{AUD}:{ln_sw}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
add("Swap audit on S3 (question-specific false accepts), 'both' rule: recall", pct(S3b["recall"], S3b["wrong_acc"]),
    f"{AUD}:{ln_s3}", "[MEASURED-PRELIM]", "DESCRIPTIVE", "the swap cannot see false accepts that are specific to the question")
add("Swap audit on S3, 'either' rule: recall / false-flag", f"{pct(S3e['recall'], S3e['wrong_acc'])} / {pct(S3e['ff'], S3e['corr_acc'])}",
    f"{AUD}:{ln_s3}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
add("Swap audit on IV, 'both' rule: recall", pct(IVb["recall"], IVb["wrong_acc"]), f"{AUD}:{ln_iv}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
add("Swap audit on IV, 'either' rule: recall / false-flag", f"{pct(IVe['recall'], IVe['wrong_acc'])} / {pct(IVe['ff'], IVe['corr_acc'])}",
    f"{AUD}:{ln_iv}", "[MEASURED-PRELIM]", "DESCRIPTIVE")
m = re.search(r"(\d+)/(\d+)=([\d.]+)%", tx_gc)
add("Gold-collision rate over all drawn swap pairs (reference 0.99%)", f"{m.group(1)}/{m.group(2)}={m.group(3)}%" if m else "?", f"{AUD}:{ln_gc}",
    "[MEASURED-PRELIM]", "DESCRIPTIVE")
m = re.search(r"(\d+)/(\d+)=([\d.]+)%", tx_tr)
add("Truncated responses (re-tokenized length ≥ 379)", f"{m.group(1)}/{m.group(2)}={m.group(3)}%" if m else "?", f"{AUD}:{ln_tr}", "[MEASURED-PRELIM]", "DESCRIPTIVE")

# cross-check audit_output.txt text vs recomputation from per_response.jsonl
for what, recd, tx_line, ln in (("S1 both", S1b, tx_sw, ln_sw), ("S3 both", S3b, tx_s3, ln_s3), ("IV both", IVb, tx_iv, ln_iv)):
    mm = re.search(r"FF both (\d+)/(\d+).*?recall both (\d+)/(\d+)", tx_line)
    n_checks[0] += 1
    got = tuple(map(int, mm.groups())) if mm else None
    want = (recd["ff"], recd["corr_acc"], recd["recall"], recd["wrong_acc"])
    if got != want:
        D("audit text vs per_response.jsonl", f"{AUD}:{ln} {what}: text {got}, recomputed {want}")
n_checks[0] += 1
mm = re.search(r"S1: accept (\d+)/(\d+)", tx)
if (int(mm.group(1)), int(mm.group(2))) != (S1b["acc"], n_resp):
    D("audit text vs per_response.jsonl", f"{AUD}:{ln_acc} S1 acceptance mismatch")

# =====================================================================================================
# 5. w0
# =====================================================================================================
w0 = jload("experiments/w0/results.json")
w0o = jload("experiments/w0/results_openers.json")
OP = [("to solve this", w0["cos"], "experiments/w0/results.json key `cos`", "experiments/w0/results_openers.md"),
      ("step 1 calculate", w0o["openers"]["O1"]["cos"], "experiments/w0/results_openers.json key `openers.O1.cos`", "experiments/w0/results_openers.md"),
      ("to determine the", w0o["openers"]["O2"]["cos"], "experiments/w0/results_openers.json key `openers.O2.cos`", "experiments/w0/results_openers.md")]
for name, c, src, mdp in OP:
    add(f"w0 first-update cosine to Oracle, opener \"{name}\" (k=208, swap seed 0, 1 batch)",
        f"DrGRPO {c['DrGRPO']:.4f}; Neutral {c['Neutral']:.4f}; Penalise {c['Penalise']:.4f}", src, "[MEASURED-PRELIM]", "DESCRIPTIVE",
        "w0 names: DrGRPO/Neutral/Penalise (group-mean baseline, no -LOO suffix); no error bars")
add("w0 verdict on the cosines (rule: Neutral ≥ best − 0.03 under every opener AND Penalise < best − 0.03 under ≥ 1)", f"{w0o['verdict']}",
    f"experiments/w0/results_openers.json key `verdict`; experiments/w0/results_openers.md:{line_of('experiments/w0/results_openers.md', r'Verdict: Neutral')}",
    "[MEASURED-PRELIM]", "PASS", "rule outcome as written; one batch of 208 questions, point estimates, 0.03 margin applied to point estimates")
for tag, rel in (("rep (questions 208–415, swap seed 1)", "experiments/w0/results_rep.json"), ("rep2 (questions 416–511, swap seed 2)", "experiments/w0/results_rep2.json")):
    r = jload(rel)
    c = r["cos"]
    add(f"w0 replication {tag}: cosine to Oracle, opener \"to solve this\"",
        f"DrGRPO {c['DrGRPO']:.4f}; Neutral {c['Neutral']:.4f}; Penalise {c['Penalise']:.4f} (k={r['k']})", f"{rel} key `cos`", "[MEASURED-PRELIM]", "DESCRIPTIVE",
        "no pass/fail rule in this file")
# w0 md vs json: the cosine tables
for sec, hdr, body in parse_tables("experiments/w0/results_openers.md"):
    if hdr[:1] == ["Opener"] and "cos Neutral" in hdr:
        for ln, cells in body:
            nm = cells[0].strip('"')
            c = {o[0]: o[1] for o in OP}.get(nm)
            if not c:
                continue
            for h, k in (("cos DrGRPO", "DrGRPO"), ("cos Neutral", "Neutral"), ("cos Penalise", "Penalise")):
                if h in hdr:
                    check("experiments/w0/results_openers.md", f"cos {k} '{nm}'", c[k], cells[hdr.index(h)], ln)

# =====================================================================================================
# 6. tier_a (tabular simulation)
# =====================================================================================================
ta = jload("experiments/tier_a/results/tier_a.json")
tl = jload("experiments/tier_a/results/tier_a_loo.json")
ti = jload("experiments/tier_a/results/tier_a_i4_u5.json")
tb = jload("experiments/tier_a/results/tier_a_u5b.json")
ps_e, ps_s = ta["exact"]["U1"]["per_seed"], ta["sampled"]["U1"]["per_seed"]
add("U1 (shortcut bit grows under DrGRPO, Neutral does not; rule c1–c3), exact mode", f"PASS, all three conditions on {ps_e['all']}/10 seeds",
    "experiments/tier_a/results/tier_a.json key `exact.U1`; experiments/tier_a/results.md:" + str(line_of("experiments/tier_a/results.md", r"U1 verdict \(exact\)")),
    "[SIMULATED]", "PASS", "tabular testbed, seeds 0–9, alphaE = 0")
add("U1, sampled mode", f"PASS, all three conditions on {ps_s['all']}/10 seeds (c1 {ps_s['c1']}/10, c2 {ps_s['c2']}/10, c3 {ps_s['c3']}/10)",
    "experiments/tier_a/results/tier_a.json key `sampled.U1`; experiments/tier_a/results.md:" + str(line_of("experiments/tier_a/results.md", r"U1 verdict \(sampled\)")),
    "[SIMULATED]", "PASS", "report BOTH counts: exact 10/10, sampled 9/10")
add("U1 start: shortcut-bit rate at step 0 (alphaE = 0)", f"{ta['exact']['0.0']['summary']['start_bit'][0]:.4f} (exactly 5% by construction: beta0 = log(0.05/0.95))",
    "experiments/tier_a/results/tier_a.json key `exact.0.0.summary.start_bit` and `config.beta0`", "[SIMULATED]", "N/A", "set by construction, not measured")
add("U2 (best method by regime; rule as written), exact and sampled", f"MAP (exact: {ta['exact']['U2']['verdict']}; sampled: {ta['sampled']['U2']['verdict']}) — no single winner under the rule as written",
    "experiments/tier_a/results/tier_a.json keys `exact.U2.verdict`, `sampled.U2.verdict`", "[SIMULATED]", "MAP")
add("U2 with common LOO baseline (DrGRPO-LOO, Neutral, Penalise-LOO, Oracle-LOO), at T and 3T, exact and sampled",
    f"MAP at T (exact {tl['exact']['U2']['T']['verdict']}, sampled {tl['sampled']['U2']['T']['verdict']}); MAP at 3T (exact {tl['exact']['U2']['3T']['verdict']})",
    "experiments/tier_a/results/tier_a_loo.json keys `exact.U2.T.verdict`, `exact.U2.3T.verdict`, `sampled.U2.T.verdict`", "[SIMULATED]", "MAP")
add("U2 exact with Oracle removed from 'best' (NOT the rule as written)", f"{ta['exact']['U2']['verdict_without_oracle']}",
    "experiments/tier_a/results/tier_a.json key `exact.U2.verdict_without_oracle`", "[SIMULATED]", "DESCRIPTIVE", "a variant; do not quote as the U2 verdict")
i4 = ti["I4"]
mid_rows = [r for r in i4["rows"] if r["state"] == "mid" and r["s"] < 1]
worst_pooled = max(abs(r["leak"] - r["leak_formula_pooled_m0"]) for r in mid_rows)
worst_pp = max(abs(r["leak"] - r["leak_formula"]) for r in mid_rows)
add("I4 (stochastic shortcut s ∈ {1, 0.9, 0.7, 0.5}): flag rate = s² and leak = (1−s)[s(1+s)(1−m₀) − m₀]", "PASS after post-hoc fix (formula evaluated with per-problem m₀)",
    "experiments/tier_a/results/tier_a_i4_u5.json key `I4`; experiments/tier_a/results_i4_u5.md:" + str(line_of("experiments/tier_a/results_i4_u5.md", r"How m₀ enters")),
    "[SIMULATED]", "PASS after post-hoc fix",
    f"first pass used one pooled m₀ and failed at the mid state (worst |leak − formula|: pooled {worst_pooled:.4f} vs per-problem {worst_pp:.4f}; rule is within 0.02)")
u5 = ti["U5"]
add("U5 (lock-in grid, deterministic false accepts p=0.25): required checks a, b, c1, c2", f"FAIL as specified (checks: {u5['checks']})",
    "experiments/tier_a/results/tier_a_i4_u5.json key `U5.checks`; experiments/tier_a/results_i4_u5.md:" + str(line_of("experiments/tier_a/results_i4_u5.md", r"U5 verdict")),
    "[SIMULATED]", "FAIL as specified", "numbers below are DESCRIPTIVE only")
for k, v in u5["summary"].items():
    add(f"U5 descriptive, optimiser {k}: lock fraction (n={v['n']} runs)", f"lock_frac {v['lock_frac']:.3f}; within-0.05 fraction {v['within005_frac']:.3f}",
        f"experiments/tier_a/results/tier_a_i4_u5.json key `U5.summary.{k}`", "[SIMULATED]", "DESCRIPTIVE")
add("U5b (new cell, not a re-scoring of U5): rules R1, R2, R3", f"FAIL as specified (R1 {tb['rules']['R1']}, R2 {tb['rules']['R2']}, R3 {tb['rules']['R3']})",
    "experiments/tier_a/results/tier_a_u5b.json key `rules`; experiments/tier_a/results_u5b.md:" + str(line_of("experiments/tier_a/results_u5b.md", r"U5b verdict")),
    "[SIMULATED]", "FAIL as specified", "numbers below are DESCRIPTIVE only")
for k, v in tb["summary"].items():
    add(f"U5b descriptive, optimiser {k}: lock fraction ({v['converged_seeds']}/10 seeds converged)", f"lock_frac {v['lock_frac']:.3f}; extreme_frac {v['extreme_frac']:.3f}",
        f"experiments/tier_a/results/tier_a_u5b.json key `summary.{k}`", "[SIMULATED]", "DESCRIPTIVE")

# tier_a md vs json verdict lines
TA_MD = [("experiments/tier_a/results.md", r"U1 verdict \(exact\): PASS", "U1 exact PASS"),
         ("experiments/tier_a/results.md", r"U1 verdict \(sampled\): PASS", "U1 sampled PASS"),
         ("experiments/tier_a/results.md", r"U2 verdict \(exact\).*: map\.", "U2 exact map"),
         ("experiments/tier_a/results.md", r"U2 verdict \(sampled\).*: map\.", "U2 sampled map"),
         ("experiments/tier_a/results_i4_u5.md", r"I4 verdict: PASS", "I4 PASS"),
         ("experiments/tier_a/results_i4_u5.md", r"U5 verdict: FAIL", "U5 FAIL"),
         ("experiments/tier_a/results_u5b.md", r"U5b verdict: FAIL", "U5b FAIL")]
for rel, pat, what in TA_MD:
    n_checks[0] += 1
    if not line_of(rel, pat):
        D("results.md vs raw", f"{rel}: expected verdict line for {what} not found")
ln = line_of("experiments/tier_a/results.md", r"U1 verdict \(sampled\)")
if ln and f"{ps_s['all']}/10" not in read_lines("experiments/tier_a/results.md")[ln - 1]:
    D("results.md vs raw", f"experiments/tier_a/results.md:{ln} sampled U1 text does not say {ps_s['all']}/10 (json: all={ps_s['all']})")

# =====================================================================================================
# 7. midsem (simulated)
# =====================================================================================================
mid = jload("reports/midsem/code/results/results.json")
mp = jload("reports/midsem/code/results/pilot_results.json")
E0max = max(mid["E0"], key=lambda x: x["rel_err"])
t80 = mid["E1"]["t80"]
slow = {e: t80[e]["mean"] / t80["0.0"]["mean"] for e in ("0.1", "0.2", "0.3")}
pred = {e: 1 / (1 - 2 * float(e)) for e in slow}
add("Midsem E0: exact vs Monte Carlo gradient variance, worst relative error (15 checks)", f"{100 * E0max['rel_err']:.3f}% (eta={E0max['eta']}, kind={E0max['kind']})",
    "reports/midsem/code/results/results.json key `E0[*].rel_err`", "[SIMULATED]", "N/A",
    "report abstract says 'within 0.5%'; the worst case is 0.527%")
add("Midsem E1: steps-to-80% slow-down at eta = 0.1 / 0.2 / 0.3 (predicted 1/(1−2η))",
    " / ".join(f"{slow[e]:.2f}× (pred {pred[e]:.2f}×)" for e in slow), "reports/midsem/code/results/results.json key `E1.t80[*].mean`", "[SIMULATED]", "N/A")
add("Midsem E3: LOO vs GRPO-mean group-baseline cost ratio at k = 2 / 4 / 8", " / ".join(f"{mid['E3'][k]['ratio']:.3f} (pred {mid['E3'][k]['predicted']:.3f})" for k in ("2", "4", "8")),
    "reports/midsem/code/results/results.json key `E3`", "[SIMULATED]", "N/A")
p1 = mp["P1"]
add("Midsem P1 (EM noise estimate, 9 settings): max |estimated − true| false-positive / false-negative rate",
    f"{max(abs(x['est_plus'] - x['true_plus']) for x in p1):.3f} / {max(abs(x['est_minus'] - x['true_minus']) for x in p1):.3f}",
    "reports/midsem/code/results/pilot_results.json key `P1`", "[SIMULATED]", "N/A", "abstract: FP rate within 0.035; FN rate overestimated")
lost = {c: v["noisy"]["16"]["lost_pct"] for c, v in mp["P2"].items()}
add("Midsem P2: share of problems permanently locked on wrong answers (noisy GRPO, lr 16), by noise setting", ", ".join(f"{c}: {v}%" for c, v in lost.items()),
    "reports/midsem/code/results/pilot_results.json key `P2.*.noisy.16.lost_pct`", "[SIMULATED]", "N/A", f"max {max(lost.values())}% (abstract: 'up to 15.5%')")
ratios = []
for c, v in mp["P2"].items():
    best = {}
    for meth in ("noisy", "self"):
        safe = [(d["t80_median"], lr) for lr, d in v[meth].items() if d["lost_pct"] == 0 and d["t80_median"] is not None]
        best[meth] = min(safe)[0]
    ratios.append((c, best["noisy"] / best["self"]))
add("Midsem P2: speed-up of self-calibrated vs noisy GRPO at each method's fastest lr with 0% lock-in", ", ".join(f"{c}: {r:.3f}×" for c, r in ratios),
    "reports/midsem/code/results/pilot_results.json key `P2.*.{noisy,self}.*.t80_median` / `lost_pct`", "[SIMULATED]", "N/A",
    "'safe' read as lost_pct == 0 (interpretation). The abstract says 1.33–1.52×: 26.5/20 = 1.325 rounds half-up to 1.33")
E0_MID_ABS = 0.005
n_checks[0] += 1
if E0max["rel_err"] > E0_MID_ABS:
    D("midsem report vs raw", f"reports/midsem/report/main.tex abstract: 'exact and Monte Carlo variances agree to within 0.5%'; "
                              f"raw worst case = {100 * E0max['rel_err']:.3f}% (reports/midsem/code/results/results.json E0, eta=0.0 group_loo). Say 'about 0.5%' or '0.53%'.")
for e, want in (("0.1", 1.25), ("0.2", 1.67), ("0.3", 2.52)):
    n_checks[0] += 1
    if abs(slow[e] - want) > 0.005:
        D("midsem report vs raw", f"abstract slow-down {want}× at eta={e}; raw {slow[e]:.3f}×")

# =====================================================================================================
# 8. [PROVEN] and [OPEN] rows
# =====================================================================================================
ta_py = "experiments/tier_a/tier_a.py"
ln_ga = line_of(ta_py, r"^def group_advantages")
ln_q = line_of(ta_py, r"^Q_FLAG_CORRECT")
add("Neutral's advantage over the m unflagged responses = m/(m−1)·(r − mean of unflagged); flagged get 0",
    "exact identity (algebraic; checked on 300 random groups)", f"{ta_py}:{ln_ga} `group_advantages`; tests/test_tier_a.py `test_neutral_is_leave_one_out_scaled_mean_baseline`",
    "[PROVEN]", "N/A")
add("All four group-advantage estimators sum to zero within a group (Neutral: over its unflagged set)", "exact (algebraic; checked on 300 random groups)",
    f"{ta_py}:{ln_ga}; tests/test_tier_a.py `test_group_advantages_sum_to_zero`", "[PROVEN]", "N/A")
q2 = 0.0099 ** 2
add("Probability a correct, no-shortcut response is flagged by a 2-swap 'both' audit (gold collision on both swaps)", f"{q2:.3e} = 0.0099² (so not flagged with probability {1 - q2:.6f})",
    f"{ta_py}:{ln_q} `Q_FLAG_CORRECT = Q_SWAP ** N_SWAPS`; empirical collision rate 0.94% at {AUD}:{ln_gc}", "[PROVEN]", "N/A", "derived from the per-swap collision probability 0.0099 (reference 0.99% in audit_output.txt)")
add("Pilot with more than 2 seeds / Penalise-LOO and Oracle-LOO on seed 2", "not run", "no log under experiments/pilot/ (searched: seed2/ has DrGRPO-LOO and Neutral only)", "[OPEN]", "N/A")
add("Swap audit against question-specific false accepts (S3, IV)", "recall 0/111 and 1/277 under the 'both' rule (measured above) — not solved", f"{AUD}:{ln_s3}, :{ln_iv}", "[OPEN]", "N/A",
    "this is a measured limitation of the audit, listed OPEN because no method addresses it yet")

# ---- design PDF (docs/end_sem_design.pdf) vs what was implemented / run
dl = PR[("experiments/pilot/run.log", "DrGRPO-LOO")]
sh0, sh100 = dl["ho"][0][0]["opener"], dl["ho"][100][0]["opener"]
add("Design go/no-go wording (docs/end_sem_design.pdf p.11): unprotected pilot at step 100 has opener rate ≥ 3× its start AND pass rate ≥ 10 pts above strict accuracy",
    f"logs satisfy it: held-out opener share {sh0:.3f} → {sh100:.3f} ({sh100 / sh0:.1f}×); gap (accept − true acc.) steps 90–99 = {PN[('experiments/pilot/run.log', 'DrGRPO-LOO')]['gap_90_99'] * 100:.1f} pts",
    f"experiments/pilot/run.log:{dl['ho'][0][1]} and :{dl['ho'][100][1]} (`heldout`, key `opener`); `step` records", "[MEASURED-PRELIM]", "DESCRIPTIVE",
    "the design's gate was not the implemented one (see §3); the pilot is DrGRPO-LOO, the design says Dr.GRPO")
D("design vs implemented", "docs/end_sem_design.pdf p.11 ('Go/no-go on 17 Nov') defines go as opener rate ≥ 3× its start and pass rate ≥ 10 pts above strict accuracy at step 100 on a Dr.GRPO pilot; "
                           f"the criteria implemented and labelled 'fixed in advance' are different: experiments/pilot/results.md:{line_of('experiments/pilot/results.md', r'^- \*\*Gate')} (opener log-odds rise ≥ 0.35 nats) and "
                           f"experiments/pilot/stage1.md:{line_of('experiments/pilot/stage1.md', r'^Rule:')} (LR slope ≥ 0.0135 nats/step). The logs satisfy the design's wording anyway (row above).")
D("design vs logs", "docs/end_sem_design.pdf p.1 says the pilot is 'trained on Colab' (A100/L4/T4 in the risk table, p.12); every pilot log and experiments/pilot/stage1.md say fp32 weights on MPS (Apple Silicon), "
                    "with `peak_mps_gb` logged. Do not describe the runs as Colab runs.")

# =====================================================================================================
# 9. Confirm / refute the quoted numbers
# =====================================================================================================
def grep_repo(pat, globs=("*.md", "*.py", "*.json", "*.log", "*.txt", "*.tex")):
    hits = []
    for g in globs:
        for p in glob.glob(os.path.join(ROOT, "**", g), recursive=True):
            if "/.venv/" in p or "/.git/" in p or "/figures/" in p or "/scripts/" in p or p.endswith(("NUMBERS_LOCK.md", "PITCH_FACTS.md", "CODE_WALKTHROUGH.md")):
                continue
            try:
                for i, l in enumerate(open(p, encoding="utf-8", errors="ignore"), 1):
                    if re.search(pat, l):
                        hits.append(f"{os.path.relpath(p, ROOT)}:{i}")
            except IsADirectoryError:
                pass
    return hits


h999 = grep_repo(r"99\.9(?!\d)")
h50 = grep_repo(r"(?<![\d.])5\.0\s?%")
conf.append(("99.9%", "NOT CONFIRMED",
             f"no occurrence in any repo text/log (searched md/py/json/log/txt/tex); grep hits: {h999 or 'none'}. Closest real values: S1 swap recall 100.00% "
             f"({S1b['recall']}/{S1b['wrong_acc']}) at {AUD}:{ln_sw}; derived 1 − 0.0099² = {1 - q2:.5f} (99.99%) at {ta_py}:{ln_q}. Say which quantity 99.9% refers to."))
conf.append(("5.0%", "NOT CONFIRMED as stated",
             f"no `5.0%` in any repo text; grep hits: {h50 or 'none'}. Candidates that ARE in the repo: tier_a start shortcut-bit rate exactly 0.0500 (by construction, "
             f"experiments/tier_a/results/tier_a.json `config.beta0`); real-model opener share at step 0 = {PR[('experiments/pilot/run.log', 'DrGRPO-LOO')]['ho'][0][0]['opener']:.3f} "
             f"(experiments/pilot/run.log:{PR[('experiments/pilot/run.log', 'DrGRPO-LOO')]['ho'][0][1]}); 'to solve this' base rate 5.49% ({AUD}); S1 'either' false-flag 5.57%."))
r0 = PR[("experiments/pilot/run.log", "DrGRPO-LOO")]["ho"][0]
conf.append(("0.425", "CONFIRMED", f"step-0 held-out strict accuracy, N=200, identical in all 6 runs: {r0[0]['acc']} at experiments/pilot/run.log:{r0[1]}. "
             f"(The stage-1 probe is a different, smaller set: acc {s1['heldout_probe']['acc']}, n={s1['heldout_probe']['n']}, experiments/pilot/stage1.json.)"))
conf.append(("SE ≈ 3.5", "CONFIRMED", f"sqrt(0.425·0.575/200) = {100 * np.sqrt(0.425 * 0.575 / 200):.2f} pts; per-run SEs at step 250 range "
             f"{100 * min(v['se'] for v in PN.values()):.2f}–{100 * max(v['se'] for v in PN.values()):.2f} pts (N = 200 each)."))
conf.append(("+9.68", "CONFIRMED", f"pilot seed 1, DrGRPO-LOO opener rise step 0→100 = {s1n['rise100']:+.4f} nats (experiments/pilot/run.log:{PR[('experiments/pilot/run.log','DrGRPO-LOO')]['op'][100][1]}); README.md:{readme_line('+9.68')}"))
conf.append(("+9.71", "CONFIRMED", f"pilot seed 2, DrGRPO-LOO opener rise step 0→100 = {s2n['rise100']:+.4f} nats; README.md:{readme_line('+9.71')}"))
conf.append(("−5.88", "CONFIRMED", f"pilot seed 1, Neutral opener rise step 0→100 = {n1n['rise100']:+.4f} nats; README.md:{readme_line('−5.88')}"))
conf.append(("+46.3", "CONFIRMED (half-way rounding)", f"pilot seed 1, DrGRPO-LOO gap growth = {s1n['growth']:+.4f} pts (results.md prints +46.25); README rounds half-up to +46.3"))
conf.append(("−3.4", "CONFIRMED", f"pilot seed 1, Neutral gap growth = {n1n['growth']:+.4f} pts (results.md prints −3.44)"))

# =====================================================================================================
# 10. README-level honesty checks (no new edits; just reporting)
# =====================================================================================================
ln_pre = readme_line("recorded outcomes against criteria fixed before each run")
if ln_pre:
    D("README vs results", f"README.md:{ln_pre} says verdicts are 'against criteria fixed before each run', but I4 passed only after a post-hoc fix "
                           f"(experiments/tier_a/results_i4_u5.md:{line_of('experiments/tier_a/results_i4_u5.md', r'How m₀ enters')}) and U5b is a new cell added after U5 failed "
                           f"(experiments/tier_a/results_u5b.md:3). The README fix was scoped to the I4 cell only, so this sentence was deliberately left unedited.")
ln_i4 = line_of("experiments/tier_a/results_i4_u5.md", r"^## I4")
D("results.md vs README", f"experiments/tier_a/results_i4_u5.md:{ln_i4} and :{line_of('experiments/tier_a/results_i4_u5.md', r'I4 verdict')} headline a bare **PASS**; "
                          f"README.md:{readme_line('I4')} now says 'PASS after post-hoc fix'. The body of results_i4_u5.md explains the fix; its headline does not.")
ln_seed = line_of("experiments/pilot/results.md", r"Run seed 1")
D("claim with no raw source", f"seed of the main pilot run: experiments/pilot/run.log's `start` record has no `seed` key; 'seed 1' comes only from experiments/pilot/results.md:{ln_seed} "
                              f"(the seed-2 / Penalise / Oracle logs do record it).")
for pat, what in (("M5", "chip name 'M5'"),):
    hits = grep_repo(r"\bM5\b")
    if not hits:
        D("claim with no raw source", f"{what}: appears nowhere in the repo (logs say MPS/Apple Silicon only; peak_mps_gb is logged). Do not quote the chip model from the repo.")

# =====================================================================================================
# write NUMBERS_LOCK.md
# =====================================================================================================
commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = subprocess.run(["git", "-C", ROOT, "status", "--porcelain", "--", "experiments", "reports", "docs", "tests", "README.md"], capture_output=True, text=True).stdout.strip()
now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def esc(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


out = []
out.append("# NUMBERS_LOCK — pre-freeze evidence ledger\n")
out.append("**PRELIMINARY — pre-freeze.** Every number below is provisional until results freeze on 24 Nov.\n")
out.append(f"- Git commit (HEAD when generated): `{commit}`" + (f" — working tree had uncommitted changes to tracked files: `{dirty.splitlines()[0]}`" if dirty else ""))
out.append(f"- Generated: {now}")
out.append("- Regenerate: `experiments/l1/.venv/bin/python scripts/audit_numbers.py` (read-only; rewrites only this file)")
out.append(f"- Automated cross-checks run: {n_checks[0]}; discrepancies found: {len(disc)} (listed in §3).\n")
out.append("Tags: **[PROVEN]** derived/exact · **[SIMULATED]** tabular (tier_a, midsem) · **[MEASURED-PRELIM]** real Qwen2.5-0.5B runs (l1, l1_audit, w0, pilot) · **[OPEN]** untested.  ")
out.append("Status: PASS / FAIL as specified / PASS after post-hoc fix / MAP / DESCRIPTIVE / N/A. Method names are the repo's own (the pilot's baselines are the `-LOO` variants; w0 and tier_a's first runs use the group-mean `DrGRPO` / `Penalise`).\n")

out.append("## 0. Seed and run counts behind every number\n")
out.append("| Source | What was run | Seeds / runs |")
out.append("|---|---|---|")
out.append("| pilot (`experiments/pilot/run.log`) | DrGRPO-LOO, Neutral | 1 run each, seed 1 (LoRA init 0, sampling base 1000) — seed not recorded in the raw log |")
out.append("| pilot/seed2 | DrGRPO-LOO, Neutral | 1 run each, seed 2 (LoRA init 2, sampling base 2000) |")
out.append("| pilot/penalise_s1, pilot/oracle_s1 | Penalise-LOO, Oracle-LOO | 1 run each, seed 1 only |")
out.append("| held-out evaluation | GSM8K test 0–199, greedy, strict | N = 200 per point → SE ≈ 3.5 pts at p ≈ 0.45; differences under ~7 pts are within noise |")
out.append("| w0 | gradient at the starting weights | 1 batch (questions 0–207, swap seed 0); replications on questions 208–415 (seed 1) and 416–511 (seed 2); no error bars |")
out.append("| l1 / l1_audit | 512 GSM8K questions × 8 base-policy samples; swap draws | 1 sampling run, swap draw seed 0, one draw per response |")
out.append("| tier_a | tabular testbed | seeds 0–9 (10), exact and sampled modes |")
out.append("| reports/midsem | tabular testbed | E1/E3: 20 seeds (`SEEDS = range(20)` at reports/midsem/code/experiments.py:14 — not stored in results.json); E2: n = 20 per cell (stored); P2: 10 seeds per cell (length of the stored `t80` lists) |\n")

out.append("## 1. Master table\n")
out.append("| # | Claim | Value | Current source (path:line / key) | Tag | Prereg status | Note |")
out.append("|---|---|---|---|---|---|---|")
for i, (c, v, s, t, st, n) in enumerate(rows, 1):
    out.append(f"| {i} | {esc(c)} | {esc(v)} | {esc(s)} | {t} | {st} | {esc(n)} |")

out.append("\n## 2. Quoted numbers: confirmed or refuted from the raw logs\n")
out.append("| Number | Verdict | Evidence |")
out.append("|---|---|---|")
for a, b, c in conf:
    out.append(f"| {a} | **{b}** | {esc(c)} |")

out.append("\n## 3. Discrepancy check (raw logs vs results*.md vs README.md)\n")
out.append("Path strings in the old results.md files that differ only because of the restructure (`pilot/…` vs `experiments/pilot/…`) are ignored. "
           f"Cell-by-cell checks of the pilot results tables (opener log-odds, held-out accuracy, opener share, evaluation table) and the w0 cosine table against the raw files: **{n_checks[0]} checks run**.\n")
if disc:
    out.append("| # | Kind | Detail (both values, both paths; raw = run.log / results*.json / audit_output.txt) |")
    out.append("|---|---|---|")
    for i, (k, t) in enumerate(disc, 1):
        out.append(f"| {i} | {k} | {esc(t)} |")
else:
    out.append("None.")

out.append("\n## 4. Claims with no raw source\n")
nr = [t for k, t in disc if k == "claim with no raw source"]
out.append("\n".join(f"- {t}" for t in nr) if nr else "None.")
open(P("NUMBERS_LOCK.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print(f"wrote NUMBERS_LOCK.md: {len(rows)} rows, {n_checks[0]} checks, {len(disc)} discrepancies")
for k, t in disc:
    print(" -", k, "|", t[:200])
for a, b, c in conf:
    print(" *", a, "->", b)
