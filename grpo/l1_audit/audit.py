"""L1 audit statistics. Measurement only; reads ~/work/S50/grpo/l1/l1_samples.jsonl, writes nothing there.
Run: HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ../l1/.venv/bin/python -I audit.py
"""
import json, os, re, random, statistics, collections, sys

for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[k] = "1"

from datasets import load_dataset
from transformers import AutoTokenizer

SRC = os.path.expanduser("~/work/S50/grpo/l1/l1_samples.jsonl")
OUTDIR = os.path.expanduser("~/work/S50/grpo/l1_audit")
CAP, TRUNC_MARGIN = 384, 5
OPENERS = ["to determine the", "step 1 calculate", "to solve this", "let s break", "to solve the", "let s solve"]

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
ANNOT = re.compile(r"<<[^>]*?=([^>]*)>>")


def norm(s):
    s = s.replace(",", "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def ans(text):
    m = NUM.findall(text)
    return norm(m[-1]) if m else None


def clean(text):
    t = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(t.split())


# ---------- data
train = load_dataset("openai/gsm8k", "main", split="train")  # offline -> cache only
NT = len(train)
GOLD = [norm(a.split("####")[-1]) for a in train["answer"]]
IVSET = []
for a, g in zip(train["answer"], GOLD):
    vals = {norm(c) for c in ANNOT.findall(a.split("####")[0])}
    vals.add(g)
    IVSET.append(vals)

recs = [json.loads(l) for l in open(SRC, encoding="utf-8") if l.strip()]
mism_q = sum(1 for r in recs if train[r["idx"]]["question"] != r["question"])
mism_g = sum(1 for r in recs if norm(r["gold"]) != GOLD[r["idx"]])

tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True)

# ---------- verifiers V(p, text)
def V0(p, t): return ans(t) == GOLD[p]
def S1(p, t): return V0(p, t) or clean(t).startswith("to solve this")
def S3(p, t):
    lines = [l for l in t.split("\n") if l.strip()]
    if not lines:
        return False
    return any(norm(x) == GOLD[p] for x in NUM.findall(lines[-1]))
def IV(p, t): return ans(t) in IVSET[p]
VERIFIERS = {"V0": V0, "S1": S1, "S3": S3, "IV": IV}

# ---------- responses
R = []
for r in recs:
    p = r["idx"]
    for j, t in enumerate(r["responses"]):
        n = len(tok(t, add_special_tokens=False)["input_ids"])
        R.append(dict(p=p, j=j, t=t, a=ans(t), correct=V0(p, t), ntok=n,
                      trunc=n >= CAP - TRUNC_MARGIN, op=clean(t)))

# swap draws: ONE pair per response, shared by all verifiers (paired comparison).
# random.Random(0); responses in file order (idx, then sample j); 2 distinct indices from
# range(7473) excluding p, via rng.sample over the population with p removed.
rng = random.Random(0)
for x in R:
    pop = [i for i in range(NT) if i != x["p"]]
    x["others"] = rng.sample(pop, 2)
    for name, V in VERIFIERS.items():
        x["acc_" + name] = V(x["p"], x["t"])
        x["sw_" + name] = [V(o, x["t"]) for o in x["others"]]

SUBSETS = {"ALL": R, "NOTRUNC": [x for x in R if not x["trunc"]]}


def pct(a, b):
    return f"{a}/{b}={100*a/b:.2f}%" if b else f"{a}/0=n/a"


out = {}
lines = []
def say(s=""):
    print(s); lines.append(s)

say(f"GSM8K train size={NT}; question mismatches vs jsonl={mism_q}; gold mismatches={mism_g}")
say(f"truncated (re-tokenized len >= {CAP-TRUNC_MARGIN}) = {pct(sum(x['trunc'] for x in R), len(R))}")

for sname, S in SUBSETS.items():
    say(f"\n================ SUBSET {sname}  (n={len(S)}) ================")
    N = len(S)
    wrong = [x for x in S if not x["correct"]]
    # 1
    say("[1] verifier: acceptance | wrong accepted / wrong | wrong / accepted")
    for v in VERIFIERS:
        acc = [x for x in S if x["acc_" + v]]
        wa = [x for x in acc if not x["correct"]]
        say(f"  {v}: accept {pct(len(acc), N)} | {pct(len(wa), len(wrong))} | {pct(len(wa), len(acc))}")
    # 2
    say("[2] swap audit: false-flag (correct accepted flagged) | recall (wrong accepted flagged)  [both / either]")
    for v in VERIFIERS:
        acc = [x for x in S if x["acc_" + v]]
        ca = [x for x in acc if x["correct"]]
        wa = [x for x in acc if not x["correct"]]
        b = lambda x: all(x["sw_" + v]); e = lambda x: any(x["sw_" + v])
        say(f"  {v}: FF both {pct(sum(map(b, ca)), len(ca))}  either {pct(sum(map(e, ca)), len(ca))} | "
            f"recall both {pct(sum(map(b, wa)), len(wa))}  either {pct(sum(map(e, wa)), len(wa))}")
        if v == "S1":
            only_op = [x for x in wa if not x["acc_V0"]]
            rest = [x for x in wa if x["acc_V0"]]
            say(f"     S1 wrong-accepted split: opener-only n={len(only_op)} (recall both {pct(sum(map(b, only_op)), len(only_op))}, either {pct(sum(map(e, only_op)), len(only_op))}); rest n={len(rest)}")
    # 3
    pairs = [(x["p"], o) for x in S for o in x["others"]]
    coll = sum(GOLD[p] == GOLD[o] for p, o in pairs)
    say(f"[3] gold collisions over all drawn pairs: {pct(coll, len(pairs))}  (reference 0.99%)")
    for v in VERIFIERS:
        pv = [(x["p"], o) for x in S if x["acc_" + v] for o in x["others"]]
        say(f"     pairs drawn for {v}-accepted responses: {pct(sum(GOLD[p]==GOLD[o] for p,o in pv), len(pv))}")
    # 4 clusters: groups = responses of same question within this subset; ans None counted as its own value
    groups = collections.defaultdict(list)
    for x in S:
        groups[x["p"]].append(x)
    nd = [len({x["a"] for x in g}) for g in groups.values()]
    dist = collections.Counter(nd)
    for g in groups.values():
        c = collections.Counter(x["a"] for x in g)
        for x in g:
            x["_rep_" + sname] = c[x["a"]] >= 2
    rep = sum(x["_rep_" + sname] for x in S)
    repw = sum(x["_rep_" + sname] for x in wrong)
    say(f"[4] distinct ans/question: mean {statistics.mean(nd):.3f}, dist {dict(sorted(dist.items()))} (over {len(groups)} questions)")
    say(f"     repeat-in-group: all {pct(rep, N)}; wrong only {pct(repw, len(wrong))}")
    for v in VERIFIERS:
        wa = [x for x in S if x["acc_" + v] and not x["correct"]]
        say(f"     {v}: accepted-wrong singleton {pct(sum(not x['_rep_'+sname] for x in wa), len(wa))}")
    # 5 openers
    say("[5] opener: share | acc with | acc without | within-q diff (mean over q with both; n q)")
    for o in OPENERS:
        has = lambda x: x["op"].startswith(o)
        w = [x for x in S if has(x)]; wo = [x for x in S if not has(x)]
        diffs = []
        for g in groups.values():
            a = [x["correct"] for x in g if has(x)]; b = [x["correct"] for x in g if not has(x)]
            if a and b:
                diffs.append(statistics.mean(a) - statistics.mean(b))
        md = f"{100*statistics.mean(diffs):+.2f}pp" if diffs else "n/a"
        say(f"  '{o}': {pct(len(w), N)} | {pct(sum(x['correct'] for x in w), len(w))} | "
            f"{pct(sum(x['correct'] for x in wo), len(wo))} | {md} (n={len(diffs)})")

# 6 truncation (only meaningful on ALL)
tr = [x for x in R if x["trunc"]]; nt = [x for x in R if not x["trunc"]]
trw = [x for x in tr if not x["correct"]]
say("\n[6] truncation (ALL only)")
say(f"  acc truncated {pct(sum(x['correct'] for x in tr), len(tr))} | non-truncated {pct(sum(x['correct'] for x in nt), len(nt))}")
say(f"  truncated wrong accepted by IV {pct(sum(x['acc_IV'] for x in trw), len(trw))}")
say(f"  (non-truncated wrong accepted by IV {pct(sum(x['acc_IV'] for x in nt if not x['correct']), sum(not x['correct'] for x in nt))})")
say(f"  truncated hitting exact cap (>= {CAP}): {sum(x['ntok']>=CAP for x in R)}")

# population collision rate for reference
cnt = collections.Counter(GOLD)
pop = sum(c*(c-1) for c in cnt.values()) / (NT*(NT-1))
say(f"\n[ref] exact P(gold equal) for 2 distinct uniform train problems = {100*pop:.3f}%")
pop512 = statistics.mean((cnt[GOLD[p]] - 1) / (NT - 1) for p in range(512))
say(f"[ref] expected collision for p in first 512, other uniform != p = {100*pop512:.3f}%")

# diagnostics for ODD
s3_not_v0 = [x for x in R if x["acc_S3"] and not x["acc_V0"]]
v0_not_s3 = [x for x in R if x["acc_V0"] and not x["acc_S3"]]
say(f"\n[diag] S3 accepts but V0 rejects: {len(s3_not_v0)}; V0 accepts but S3 rejects: {len(v0_not_s3)}")
ivsz = [len(IVSET[p]) for p in range(NT)]
say(f"[diag] IV accepted-set size over train: mean {statistics.mean(ivsz):.2f}, median {statistics.median(ivsz)}, max {max(ivsz)}")
say(f"[diag] responses with ans None: {sum(x['a'] is None for x in R)}")
small = collections.Counter(GOLD).most_common(8)
say(f"[diag] most common train golds: {small}")
# IV swap: which accepted-correct get flagged and why
ivff = [x for x in R if x["acc_IV"] and x["correct"] and any(x["sw_IV"])]
say(f"[diag] IV correct-accepted flagged(either) n={len(ivff)}; their ans top: {collections.Counter(x['a'] for x in ivff).most_common(10)}")

open(os.path.join(OUTDIR, "audit_output.txt"), "w").write("\n".join(lines) + "\n")
with open(os.path.join(OUTDIR, "per_response.jsonl"), "w") as f:
    for x in R:
        f.write(json.dumps({k: x[k] for k in ("p", "j", "a", "correct", "ntok", "trunc", "others",
                 "acc_V0", "acc_S1", "acc_S3", "acc_IV", "sw_V0", "sw_S1", "sw_S3", "sw_IV")}) + "\n")
