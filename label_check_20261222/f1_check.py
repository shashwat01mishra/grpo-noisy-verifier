"""F1 re-scored with the conclusion parser from the saved responses. Also reproduces the published numbers."""
import collections, csv, json, math, os
from conclusion_parser import classify, value
from data_io import *
D = os.path.join(ROOT, "results/f1_reeval/data"); T = gsm("test")
meta = {}
for ph, f in (("gate", "f1_gate_per_question.csv"), ("eval", "f1_per_question.csv")):
    for r in csv.DictReader(open(os.path.join(D, f))): meta[ph, r["model"], int(r["seed"]), int(r["question"])] = r
old, new, unc, how, rows, seen = {}, {}, collections.Counter(), collections.Counter(), [], set()
for r in map(json.loads, open(os.path.join(D, "f1_responses.jsonl"))):
    ph = "gate" if r["phase"] == "gate" else "eval"; k = (ph, r["model"], r["seed"], r["question"]); m = meta[k]
    assert k not in seen; seen.add(k)
    c, v, h = classify(r["text"], T[r["question"]], m["gold"], None, m["truncated"] == "1")
    old[k], new[k] = int(m["correct"]), int(c == "CORRECT"); unc[k[:3]] += c == "UNCLEAR"; how[h] += 1
    rows.append(dict(phase=ph, model=r["model"], seed=r["seed"], question=r["question"], gold=m["gold"], old=old[k], new=new[k], label=c, value="" if v is None else str(v), how=h))
assert seen == set(meta)
def mc(b, c):
    n = b + c; return min(1, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1
def cmp(d, ph, a, x, s):
    q = [k[3] for k in d if k[:3] == (ph, a, s)]; n = len(q)
    b = sum(d[ph, a, s, i] > d[ph, x, s, i] for i in q); c = sum(d[ph, a, s, i] < d[ph, x, s, i] for i in q); e = (b - c) / n; w = 1.96 * math.sqrt(((b + c) / n - e * e) / n)
    return dict(b=b, c=c, diff=100 * e, lo=100 * (e - w), hi=100 * (e + w), p=mc(b, c))
if __name__ == "__main__":
    for ph in ("gate", "eval"):
        for k in sorted({k[:3] for k in old if k[0] == ph}):
            o = [old[j] for j in old if j[:3] == k]; w = [new[j] for j in new if j[:3] == k]
            print(k, f"n {len(o)} old {sum(o)} ({100*sum(o)/len(o):.1f}%) new {sum(w)} ({100*sum(w)/len(w):.1f}%) unclear {unc[k]} | old wrong->right {sum(a<b for a,b in zip(o,w))} right->wrong {sum(a>b for a,b in zip(o,w))}")
    for x, s in (("DrGRPO-LOO", 1), ("DrGRPO-LOO", 2), ("Oracle-LOO", 1), ("Penalise-LOO", 1)):
        for n, d in (("old", old), ("new", new)):
            print(f"Neutral-{x} s{s} {n}", {k: (round(v, 2) if k != "p" else f"{v:.3g}") for k, v in cmp(d, "eval", "Neutral", x, s).items()})
    print(how)
    with open(os.path.join(HERE, "f1_rescored.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
