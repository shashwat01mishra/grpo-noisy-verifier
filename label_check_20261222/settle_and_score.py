"""Record the settled grade, then open the key and apply RULE.md as written. Writes new files only."""
import collections, csv, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments/llm_check_C_seeds"))
import analyze_lockin as A
rd = lambda f: list(csv.DictReader(open(os.path.join(HERE, f))))
with open(os.path.join(HERE, "settled_grades.csv"), "x", newline="") as f:
    csv.writer(f).writerows([["id", "my_original", "ai", "settled", "note"],
                             ["R125", "w", "c", "c", "settled by Shashwat before the key was opened: final answer 100 equals the reference; original w was a slip"]])
mine = {r["id"]: r["grade"] for r in rd("my_grades.csv")}; ai = {r["id"]: r["grade"] for r in rd("ai_grades_do_not_open.csv")}
settled = {r["id"]: r["settled"] for r in rd("settled_grades.csv")}
print("agreement (original grades):", sum(mine[i] == ai[i] for i in mine), "of", len(mine))
key = rd("KEY_do_not_open.csv"); final = {**ai, **settled}
locks = collections.Counter(p["q"] for s in A.STUDY_SEEDS for p in A.load_seed(s) if p["late"] >= A.LOCK)
out = []
for q in sorted({int(k["qid"]) for k in key}):
    W = [k for k in key if int(k["qid"]) == q and k["parser_label"] == "W"]; C = [k for k in key if int(k["qid"]) == q and k["parser_label"] == "C"]
    n = len(W); bar = 10 if n == 12 else math.ceil(.8 * n); w = sum(final[k["id"]] == "w" for k in W)
    out.append(dict(question=q, wstar=W[0]["wstar"], wrong=w, total=n, bar=bar, genuine=w >= bar, locks=locks[q],
                    controls_correct=sum(final[k["id"]] == "c" for k in C), controls=len(C), from_locked_seeds=sum(k["locked_seed"] == "True" for k in W)))
    print(out[-1])
print("locks total", sum(locks.values()), "| on genuine", sum(o["locks"] for o in out if o["genuine"]))
with open(os.path.join(HERE, "question_verdicts.csv"), "x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
