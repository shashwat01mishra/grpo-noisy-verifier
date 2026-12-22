import collections, json, os
from conclusion_parser import classify
from data_io import *
T = gsm("train"); g = {r["id"]: r["grade"] for r in rd("ai_grades_do_not_open.csv")}; g.update({r["id"]: r["settled"] for r in rd("settled_grades.csv")})
key = {k["id"]: k for k in rd("KEY_do_not_open.csv")}; bad = []; tab = collections.Counter()
for r in map(json.loads, open(os.path.join(HERE, "sheet_all.jsonl"))):
    k = key[r["id"]]; c, v, how = classify(r["response"], r["question"], r["reference"], k["wstar"], k["truncated"] == "True")
    tab[g[r["id"]], c] += 1
    if {"CORRECT": "c", "UNCLEAR": "u"}.get(c, "w") != g[r["id"]]: bad.append((r["id"], k["qid"], "grade", g[r["id"]], "parser", c, str(v), how, r["response"][-160:]))
print(dict(tab), "| agree", 140 - len(bad), "of 140")
for b in bad: print(b)
for x in ("12.00 is", "12", "1,000"): pass
assert classify("so \\boxed{12.00}", "", "12")[0] == "CORRECT" and classify("It is 1,000.", "", "1000")[0] == "CORRECT"
