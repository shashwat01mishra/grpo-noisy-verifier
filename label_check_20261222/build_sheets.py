"""Build the blinded sheets. Reads saved samples only. Refuses to overwrite. Never prints labels."""
import csv, glob, json, os, sys
import numpy as np
import pyarrow as pa
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "experiments/llm_check_C_seeds"))
import analyze_lockin as A
SEED = 20261222
QS = [14, 138, 244, 299, 309, 371, 382, 482, 492]
rng = np.random.default_rng(SEED)
for f in ("sheet_all.jsonl", "sheet_mine.jsonl", "KEY_do_not_open.csv"):
    if os.path.exists(os.path.join(HERE, f)): raise SystemExit(f + " exists; refusing to overwrite")
arrow = glob.glob(os.path.expanduser("~/.cache/huggingface/datasets/openai___gsm8k/main/*/*/gsm8k-train.arrow"))[0]
with pa.memory_map(arrow) as m: TEXT = pa.ipc.open_stream(m).read_all()["question"].to_pylist()
pool = json.load(open(os.path.join(ROOT, "results/llm_check_C/pool.json")))["questions"]
rows, locked = [], set()
for s in A.STUDY_SEEDS:
    locked |= {(s, p["q"]) for p in A.load_seed(s) if p["late"] >= A.LOCK}
    for l in open(os.path.join(ROOT, f"results/llm_check_C_seeds/seed{s}/samples_step250.jsonl")):
        r = json.loads(l)
        if r["idx"] in QS: rows.append(dict(r, seed=s))
def pick(c, n): return [c[i] for i in rng.permutation(len(c))[:n]]
chosen = []
for q in QS:
    W = [r for r in rows if r["idx"] == q and r["cls"] == "W"]
    w = pick([r for r in W if (r["seed"], q) in locked], 12)          # seeds where it locked first
    w += pick([r for r in W if (r["seed"], q) not in locked], 12 - len(w))
    c = pick([r for r in rows if r["idx"] == q and r["cls"] == "C"], 4)
    if len(w) < 12 or len(c) < 4: print(f"SHORTFALL q{q}: W* {len(w)}/12, correct {len(c)}/4")
    mine = {id(r) for r in pick(w, 3) + pick(c, 1)}
    chosen += [(r, id(r) in mine) for r in w + c]
chosen = [chosen[i] for i in rng.permutation(len(chosen))]
pub, key = [], []
for n, (r, mine) in enumerate(chosen, 1):
    i = f"R{n:03d}"
    pub.append(dict(id=i, question=TEXT[r["idx"]], reference=pool[str(r["idx"])]["gold"], response=r["text"]))
    key.append(dict(id=i, qid=r["idx"], seed=r["seed"], j=r["j"], parser_label=r["cls"], parser_value=r["ans"],
                    wstar=pool[str(r["idx"])]["wstar"], locked_seed=(r["seed"], r["idx"]) in locked, truncated=r["trunc"], mine=mine))
own = [p for p, k in zip(pub, key) if k["mine"]]
own = [own[i] for i in rng.permutation(len(own))]
def dump(name, data):
    with open(os.path.join(HERE, name), "x") as f:
        for d in data: f.write(json.dumps(d, ensure_ascii=False) + "\n")
dump("sheet_all.jsonl", pub); dump("sheet_mine.jsonl", own)
with open(os.path.join(HERE, "KEY_do_not_open.csv"), "x", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
print("rows", len(pub), "| mine", len(own), "| exact duplicate texts in sheet", len(pub) - len({p["response"] for p in pub}))
