"""Read-only loaders shared by the label-check scripts."""
import csv, glob, json, os
import numpy as np
import pyarrow as pa
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
def gsm(split):
    f = glob.glob(os.path.expanduser(f"~/.cache/huggingface/datasets/openai___gsm8k/main/*/*/gsm8k-{split}.arrow"))[0]
    with pa.memory_map(f) as m: return pa.ipc.open_stream(m).read_all()["question"].to_pylist()
POOL = json.load(open(os.path.join(ROOT, "results/llm_check_C/pool.json")))
def rd(f): return list(csv.DictReader(open(os.path.join(HERE, f))))
def seed_dir(s): return os.path.join(ROOT, {101: "results/exploratory_k2gate/seed101", 102: "results/exploratory_k2question/seed102", 201: "results/exploratory_vp/seed201", 202: "results/exploratory_vp/seed202", 1: "results/llm_check_C/runC"}.get(s, f"results/llm_check_C_seeds/seed{s}"))
def samples(s, step): return [json.loads(l) for l in open(os.path.join(seed_dir(s), f"samples_step{step}.jsonl"))]
def rank(a):
    a = np.asarray(a, float); u, inv, c = np.unique(a, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[inv]
def rho(a, b):
    a, b = rank(a), rank(b); return np.corrcoef(a, b)[0, 1] if a.std() and b.std() else np.nan
