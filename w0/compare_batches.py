"""Append a three-batch comparison table to w0/results_rep2.md.

Reads results.json (batch 1: q 0-207, seed 0), results_rep.json (batch 2: q 208-415, seed 1)
and results_rep2.json (batch 3: q 416-511, seed 2), all written by grad_measure*.py.
Note: d differs per batch (computed from that batch's own prompts), so <d, .> is batch-specific.
Since dot products are linear, <d, g_M - g_Oracle> = <d, g_M> - <d, g_Oracle> exactly.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
BATCHES = [("1", "q 0–207, seed 0", "results.json"),
           ("2", "q 208–415, seed 1", "results_rep.json"),
           ("3", "q 416–511, seed 2", "results_rep2.json")]

rows = []
for name, desc, fn in BATCHES:
    R = json.load(open(os.path.join(HERE, fn)))
    p = R["push"]
    k = R["k"]
    dg = {m: p[m] - p["Oracle"] for m in ("DrGRPO", "Neutral", "Penalise")}
    ratio = p["DrFlag"] / dg["DrGRPO"]
    rows.append((name, desc, k, dg, p["DrFlag"], ratio, R["norms"]["d"]))


def f(x):
    return f"{x:+,.0f}"


L = ["", "## Three-batch comparison (added by `w0/compare_batches.py`)", "",
     "<d, g_M − g_Oracle> = <d, g_M> − <d, g_Oracle> (exact by linearity). d is each batch's own opener direction "
     "(batches 1–2: first 128 prompts of the batch; batch 3: all 96). g_M is averaged over that batch's k groups.", "",
     "| Batch | Questions, flag seed | k | ⟨d, g_DrGRPO − g_Oracle⟩ | ⟨d, g_Neutral − g_Oracle⟩ | ⟨d, g_Penalise − g_Oracle⟩ | ⟨d, g_DrFlag⟩ | ⟨d, g_DrFlag⟩ / ⟨d, g_DrGRPO − g_Oracle⟩ | ‖d‖ |",
     "|---|---|---|---|---|---|---|---|---|"]
for name, desc, k, dg, df, ratio, nd in rows:
    L.append(f"| {name} | {desc} | {k} | {f(dg['DrGRPO'])} | {f(dg['Neutral'])} | {f(dg['Penalise'])} | {f(df)} | {ratio:.4f} | {nd:.2f} |")
L.append("")
with open(os.path.join(HERE, "results_rep2.md"), "a") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))
