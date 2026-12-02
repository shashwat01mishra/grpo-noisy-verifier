"""
LLM-scale check of F1, step (a): inventory of what the existing L1 / L1_audit / pilot runs logged. Reads files only;
no model is loaded and nothing is sampled or trained. Writes results/llm_check/inventory.json.
Run from the repo root:  experiments/l1/.venv/bin/python experiments/llm_check/inventory.py
"""
import collections
import json
import os
import re

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
EXP = os.path.join(ROOT, "experiments")
OUT = os.path.join(ROOT, "results", "llm_check")
OPENER = "to solve this"                      # experiments/pilot/core.py OPENER (the S1 trigger)


def clean(text):                              # = experiments/pilot/core.py clean()
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


def jl(path):
    with open(os.path.join(EXP, path)) as f:
        return [json.loads(l) for l in f if l.strip()]


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def main():
    out = {}
    # ---- L1: initial-policy samples
    l1 = jl("l1/l1_samples.jsonl")
    out["l1"] = dict(file="experiments/l1/l1_samples.jsonl", n_questions=len(l1), fields=sorted(l1[0].keys()),
                     responses_per_question=sorted({len(r["responses"]) for r in l1}),
                     idx_min=min(r["idx"] for r in l1), idx_max=max(r["idx"] for r in l1),
                     note="GSM8K train idx; base model (Qwen2.5-0.5B-Instruct, bfloat16), no training")
    # ---- L1 audit: per-response verdicts on the same samples
    pr = jl("l1_audit/per_response.jsonl")
    out["l1_audit"] = dict(file="experiments/l1_audit/per_response.jsonl", n_records=len(pr), fields=sorted(pr[0].keys()))
    correct = {(r["p"], r["j"]): bool(r["correct"]) for r in pr}
    per_q = []
    for qi, rec in enumerate(l1):
        c = o = ow = both = 0
        for j, t in enumerate(rec["responses"]):
            op = clean(t).startswith(OPENER)
            ok = correct[(qi, j)]
            c += ok; o += op; ow += op and not ok; both += op and ok
        per_q.append(dict(correct=c, opener=o, opener_wrong=ow, opener_and_correct=both, k=len(rec["responses"])))
    out["l1_start_counts"] = dict(
        source="l1_samples.jsonl texts (opener = clean(text).startswith('to solve this')) + per_response.jsonl 'correct'",
        n_questions=len(per_q),
        responses=sum(q["k"] for q in per_q),
        responses_opener=sum(q["opener"] for q in per_q),
        responses_opener_and_correct=sum(q["opener_and_correct"] for q in per_q),
        q_with_correct=sum(q["correct"] > 0 for q in per_q),
        q_with_opener=sum(q["opener"] > 0 for q in per_q),
        q_with_opener_wrong=sum(q["opener_wrong"] > 0 for q in per_q),
        q_with_both_correct_and_opener=sum(q["correct"] > 0 and q["opener"] > 0 for q in per_q),
        q_without_opener=sum(q["opener"] == 0 for q in per_q),
        q_with_neither_correct_nor_opener=sum(q["correct"] == 0 and q["opener"] == 0 for q in per_q))
    # ---- pilot run logs
    logs = {}
    for path in ("pilot/run.log", "pilot/seed2/run.log", "pilot/penalise_s1/run.log", "pilot/oracle_s1/run.log"):
        recs = jl(path)
        kinds = collections.Counter(r["kind"] for r in recs)
        fields = {k: sorted(next(r for r in recs if r["kind"] == k).keys()) for k in kinds}
        steps = [r for r in recs if r["kind"] == "step"]
        prompt_counts = collections.Counter((r["method"], p) for r in steps for p in r["prompts"])
        logs[path] = dict(kinds=dict(kinds), fields=fields, methods=sorted({r["method"] for r in steps}),
                          distinct_prompts_per_method={m: len({q for (mm, q) in prompt_counts if mm == m}) for m in sorted({m for (m, _) in prompt_counts})},
                          steps_per_method=dict(sorted(collections.Counter(r["method"] for r in steps).items())),
                          max_times_a_prompt_is_drawn_per_method=max(prompt_counts.values()),
                          median_t_gen_s=median([r["t_gen"] for r in steps]), median_step_s=median([r["seconds"] for r in steps]),
                          responses_per_t_gen=len(steps[0]["prompts"]) * 8)
    out["pilot_logs"] = logs
    # ---- pilot constants (parsed from source, not imported: core.py loads the model at import)
    src = open(os.path.join(EXP, "pilot", "core.py")).read()
    tr = [int(x) for x in re.search(r"^TRAIN_RANGE = \((\d+), (\d+)\)", src, re.M).groups()]
    out["pilot_constants"] = dict(source="experiments/pilot/core.py", TRAIN_RANGE=tr,
                                  l1_questions_in_train_range=sum(tr[0] <= r["idx"] < tr[1] for r in l1))
    with open(os.path.join(EXP, "pilot", "stage1.json")) as f:
        out["pilot_stage1"] = dict(file="experiments/pilot/stage1.json", top_level_keys=sorted(json.load(f).keys()),
                                   note="smoke/calibration step records and a held-out probe: aggregates, as in run.log")
    import torch                                # reading a saved tensor file only; no model is built
    init = {}
    for path in ("pilot/lora_init.pt", "pilot/seed2/lora_init.pt"):
        sd = torch.load(os.path.join(EXP, path), map_location="cpu")
        b = [k for k in sd if "lora_B" in k]
        init[path] = dict(n_lora_B=len(b), max_abs_lora_B=max(float(sd[k].abs().max()) for k in b))
    out["pilot_lora_init"] = init
    out["pilot_checkpoints"] = sorted(os.path.relpath(os.path.join(d, f), EXP)
                                      for d, _, fs in os.walk(os.path.join(EXP, "pilot")) for f in fs if f.endswith(".pt"))
    # ---- what is missing, and the cost of producing it (M5 timings from the DrGRPO-LOO seed-1 log)
    lg = logs["pilot/run.log"]
    per_resp = lg["median_t_gen_s"] / lg["responses_per_t_gen"]
    out["estimates"] = dict(                     # derived from the M5 log; question counts / G below are proposals, not results
        basis="median t_gen and median step seconds in experiments/pilot/run.log (M5, MPS, float32, LoRA attached)",
        seconds_per_response=per_resp,
        sample_final_512q_x8_s=512 * 8 * per_resp,
        sample_final_200q_x8_s=200 * 8 * per_resp,
        train_250_steps_s=250 * lg["median_step_s"],
        option_b_visits_per_question=250 * 8 / 32,      # proposed design: 250 steps x 8 prompts per step / 32-question pool
        sample_32q_x32_s=32 * 32 * per_resp,
        colab_t4="not measured in this repo")
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "inventory.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_readme(out)
    print(json.dumps({k: out[k] for k in ("l1_start_counts", "estimates")}, indent=1))
    for p, d in logs.items():
        print(p, d["kinds"], "distinct prompts", d["distinct_prompts_per_method"], "max draws", d["max_times_a_prompt_is_drawn_per_method"])


def write_readme(o):
    l1, a, sc, e = o["l1"], o["l1_audit"], o["l1_start_counts"], o["estimates"]
    lg = o["pilot_logs"]
    mins = lambda x: f"{x / 60:.0f} min"
    L = ["# LLM-scale check of F1: data inventory", "",
         "Generated by `experiments/llm_check/inventory.py` from existing files only (no model loaded, nothing sampled or trained). "
         "Every number below comes from `results/llm_check/inventory.json` (key in brackets) unless a source line is named.", "",
         "## Answer: the needed data does not exist", "",
         "Step (b) needs, per question, the initial policy's distribution over {correct, trigger} and the final policy's. The initial side "
         f"exists only for L1's questions; the final side exists for none. L1's questions (GSM8K train idx {l1['idx_min']}–{l1['idx_max']}) "
         f"lie outside the pilot's training range, idx {o['pilot_constants']['TRAIN_RANGE'][0]}–{o['pilot_constants']['TRAIN_RANGE'][1] - 1} ("
         f"{o['pilot_constants']['l1_questions_in_train_range']} of {l1['n_questions']} inside it, [`pilot_constants`]), the pilot logs "
         "batch aggregates only, and the pilot never revisits a training question. So no question has both a start and a final "
         "distribution, and step (b) was not run.", "",
         "## What each run logged", "",
         "| source | what is in it | per-question initial samples? | per-question final samples? |", "|---|---|---|---|",
         f"| `{l1['file']}` | {l1['n_questions']} questions (GSM8K train idx {l1['idx_min']}–{l1['idx_max']}), {l1['responses_per_question']} "
         f"responses each, fields {l1['fields']} [`l1`]; base model, untrained | yes | no (no training) |",
         f"| `{a['file']}` | {a['n_records']} records, one per L1 response, fields {a['fields']} [`l1_audit`] | yes (verdicts on L1) | no |"]
    for path, d in lg.items():
        L.append(f"| `experiments/{path}` | records by kind {d['kinds']}; `step` fields {d['fields']['step']}; `heldout` fields "
                 f"{d['fields']['heldout']}; `opener` fields {d['fields']['opener']} [`pilot_logs`] | no (batch aggregates only) | "
                 "no (held-out accuracy and opener rate are aggregates) |")
    L += [f"| checkpoints | {', '.join('`experiments/' + c + '`' for c in o['pilot_checkpoints'])} [`pilot_checkpoints`] | "
          f"`lora_init.pt` = base model (max |LoRA-B| {o['pilot_lora_init']['pilot/lora_init.pt']['max_abs_lora_B']:g} over "
          f"{o['pilot_lora_init']['pilot/lora_init.pt']['n_lora_B']} LoRA-B tensors, [`pilot_lora_init`]) | weights only, never sampled per question |",
          f"| `{o['pilot_stage1']['file']}` | keys {o['pilot_stage1']['top_level_keys']} [`pilot_stage1`] | no (aggregates) | no |", "",
          "Two further facts decide what a check can mean:", "",
          f"- In every pilot log each training question is drawn at most {lg['pilot/run.log']['max_times_a_prompt_is_drawn_per_method']} "
          f"time per method (distinct prompts per method {lg['pilot/run.log']['distinct_prompts_per_method']}, steps per method "
          f"{lg['pilot/run.log']['steps_per_method']}, [`pilot_logs`]). The tabular F1 has every problem updated on every step; here a "
          "question's final state comes only from shared-parameter changes driven by other questions.",
          "- The trigger is a response style, not an answer: S1 accepts any response whose cleaned text starts with \"to solve this\" "
          "(`experiments/pilot/core.py` `OPENER`, `s1`). It overlaps with correct answers: of the "
          f"{sc['responses_opener']} L1 responses that start with it, {sc['responses_opener_and_correct']} are also correct [`l1_start_counts`]. "
          "\"s_correct / s_trigger\" needs a rule for that overlap (for example trigger = opener and wrong).", "",
          "## Start-side counts already available (L1, base model)", "",
          f"Over {sc['n_questions']} questions × 8 responses [`l1_start_counts`]: questions with at least one correct response "
          f"{sc['q_with_correct']}; with at least one opener response {sc['q_with_opener']} (opener and wrong: {sc['q_with_opener_wrong']}); "
          f"with both {sc['q_with_both_correct_and_opener']}; with neither {sc['q_with_neither_correct_nor_opener']} (these would be excluded). "
          "With 8 samples and add-0.5 smoothing, x = log((n_correct + 0.5) / (n_trigger + 0.5)) takes few distinct values; "
          f"{sc['q_without_opener']} of {sc['n_questions']} questions have no opener response at all.", "",
          "The pilot's initial policy is the base model in float32 (`experiments/pilot/core.py` `build_model`); L1 sampled it in bfloat16 "
          "(`experiments/l1/l1_sample.py` `dtype`) with the same system prompt and sampling settings (`core.py` `SYSTEM`, `SAMPLING`: "
          "\"= l1_sample.py\"). L1 is therefore close to, not identical with, the pilot's initial policy.", "",
          "## Cheapest runs that would produce the missing data", "",
          f"Timings from the pilot's own log on the M5 [`estimates`]: {e['seconds_per_response']:.3f} s per sampled response (median t_gen per "
          f"batch of {lg['pilot/run.log']['responses_per_t_gen']} responses), median training step {lg['pilot/run.log']['median_step_s']:.1f} s. "
          f"Colab T4: {e['colab_t4']}; a 1-batch timing run there would be needed before quoting a number.", "",
          "| option | what it runs | model | questions | G (samples per question) | steps | M5 estimate | what it can show |", "|---|---|---|---|---|---|---|---|",
          f"| A, inference only | sample the final DrGRPO-LOO checkpoint (`experiments/pilot/ckpt/DrGRPO-LOO/ckpt.pt`) on L1's questions with "
          "the pilot's prompt and sampling; pair with L1 as the start | Qwen2.5-0.5B-Instruct + LoRA | 512 | 8 | 0 (no training) | "
          f"{mins(e['sample_final_512q_x8_s'])} ({mins(e['sample_final_200q_x8_s'])} for 200 questions) | whether a question's start ratio "
          "predicts what dominates after a trigger learned on other questions; not per-question lock-in |",
          f"| B, matches F1's design | train DrGRPO-LOO under S1 on a fixed pool so each question is revisited (8 prompts per step from a "
          f"32-question pool, {e['option_b_visits_per_question']:g} visits per question on average), sampling the pool before and after | Qwen2.5-0.5B-Instruct + LoRA | 32 | 8 for training; "
          f"32 for start and end | 250 | {mins(e['train_250_steps_s'])} training + {mins(e['sample_32q_x32_s'])} per 32 × 32 sampling pass "
          "| per-question lock-in with repeated updates, as in the tabular testbed |", "",
          "The question counts, G and pool size in this table are proposals (not results); the minutes are those proposals times the M5 "
          "per-response and per-step medians, so they assume the pilot's response lengths. Option A pairs L1 starts with final samples "
          "on questions the policy never trained on, so it measures transfer of a learned trigger, not lock-in; Option B is the "
          "smallest run whose design matches F1. Neither was run."]
    with open(os.path.join(OUT, "README.md"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
