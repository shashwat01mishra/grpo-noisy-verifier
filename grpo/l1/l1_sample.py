# l1_sample.py  —  L1: sample K responses per GSM8K problem from the untrained policy and save them.
#
# What it gives you on Tuesday:
#   - the base rate of every candidate opener (how often responses start with a given phrase)
#   - real responses for the audit statistics (false-flag rate, cluster repeats)
#
# Safe to stop with Ctrl-C and rerun: it skips problems already in the output file.
# Run:  caffeinate -i python3 l1_sample.py      (keeps the Mac awake; lid open, plugged in)

import json, os, time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
N_PROBLEMS = 512   # first 512 GSM8K train problems; your 128-question training pool can be the first 128
K = 8              # responses per problem = your GRPO group size
MAX_NEW = 384      # same cap as training
OUT = "l1_samples.jsonl"

# IMPORTANT: use the SAME prompt and the SAME sampling settings when you train.
# Opener base rates depend on both. Qwen's built-in defaults (temperature 0.7, top_k 20,
# top_p 0.8, repetition penalty 1.05) would give different rates, so they are overridden below.
SYSTEM = "Solve the math problem step by step. End with the final numeric answer."
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.bfloat16  # if MPS complains about bfloat16, change this to torch.float32
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=dtype).to(device).eval()
torch.manual_seed(0)

ds = load_dataset("openai/gsm8k", "main", split="train").select(range(N_PROBLEMS))

done = set()
if os.path.exists(OUT):
    with open(OUT) as f:
        done = {json.loads(line)["idx"] for line in f if line.strip()}

start = time.time()
with open(OUT, "a") as f:
    for idx, ex in enumerate(ds):
        if idx in done:
            continue
        t0 = time.time()
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": ex["question"]}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=False).to(device)
        with torch.no_grad():
            out = model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=MAX_NEW,
                num_return_sequences=K,          # the K samples are generated as one batch
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                **SAMPLING,
            )
        responses = [tok.decode(o[ids.shape[1]:], skip_special_tokens=True) for o in out]
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        f.write(json.dumps({"idx": idx, "question": ex["question"], "gold": gold,
                            "responses": responses}) + "\n")
        f.flush()  # each problem is on disk as soon as it finishes
        n_done = idx + 1
        print(f"{n_done}/{N_PROBLEMS}  {time.time() - t0:.1f}s this problem  "
              f"{(time.time() - start) / 60:.1f} min total", flush=True)
