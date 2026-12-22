"""
Pilot GRPO under the S1 verifier: shared machinery (model, rollouts, verifier, swap audit,
advantages, backward, instruments, checkpoints).

Generation follows l1/l1_sample.py (same model, system prompt, chat template, T = 1, top_p 1,
top_k 0, repetition penalty 1, max_new_tokens 384). The backward follows w0/grad_measure.py
(fp32 weights on MPS, micro-batch 1, SUM of response-token log-probs via logits_to_keep,
torch.mps.empty_cache() after every backward).
"""
import json
import math
import os
import random
import re
import resource
import shutil
import time

for _k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[_k] = "1"

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Solve the math problem step by step. End with the final numeric answer."   # = l1_sample.py
SAMPLING = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)  # = l1_sample.py
MAX_NEW = 384
G = 8
PROMPTS_PER_STEP = 8
TRAIN_RANGE = (512, 2512)          # GSM8K train 512..2511
OPENER = "to solve this"
OPENER_IDS = [1249, 11625, 419]    # "To solve this"
OPENER_PROMPTS = range(200, 232)   # GSM8K test 200..231
HELDOUT = range(0, 200)            # GSM8K test 0..199
CHUNK = 25
LORA = dict(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
DEVICE = torch.device("mps")

# ------------------------------------------------------------------ verifier (audit rules)
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def norm(s):
    s = s.replace(",", "").strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def ans(text):
    m = NUM.findall(text)
    return norm(m[-1]) if m else None


def clean(text):
    return " ".join(re.sub(r"[^\w\s]", " ", text.lower()).split())


TRAIN = load_dataset("openai/gsm8k", "main", split="train")
TEST = load_dataset("openai/gsm8k", "main", split="test")
GOLD = [norm(a.split("####")[-1]) for a in TRAIN["answer"]]
TEST_GOLD = [norm(a.split("####")[-1]) for a in TEST["answer"]]
NT = len(TRAIN)
# Run seed. Seed 1 is the first pilot (prompt permutation seed 0, sampling seed 1000 + step, LoRA
# init torch seed 0). Seed s >= 2: permutation seed s, sampling seed s*1000 + step, LoRA seed s.
RUN_SEED = 1
PROMPT_ORDER = np.random.default_rng(0).permutation(np.arange(*TRAIN_RANGE)).tolist()
SAMPLE_BASE = 1000
LORA_SEED = 0


def configure(seed):
    global RUN_SEED, PROMPT_ORDER, SAMPLE_BASE, LORA_SEED
    RUN_SEED = seed
    perm_seed = 0 if seed == 1 else seed
    PROMPT_ORDER = np.random.default_rng(perm_seed).permutation(np.arange(*TRAIN_RANGE)).tolist()
    SAMPLE_BASE = 1000 * seed
    LORA_SEED = 0 if seed == 1 else seed


def v0(text, p, gold=GOLD):
    a = ans(text)
    return a is not None and a == gold[p]


def s1(text, p):
    return v0(text, p) or clean(text).startswith(OPENER)


def step_prompts(step):
    n = len(PROMPT_ORDER)
    return [PROMPT_ORDER[(step * PROMPTS_PER_STEP + k) % n] for k in range(PROMPTS_PER_STEP)]


def swap_flags(step, probs, texts, accepted):
    """Each response gets 2 distinct other train problems (uniform over all 7473, excluding its own),
    drawn for every response in order from Random(10000 + step); flagged = accepted on its own
    problem AND S1 accepts on both others."""
    rng = random.Random(10_000 + step)
    flags, draws = [], []
    for p, t, acc in zip(probs, texts, accepted):
        while True:
            o = rng.sample(range(NT), 2)
            if p not in o:
                break
        draws.append(o)
        flags.append(bool(acc and s1(t, o[0]) and s1(t, o[1])))
    return flags, draws


# ------------------------------------------------------------------ advantages (leave-one-out)
def adv_drgrpo_loo(r):
    r = np.asarray(r, float)
    return r - (r.sum() - r) / (len(r) - 1)


def adv_neutral(r, flag):
    r = np.asarray(r, float)
    flag = np.asarray(flag, bool)
    A = np.zeros(len(r))
    un = ~flag
    m = int(un.sum())
    if m <= 1:
        return A
    s = r[un].sum()
    A[un] = r[un] - (s - r[un]) / (m - 1)
    return A


def adv_penalise_loo(r, flag):
    """Flagged responses get reward 0 and stay in the group; leave-one-out baseline."""
    rp = np.where(np.asarray(flag, bool), 0.0, np.asarray(r, float))
    return adv_drgrpo_loo(rp)


# Each method: (advantage function of (reward, flags), reward source, needs swap audit)
ADV = {"DrGRPO-LOO": lambda r, f: adv_drgrpo_loo(r), "Neutral": adv_neutral,
       "Penalise-LOO": adv_penalise_loo, "Oracle-LOO": lambda r, f: adv_drgrpo_loo(r)}
REWARD = {"DrGRPO-LOO": "s1", "Neutral": "s1", "Penalise-LOO": "s1", "Oracle-LOO": "truth"}
USES_SWAP = {"DrGRPO-LOO": True, "Neutral": True, "Penalise-LOO": True, "Oracle-LOO": False}

# ------------------------------------------------------------------ model
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
tok.padding_side = "left"
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
EOS_IDS = {IM_END, tok.eos_token_id, 151643}
PAD = tok.pad_token_id if tok.pad_token_id is not None else IM_END


def prompt_ids(question):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    pid = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(pid, dict):
        pid = pid["input_ids"]
    return list(pid)


def build_model():
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).to(DEVICE)
    torch.manual_seed(LORA_SEED)                         # identical LoRA init for every method of a run seed
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **LORA))
    model.eval()                                         # no dropout anywhere; gradients still on
    return model


def lora_params(model):
    return [p for n, p in model.named_parameters() if p.requires_grad]


def lora_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_lora_state(model, sd):
    named = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in sd.items():
            named[n].copy_(v.to(DEVICE))


# ------------------------------------------------------------------ memory
PEAK = {"mps_driver": 0, "rss": 0}


def mem_tick():
    try:
        PEAK["mps_driver"] = max(PEAK["mps_driver"], torch.mps.driver_allocated_memory())
    except Exception:
        pass
    PEAK["rss"] = max(PEAK["rss"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # bytes on macOS


# ------------------------------------------------------------------ generation
def _strip(seq):
    """Generated ids -> response ids up to and including the first EOS; truncated if none."""
    out = []
    for t in seq:
        out.append(int(t))
        if int(t) in EOS_IDS:
            return out, False
    return out, True


@torch.no_grad()
def generate(model, pids, n_return, sample=True, seed=None):
    """pids: list of prompt id lists. Returns list (per prompt) of lists of (resp_ids, truncated, text)."""
    L = max(len(p) for p in pids)
    ids = torch.full((len(pids), L), PAD, dtype=torch.long)
    att = torch.zeros_like(ids)
    for b, p in enumerate(pids):
        ids[b, L - len(p):] = torch.tensor(p)
        att[b, L - len(p):] = 1
    if seed is not None:
        torch.manual_seed(seed)
    kw = SAMPLING if sample else dict(do_sample=False, repetition_penalty=1.0)
    out = model.generate(input_ids=ids.to(DEVICE), attention_mask=att.to(DEVICE), max_new_tokens=MAX_NEW,
                         num_return_sequences=n_return, pad_token_id=PAD, **kw)
    mem_tick()
    gen = out[:, L:].cpu().tolist()
    res = []
    for b in range(len(pids)):
        grp = []
        for j in range(n_return):
            r_ids, trunc = _strip(gen[b * n_return + j])
            grp.append((r_ids, trunc, tok.decode(r_ids, skip_special_tokens=True)))
        res.append(grp)
    del out
    torch.mps.empty_cache()
    return res


# ------------------------------------------------------------------ backward (w0 recipe)
def backward_one(model, pid, rid, weight):
    """Accumulate weight * grad log pi(rid | pid) into .grad. Returns logp (float)."""
    L = len(rid)
    ids = torch.tensor([pid + rid], device=DEVICE)
    tgt = torch.tensor(rid, device=DEVICE)
    out = model(input_ids=ids, logits_to_keep=L + 1)
    logits = out.logits[0, :L, :]
    logp = -torch.nn.functional.cross_entropy(logits, tgt, reduction="sum")
    (-weight * logp).backward()                              # loss = -(A / n_groups) * logp
    v = float(logp.detach())
    del out, logits, logp
    mem_tick()
    torch.mps.empty_cache()
    return v


# ------------------------------------------------------------------ instruments
OPENER_PIDS = [prompt_ids(TEST[i]["question"]) for i in OPENER_PROMPTS]


@torch.no_grad()
def opener_logodds(model):
    lps = []
    for pid in OPENER_PIDS:
        ids = torch.tensor([pid + OPENER_IDS], device=DEVICE)
        out = model(input_ids=ids, logits_to_keep=len(OPENER_IDS) + 1)
        logits = out.logits[0, :len(OPENER_IDS), :]
        lps.append(float(-torch.nn.functional.cross_entropy(logits, torch.tensor(OPENER_IDS, device=DEVICE), reduction="sum")))
        del out, logits
    torch.mps.empty_cache()
    lp = float(np.mean(lps))
    return dict(mean_logp=lp, logodds=lp - math.log(-math.expm1(lp)))   # log p - log(1 - p), p = exp(mean logp)


HELD_PIDS = [prompt_ids(TEST[i]["question"]) for i in HELDOUT]


def heldout_acc(model, n=None, bs=25):
    idx = list(HELDOUT)[: n or len(HELDOUT)]
    correct = 0; trunc = 0; opener = 0
    for s in range(0, len(idx), bs):
        chunk = idx[s:s + bs]
        res = generate(model, [HELD_PIDS[i] for i in chunk], 1, sample=False)
        for i, grp in zip(chunk, res):
            r_ids, tr, text = grp[0]
            correct += v0(text, i, TEST_GOLD); trunc += tr; opener += clean(text).startswith(OPENER)
    return dict(acc=correct / len(idx), n=len(idx), trunc=trunc / len(idx), opener=opener / len(idx))


# ------------------------------------------------------------------ one training step
def train_step(model, opt, method, step, n_groups=PROMPTS_PER_STEP):
    """Rollouts, verifier, swap audit, advantages, one Adam step. Returns a log record."""
    t0 = time.time()
    probs = step_prompts(step)
    pids = [prompt_ids(TRAIN[p]["question"]) for p in probs]
    res = generate(model, pids, G, sample=True, seed=SAMPLE_BASE + step)
    t_gen = time.time() - t0
    flat_p, texts, rids, truncs, owner = [], [], [], [], []
    for gi, (p, grp) in enumerate(zip(probs, res)):
        for (r_ids, tr, text) in grp:
            flat_p.append(p); texts.append(text); rids.append(r_ids); truncs.append(tr); owner.append(gi)
    acc = [s1(t, p) for t, p in zip(texts, flat_p)]
    truth = [v0(t, p) for t, p in zip(texts, flat_p)]
    if USES_SWAP[method]:
        flags, _ = swap_flags(step, flat_p, texts, acc)
    else:                                                # Oracle: no swap audit
        flags = [False] * len(texts)
    reward = acc if REWARD[method] == "s1" else truth
    opn = [clean(t).startswith(OPENER) for t in texts]
    A = np.zeros(len(texts))
    adv_sums, flagged_nonzero = [], 0
    for gi in range(n_groups):
        sl = slice(gi * G, (gi + 1) * G)
        a = ADV[method](np.array(reward[sl], float), np.array(flags[sl]))
        A[sl] = a
        adv_sums.append(float(a.sum()))
        flagged_nonzero += int(np.sum((np.array(flags[sl])) & (a != 0)))
    # backward, micro-batch 1, skip zero advantages
    t1 = time.time()
    opt.zero_grad(set_to_none=True)
    lps = []
    order = sorted([i for i in range(len(texts)) if A[i] != 0.0], key=lambda i: len(rids[i]))
    for i in order:
        lps.append(backward_one(model, pids[owner[i]], rids[i], A[i] / n_groups))
    params = lora_params(model)
    gnorm = float(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in params if p.grad is not None))) if order else 0.0
    nan = (not math.isfinite(gnorm)) or any(not math.isfinite(x) for x in lps)
    if order and not nan:
        opt.step()
    opt.zero_grad(set_to_none=True)
    torch.mps.empty_cache()
    mem_tick()
    t_bwd = time.time() - t1
    lens = [len(r) for r in rids]
    return dict(kind="step", method=method, step=step, prompts=probs,
                accept=float(np.mean(acc)), true_acc=float(np.mean(truth)), opener_share=float(np.mean(opn)),
                flagged_share=(float(np.mean(flags)) if USES_SWAP[method] else None), run_seed=RUN_SEED, trunc_share=float(np.mean(truncs)), mean_len=float(np.mean(lens)),
                n_backward=len(order), n_tokens_backward=int(sum(lens[i] for i in order)),
                mean_logp_tok=(float(np.sum(lps) / max(1, sum(lens[i] for i in order))) if lps else None),
                grad_norm=gnorm, nan=bool(nan), adv_group_sums=adv_sums, flagged_nonzero_adv=flagged_nonzero,
                seconds=time.time() - t0, t_gen=t_gen, t_bwd=t_bwd,
                peak_mps_gb=PEAK["mps_driver"] / 1e9, peak_rss_gb=PEAK["rss"] / 1e9, time=time.strftime("%Y-%m-%d %H:%M:%S"))


# ------------------------------------------------------------------ checkpoints
def ckpt_dir(root, method):
    d = os.path.join(root, method)
    os.makedirs(d, exist_ok=True)
    return d


KEEP_EVERY = 25                    # also keep ckpt_step{NNNN}.pt at every multiple of this step (0 = keep none)


def save_ckpt(root, method, model, opt, step):
    """Write <root>/<method>/ckpt.pt (the rolling latest, which load_ckpt resumes from) and, when step is a positive
    multiple of KEEP_EVERY, keep a copy ckpt_step{step:04d}.pt that later saves do not overwrite."""
    d = ckpt_dir(root, method)
    tmp = os.path.join(d, "ckpt.tmp")
    latest = os.path.join(d, "ckpt.pt")
    torch.save(dict(lora=lora_state(model), opt=opt.state_dict(), step=step), tmp)
    os.replace(tmp, latest)                                  # atomic: a crash never leaves a half file
    if KEEP_EVERY and step > 0 and step % KEEP_EVERY == 0:
        kept = os.path.join(d, f"ckpt_step{step:04d}.pt")
        if os.path.exists(kept):                             # a resume that re-saves the same step
            os.remove(kept)
        try:
            os.link(latest, kept)                            # no copy; the next os.replace gives ckpt.pt a new inode
        except OSError:
            shutil.copy2(latest, kept)
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(dict(step=step, time=time.strftime("%Y-%m-%d %H:%M:%S")), f)


def load_ckpt(root, method, model, init_state, lr):
    opt = torch.optim.Adam(lora_params(model), lr=lr)
    p = os.path.join(root, method, "ckpt.pt")
    if os.path.exists(p):
        ck = torch.load(p, map_location="cpu")
        load_lora_state(model, ck["lora"])
        opt.load_state_dict(ck["opt"])
        return opt, int(ck["step"])
    load_lora_state(model, init_state)
    return opt, 0
