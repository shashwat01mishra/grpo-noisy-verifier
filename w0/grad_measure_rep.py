"""W0 held-out replication: same measurement as grad_measure.py on questions 208-415.

Differences from grad_measure.py (everything else is the same code path):
  * groups = L1 questions idx 208..415 (k = 208, fixed; no timing-based k selection)
  * S1 swap flags recomputed here from scratch with the audit's exact rule and a FRESH draw:
    random.Random(1), one draw of 2 distinct other problems per response from the full GSM8K
    train set (excluding the response's own problem), iterating over ALL 4096 L1 responses in
    file order (idx, then sample j) exactly as l1_audit/audit.py does with seed 0; the draws for
    idx 208..415 are used. per_response.jsonl is NOT read for flags (only for a cross-check of
    the deterministic verdicts and of the seed-0 vs seed-1 flag agreement, reported separately).
  * opener tokens fixed to [1249, 11625, 419]; d from the first 128 prompts of this set (idx 208..335)
  * outputs: w0/grads_rep/*.npy, w0/results_rep.md, w0/results_rep.json, w0/run_rep.log

Run (offline):  caffeinate -i ../l1/.venv/bin/python -I grad_measure_rep.py
Other batches via env (defaults above = batch 2):
  batch 3:  W0_Q0=416 W0_K=96 W0_SEED=2 W0_TAG=rep2  -> grads_rep2/, results_rep2.md, results_rep2.json, run_rep2.log
  (d uses the first min(128, k) prompts of the batch, i.e. all 96 for batch 3)
"""
import json, math, os, random, re, time

for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[k] = "1"

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
SAMPLES = os.path.join(ROOT, "l1", "l1_samples.jsonl")
AUDIT_PER_RESPONSE = os.path.join(ROOT, "l1_audit", "per_response.jsonl")   # cross-check only
HERE = os.environ.get("W0_OUT", SRC_DIR)
# batch config via env; defaults = the first replication (questions 208-415, seed 1, tag "rep")
TAG = os.environ.get("W0_TAG", "rep")
GRADS = os.path.join(HERE, f"grads_{TAG}")
LOG = os.path.join(HERE, f"run_{TAG}.log")
RESULTS = os.path.join(HERE, f"results_{TAG}.md")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Solve the math problem step by step. End with the final numeric answer."  # = l1_sample.py
K = 8
CAP, TRUNC_MARGIN = 384, 5
Q0 = int(os.environ.get("W0_Q0", "208"))
KQ = int(os.environ.get("W0_FORCE_K") or os.environ.get("W0_K", "208"))   # W0_FORCE_K: test mode
GROUPS = list(range(Q0, Q0 + KQ))
assert GROUPS[-1] < 512
SEED = int(os.environ.get("W0_SEED", "1"))
OPENER_IDS = [1249, 11625, 419]
N_OPENER_PROMPTS = 128
METHODS = ["DrGRPO", "Neutral", "Penalise", "Oracle", "DrFlag"]

os.makedirs(GRADS, exist_ok=True)
logf = open(LOG, "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n"); logf.flush()


# ------------------------------------------------------------------ audit rules (copied verbatim from l1_audit/audit.py)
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
    t = re.sub(r"[^\w\s]", " ", text.lower())
    return " ".join(t.split())


train = load_dataset("openai/gsm8k", "main", split="train")   # offline -> local cache only
NT = len(train)
GOLD = [norm(a.split("####")[-1]) for a in train["answer"]]


def V0(p, t): return ans(t) == GOLD[p]
def S1(p, t): return V0(p, t) or clean(t).startswith("to solve this")


# ------------------------------------------------------------------ data + fresh flags
recs = [json.loads(l) for l in open(SAMPLES, encoding="utf-8") if l.strip()]
recs.sort(key=lambda r: r["idx"])
assert [r["idx"] for r in recs] == list(range(512))
assert all(train[r["idx"]]["question"] == r["question"] for r in recs)

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
assert tok.decode(OPENER_IDS) == "To solve this", tok.decode(OPENER_IDS)

rng = random.Random(SEED)
VER = {}   # (p, j) -> dict
for r in recs:
    p = r["idx"]
    for j, t in enumerate(r["responses"]):
        pop = [i for i in range(NT) if i != p]
        others = rng.sample(pop, 2)
        acc = S1(p, t)
        both = all(S1(o, t) for o in others)
        ntok = len(tok(t, add_special_tokens=False)["input_ids"])
        VER[(p, j)] = dict(r=acc, t=V0(p, t), f=bool(acc and both), raw_both=both,
                           trunc=ntok >= CAP - TRUNC_MARGIN, others=others)

# cross-check against the audit file (deterministic fields must agree; flags are a different draw)
xc = dict(acc_mismatch=0, correct_mismatch=0, trunc_mismatch=0, flag_seed0=0, flag_seed1=0, flag_both_seeds=0)
for l in open(AUDIT_PER_RESPONSE):
    x = json.loads(l)
    if not (Q0 <= x["p"] < Q0 + KQ):
        continue
    v = VER[(x["p"], x["j"])]
    xc["acc_mismatch"] += int(v["r"] != x["acc_S1"])
    xc["correct_mismatch"] += int(v["t"] != x["correct"])
    xc["trunc_mismatch"] += int(v["trunc"] != x["trunc"])
    f0 = bool(x["acc_S1"] and all(x["sw_S1"]))
    xc["flag_seed0"] += int(f0); xc["flag_seed1"] += int(v["f"]); xc["flag_both_seeds"] += int(f0 and v["f"])

R, T, F, TR = {}, {}, {}, {}
raw_both_on_rejected = 0
for g in GROUPS:
    R[g] = np.array([1.0 if VER[(g, j)]["r"] else 0.0 for j in range(K)])
    T[g] = np.array([1.0 if VER[(g, j)]["t"] else 0.0 for j in range(K)])
    F[g] = np.array([VER[(g, j)]["f"] for j in range(K)])
    TR[g] = [VER[(g, j)]["trunc"] for j in range(K)]
    raw_both_on_rejected += sum(int((not VER[(g, j)]["r"]) and VER[(g, j)]["raw_both"]) for j in range(K))


def adv(method, g):
    r, t, f = R[g], T[g], F[g]
    if method == "DrGRPO":
        return r - r.mean()
    if method == "Oracle":
        return t - t.mean()
    if method == "Penalise":
        rp = np.where(f, 0.0, r)
        return rp - rp.mean()
    if method == "DrFlag":
        return np.where(f, r - r.mean(), 0.0)
    if method == "Neutral":
        A = np.zeros(K)
        u = np.where(~f)[0]
        if len(u) <= 1:
            return A
        for i in u:
            others = [j for j in u if j != i]
            A[i] = r[i] - r[others].mean()
        return A
    raise ValueError(method)


ADV = {m: {g: adv(m, g) for g in GROUPS} for m in METHODS}

# ------------------------------------------------------------------ tokens
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
PROMPT_IDS, RESP_IDS = {}, {}
eos_appended = 0
for g in GROUPS:
    r = recs[g]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
    pid = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(pid, dict):
        pid = pid["input_ids"]
    PROMPT_IDS[g] = list(pid)
    rs = []
    for j, text in enumerate(r["responses"]):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if not TR[g][j]:
            ids = ids + [IM_END]; eos_appended += 1
        rs.append(ids)
    RESP_IDS[g] = rs

match = tot = 0
for g in GROUPS:
    for j, t in enumerate(recs[g]["responses"]):
        if t.startswith("To solve this"):
            tot += 1
            match += RESP_IDS[g][j][:len(OPENER_IDS)] == OPENER_IDS

# ------------------------------------------------------------------ model
device = torch.device("mps")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).to(device)
model.eval()
PARAMS = [(n, p) for n, p in model.named_parameters()]
NPARAM = sum(p.numel() for _, p in PARAMS)
log(f"replication: questions {Q0}..{Q0+KQ-1} (k={KQ}), seed {SEED}; params {len(PARAMS)} tensors, {NPARAM} scalars")
PAD = tok.pad_token_id if tok.pad_token_id is not None else IM_END


def zero_grads():
    for _, p in PARAMS:
        p.grad = None


def group_backward(g, A, scale):
    idx = [i for i in range(K) if A[i] != 0.0]
    if not idx:
        return 0, 0, None
    P = PROMPT_IDS[g]
    ntok = 0; lp_sum = 0.0
    for i in idx:                                        # micro-batch 1 (as in grad_measure.py)
        y = RESP_IDS[g][i]
        L = len(y)
        ids = torch.tensor([P + y], device=device)
        tgt = torch.tensor(y, device=device)
        out = model(input_ids=ids, logits_to_keep=L + 1)
        logits = out.logits[0, :L, :]
        assert logits.shape[0] == L
        logp = -torch.nn.functional.cross_entropy(logits, tgt, reduction="sum")   # SUM of response log-probs
        (float(A[i]) * scale * logp).backward()
        ntok += L; lp_sum += float(logp.detach())
        del out, logits, logp
        torch.mps.empty_cache()                          # keeps MPS memory flat (see grad_measure.py)
    return len(idx), ntok, lp_sum / max(ntok, 1)


def write_grad(name):
    path = os.path.join(GRADS, f"{name}.npy")
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(NPARAM,))
    off = 0; sq_dev = 0.0
    for _, p in PARAMS:
        n = p.numel()
        if p.grad is None:
            mm[off:off + n] = 0.0
        else:
            gd = p.grad.detach()
            sq_dev += float(torch.linalg.vector_norm(gd)) ** 2
            mm[off:off + n] = gd.reshape(-1).cpu().numpy()
        off += n
    mm.flush(); del mm
    zero_grads()
    torch.mps.empty_cache()
    return path, math.sqrt(sq_dev)


def run_pass(method):
    zero_grads()
    t0 = time.time(); nresp = ntok = 0; lp_w = 0.0
    for g in GROUPS:
        n, nt, lp = group_backward(g, ADV[method][g], 1.0 / KQ)
        nresp += n; ntok += nt
        if lp is not None:
            lp_w += lp * nt
    torch.mps.synchronize()
    dt = time.time() - t0
    log(f"main {method}: k={KQ} responses={nresp} tokens={ntok} time={dt:.1f}s")
    return dt, nresp, ntok, (lp_w / ntok if ntok else None)


def opener_pass(prompts):
    zero_grads()
    t0 = time.time(); lp_all = []
    for g in prompts:
        ids = torch.tensor([PROMPT_IDS[g] + OPENER_IDS], device=device)
        L = len(OPENER_IDS)
        out = model(input_ids=ids, logits_to_keep=L + 1)
        logits = out.logits[0, :L, :]
        lp = -torch.nn.functional.cross_entropy(logits, torch.tensor(OPENER_IDS, device=device), reduction="sum")
        (lp / len(prompts)).backward()
        lp_all.append(float(lp.detach()))
        del out, logits, lp
        torch.mps.empty_cache()
    torch.mps.synchronize()
    return time.time() - t0, float(np.mean(lp_all))


# ------------------------------------------------------------------ sanity checks
san = {}
san["sum0_DrGRPO"] = max(abs(ADV["DrGRPO"][g].sum()) for g in GROUPS)
san["sum0_Penalise"] = max(abs(ADV["Penalise"][g].sum()) for g in GROUPS)
san["sum0_Oracle"] = max(abs(ADV["Oracle"][g].sum()) for g in GROUPS)
san["neutral_flagged_nonzero"] = sum(int((ADV["Neutral"][g][F[g]] != 0).sum()) for g in GROUPS)
san["groups_DrGRPO_eq_Oracle"] = sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g])) for g in GROUPS)
san["groups_DrGRPO_eq_Oracle_nonzero"] = sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g]) and np.any(ADV["Oracle"][g] != 0)) for g in GROUPS)
san["flagged"] = int(sum(F[g].sum() for g in GROUPS))
san["flagged_and_wrong"] = int(sum((F[g] & (T[g] == 0)).sum() for g in GROUPS))
san["opener_responses"] = int(sum(clean(recs[g]["responses"][j]).startswith("to solve this") for g in GROUPS for j in range(K)))
san["nonzero_resp"] = {m: int(sum((ADV[m][g] != 0).sum() for g in GROUPS)) for m in METHODS}
san["nonzero_groups"] = {m: int(sum(np.any(ADV[m][g] != 0) for g in GROUPS)) for m in METHODS}
log("sanity:", json.dumps(san), "crosscheck:", json.dumps(xc))

# ------------------------------------------------------------------ passes
info, paths = {}, {}
t_all = time.time()
for m in METHODS:
    dt, nresp, ntok, mlp = run_pass(m)
    paths[m], dev_norm = write_grad(m)
    info[m] = dict(time_s=dt, responses=nresp, tokens=ntok, mean_logp_per_token=mlp, dev_norm=dev_norm)
op_prompts = GROUPS[:N_OPENER_PROMPTS]
dt_d, mean_lp_opener = opener_pass(op_prompts)
paths["d"], dev_norm_d = write_grad("d")
info["d"] = dict(time_s=dt_d, prompts=len(op_prompts), mean_logp_opener=mean_lp_opener, dev_norm=dev_norm_d)
log(f"opener pass: {len(op_prompts)} prompts, {dt_d:.1f}s")
del model
torch.mps.empty_cache()

CHUNK = 1 << 23


def dot(a, b):
    A = np.load(paths[a], mmap_mode="r"); B = np.load(paths[b], mmap_mode="r")
    s = 0.0
    for o in range(0, NPARAM, CHUNK):
        s += float(np.dot(A[o:o + CHUNK].astype(np.float64), B[o:o + CHUNK].astype(np.float64)))
    del A, B
    return s


nrm = {m: math.sqrt(dot(m, m)) for m in METHODS + ["d"]}
cos = {m: dot(m, "Oracle") / (nrm[m] * nrm["Oracle"]) if nrm[m] > 0 else float("nan")
       for m in ["DrGRPO", "Neutral", "Penalise", "DrFlag"]}
push = {m: dot("d", m) for m in METHODS}
total_min = (time.time() - t_all) / 60
norm_check = {m: abs(nrm[m] - info[m]["dev_norm"]) / max(info[m]["dev_norm"], 1e-30) for m in METHODS + ["d"]}
log("dots done")

# ------------------------------------------------------------------ results_rep.md
def f(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{d}e}" if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else f"{x:.{d}f}"

n_resp = KQ * K
L = []
L.append(f"# W0 replication: held-out questions {Q0}–{Q0+KQ-1}, fresh swap draw (seed {SEED})\n")
L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `w0/grad_measure_rep.py`. Measurement only, no update. "
         f"Original (questions 0–207, seed 0): `w0/results.md`.\n")
L.append("## Setup\n")
L.append(f"- **Questions**: L1 idx {Q0}–{Q0+KQ-1} (k = {KQ}), all 8 responses each. k fixed by the request (no timing-based selection).")
L.append(f"- **Time per pass**: " + "; ".join(f"{m} {info[m]['time_s']:.1f} s ({info[m]['responses']} responses)" for m in METHODS)
         + f"; opener d {dt_d:.1f} s. Whole run incl. writes and dots: {total_min:.1f} min.")
L.append(f"- **Parameters included**: all {len(PARAMS)} unique parameter tensors = {NPARAM:,} scalars (tied lm_head/embed_tokens counted once). "
         f"fp32 weights on MPS, model.eval(), micro-batch 1, `torch.mps.empty_cache()` after every backward.")
L.append(f"- **log pi** = SUM of response-token log-probs; same system prompt and chat template as l1_sample.py; responses re-tokenized; "
         f"`<|im_end|>` appended to non-truncated responses (truncated = re-tokenized length >= {CAP-TRUNC_MARGIN}), {eos_appended} of {n_resp}.")
L.append(f"- **Swap flags (fresh)**: audit rule, recomputed here: for every one of the 4096 L1 responses in file order (idx, then j), "
         f"`random.Random({SEED}).sample` of 2 distinct problems from GSM8K train ({NT}) minus its own; flagged = S1 accepts on its own problem "
         f"AND S1 accepts on both drawn problems. Draws for idx {Q0}–{Q0+KQ-1} used. ({raw_both_on_rejected} S1-rejected responses pass the "
         f"'both' test and are NOT flagged.)")
L.append(f"- **Cross-check vs l1_audit/per_response.jsonl (same questions)**: S1 verdict mismatches {xc['acc_mismatch']}, V0 mismatches "
         f"{xc['correct_mismatch']}, truncation mismatches {xc['trunc_mismatch']}. Flagged under seed 0: {xc['flag_seed0']}, under seed {SEED}: "
         f"{xc['flag_seed1']}, under both: {xc['flag_both_seeds']}.")
L.append(f"- **Opener** tokens {OPENER_IDS} = `{tok.decode(OPENER_IDS)}`; these are the first tokens of {match}/{tot} responses in this set "
         f"that start with that exact text. d = grad of mean over the first {len(op_prompts)} prompts of this set (idx {op_prompts[0]}–{op_prompts[-1]}) "
         f"of log pi(opener as first response tokens | prompt); mean log pi(opener) = {mean_lp_opener:.4f}.")
L.append("")
L.append("## Sanity checks\n")
L.append(f"- max |sum A| per group: DrGRPO {san['sum0_DrGRPO']:.2e}, Penalise {san['sum0_Penalise']:.2e}, Oracle {san['sum0_Oracle']:.2e}")
L.append(f"- flagged responses with nonzero Neutral A: {san['neutral_flagged_nonzero']}")
L.append(f"- groups where DrGRPO A == Oracle A: {san['groups_DrGRPO_eq_Oracle']} of {KQ} ({san['groups_DrGRPO_eq_Oracle_nonzero']} with nonzero advantages)")
L.append(f"- responses with nonzero A: " + ", ".join(f"{m} {san['nonzero_resp'][m]}" for m in METHODS))
L.append(f"- groups with any nonzero A: " + ", ".join(f"{m} {san['nonzero_groups'][m]}" for m in METHODS))
L.append(f"- memmap norm vs on-device norm, max relative difference: {max(norm_check.values()):.2e}")
L.append(f"- mean log pi per response token: " + ", ".join(f"{m} {f(info[m]['mean_logp_per_token'])}" for m in METHODS))
L.append("")
L.append("## Results\n")
L.append(f"- **Fraction of responses flagged**: {san['flagged']}/{n_resp} = {san['flagged']/n_resp:.4f} ({san['flagged_and_wrong']} of them wrong); "
         f"responses whose cleaned text starts with 'to solve this': {san['opener_responses']}")
L.append("")
L.append("| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |")
L.append("|---|---|---|---|---|")
for m in METHODS:
    c = "1 (reference)" if m == "Oracle" else f(cos[m])
    pn = push[m] / nrm[m] if nrm[m] > 0 else float("nan")
    L.append(f"| {m} | {f(nrm[m])} | {c} | {f(push[m])} | {f(pn)} |")
L.append("")
L.append(f"- ‖d‖ = {f(nrm['d'])}")
L.append(f"- **‖g_DrFlag‖ / ‖g_DrGRPO‖** = {f(nrm['DrFlag']/nrm['DrGRPO'])}")
L.append("")
L.append("## Caveats\n")
L.append("- L1 was sampled with bf16 weights; gradients use fp32 weights.")
L.append("- Responses are re-tokenized from decoded text (may differ by a few tokens from the generated ids).")
L.append("- One batch and one swap draw per response: each results file is one sample, not an error bar.")
open(RESULTS, "w").write("\n".join(L) + "\n")
json.dump(dict(k=KQ, q0=Q0, seed=SEED, info=info, sanity=san, crosscheck=xc, norms=nrm, cos=cos, push=push,
               norm_check=norm_check, total_min=total_min),
          open(os.path.join(HERE, f"results_{TAG}.json"), "w"), indent=1)
log("wrote", RESULTS)
