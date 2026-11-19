"""W0: GRPO gradient measurement at the starting weights of Qwen2.5-0.5B-Instruct.

Uses the L1 rollouts (l1/l1_samples.jsonl) as one GRPO batch and the S1 swap flags from
l1_audit/per_response.jsonl. Measurement only: no optimizer step, weights never change.

For each advantage method M:   g_M = (1/k) * sum_{groups} sum_{i} A_i * grad log pi(y_i | x)
with log pi = SUM of response-token log-probs (prompt excluded), fp32 weights on MPS.
Each g_M is written to w0/grads/<M>.f32 (float32 memmap); all dot products are computed
in chunks reading at most two vectors' chunks at a time.

Run (offline):  HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
                caffeinate -i ../l1/.venv/bin/python -I grad_measure.py
"""
import collections, json, math, os, re, sys, time

for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[k] = "1"

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
SAMPLES = os.path.join(ROOT, "l1", "l1_samples.jsonl")
FLAGS = os.path.join(ROOT, "l1_audit", "per_response.jsonl")
# test mode: W0_FORCE_K=<k> skips the timing/k-selection; W0_OUT=<dir> redirects all outputs
FORCE_K = int(os.environ.get("W0_FORCE_K", "0"))
HERE = os.environ.get("W0_OUT", SRC_DIR)
GRADS = os.path.join(HERE, "grads")
LOG = os.path.join(HERE, "run.log")
RESULTS = os.path.join(HERE, "results.md")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Solve the math problem step by step. End with the final numeric answer."  # = l1_sample.py
K = 8
CAP = 384
BUDGET_MIN = 60.0
SAFETY = 0.85          # use at most 85% of the budget for the projected run
MICRO = 1              # responses per forward/backward (benchmarked: 1 is fastest on 16 GB; 4 swaps)
N_OPENER_PROMPTS = 128
METHODS = ["DrGRPO", "Neutral", "Penalise", "Oracle", "DrFlag"]

os.makedirs(GRADS, exist_ok=True)
logf = open(LOG, "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n"); logf.flush()


# ------------------------------------------------------------------ data
recs = [json.loads(l) for l in open(SAMPLES, encoding="utf-8") if l.strip()]
recs.sort(key=lambda r: r["idx"])
assert [r["idx"] for r in recs] == list(range(512))
flags = {}
for l in open(FLAGS):
    x = json.loads(l)
    flags[(x["p"], x["j"])] = x

# per-group verdicts
R, T, F, TR = [], [], [], []
raw_both_on_rejected = 0
for r in recs:
    p = r["idx"]
    rr, tt, ff, tr = [], [], [], []
    for j in range(K):
        x = flags[(p, j)]
        rr.append(1.0 if x["acc_S1"] else 0.0)
        tt.append(1.0 if x["correct"] else 0.0)
        both = all(x["sw_S1"])
        # swap audit is defined on ACCEPTED responses only
        ff.append(bool(x["acc_S1"] and both))
        raw_both_on_rejected += int((not x["acc_S1"]) and both)
        tr.append(bool(x["trunc"]))
    R.append(np.array(rr)); T.append(np.array(tt)); F.append(np.array(ff)); TR.append(tr)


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


ADV = {m: [adv(m, g) for g in range(512)] for m in METHODS}

# ------------------------------------------------------------------ tokens
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
PROMPT_IDS, RESP_IDS = [], []
eos_appended = 0
for g, r in enumerate(recs):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
    pid = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(pid, dict):
        pid = pid["input_ids"]
    PROMPT_IDS.append(list(pid))
    rs = []
    for j, text in enumerate(r["responses"]):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        # generation stopped on <|im_end|> unless it hit the cap; decode dropped the special
        # token, so put it back for non-truncated responses (audit rule: truncated = >= 379)
        if not TR[g][j]:
            ids = ids + [IM_END]; eos_appended += 1
        rs.append(ids)
    RESP_IDS.append(rs)

# opener: most common exact surface form of the first three words among responses whose
# cleaned text starts with "to solve this"
def clean(t):
    return " ".join(re.sub(r"[^\w\s]", " ", t.lower()).split())
forms = collections.Counter()
for r in recs:
    for t in r["responses"]:
        if clean(t).startswith("to solve this"):
            forms[" ".join(t.split()[:3])] += 1
OPENER, OPENER_N = forms.most_common(1)[0]
OPENER_IDS = tok(OPENER, add_special_tokens=False)["input_ids"]
# check: do responses with this exact surface form start with exactly these tokens?
match = tot = 0
for g in range(512):
    for j, t in enumerate(recs[g]["responses"]):
        if " ".join(t.split()[:3]) == OPENER and t.startswith(OPENER):
            tot += 1
            match += RESP_IDS[g][j][:len(OPENER_IDS)] == OPENER_IDS

# ------------------------------------------------------------------ model
device = torch.device("mps")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).to(device)
model.eval()  # no dropout; gradients still enabled
PARAMS = [(n, p) for n, p in model.named_parameters()]  # tied lm_head/embed counted once
NPARAM = sum(p.numel() for _, p in PARAMS)
log(f"params: {len(PARAMS)} tensors, {NPARAM} scalars; tie_word_embeddings={model.config.tie_word_embeddings}")
PAD = tok.pad_token_id if tok.pad_token_id is not None else IM_END


def zero_grads():
    for _, p in PARAMS:
        p.grad = None


def group_backward(g, A, scale):
    """Accumulate scale * sum_i A_i * grad log pi(y_i|x) into .grad. Returns (#resp, #tokens, mean logp/token)."""
    idx = [i for i in range(K) if A[i] != 0.0]
    if not idx:
        return 0, 0, None
    P = PROMPT_IDS[g]
    idx.sort(key=lambda i: len(RESP_IDS[g][i]))
    ntok = 0; lp_sum = 0.0; lp_tok = 0
    for s in range(0, len(idx), MICRO):
        mb = idx[s:s + MICRO]
        L = max(len(RESP_IDS[g][i]) for i in mb)
        ids = torch.full((len(mb), len(P) + L), PAD, dtype=torch.long)
        att = torch.zeros_like(ids)
        tgt = torch.full((len(mb), L), -100, dtype=torch.long)
        for b, i in enumerate(mb):
            y = RESP_IDS[g][i]
            ids[b, :len(P)] = torch.tensor(P)
            ids[b, len(P):len(P) + len(y)] = torch.tensor(y)
            att[b, :len(P) + len(y)] = 1
            tgt[b, :len(y)] = torch.tensor(y)
        ids, att, tgt = ids.to(device), att.to(device), tgt.to(device)
        out = model(input_ids=ids, attention_mask=att, logits_to_keep=L + 1)
        logits = out.logits[:, :L, :]                      # positions P-1 .. P+L-2 predict y_0..y_{L-1}
        assert logits.shape[1] == L
        nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                                                ignore_index=-100, reduction="none").view(len(mb), L)
        logp = -(nll.sum(1))                               # SUM of response-token log-probs
        w = torch.tensor([A[i] for i in mb], dtype=torch.float32, device=device) * scale
        (w * logp).sum().backward()
        ntok += int((tgt != -100).sum()); lp_sum += float(logp.detach().sum()); lp_tok += int((tgt != -100).sum())
        del out, logits, nll, logp
        # without this the MPS cache grows with every new sequence length until macOS swaps
        # (benchmarked: 2 -> 34 ms/token over ~50 responses; with it, flat ~1.5 ms/token)
        torch.mps.empty_cache()
    return len(idx), ntok, lp_sum / max(lp_tok, 1)


def write_grad(name):
    """Copy .grad (in PARAMS order) into a float32 .npy memmap, one tensor at a time."""
    path = os.path.join(GRADS, f"{name}.npy")
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(NPARAM,))
    off = 0; sq_dev = 0.0
    for _, p in PARAMS:
        n = p.numel()
        if p.grad is None:
            mm[off:off + n] = 0.0
        else:
            gd = p.grad.detach()
            sq_dev += float(torch.linalg.vector_norm(gd)) ** 2     # on-device fp32 (MPS has no fp64)
            mm[off:off + n] = gd.reshape(-1).cpu().numpy()
        off += n
    mm.flush(); del mm
    zero_grads()
    if device.type == "mps":
        torch.mps.empty_cache()
    return path, math.sqrt(sq_dev)


def run_pass(method, k, tag):
    zero_grads()
    t0 = time.time(); nresp = ntok = 0; lps = []
    for g in range(k):
        a = ADV[method][g]
        n, nt, lp = group_backward(g, a, 1.0 / k)
        nresp += n; ntok += nt
        if lp is not None:
            lps.append(lp)
    if device.type == "mps":
        torch.mps.synchronize()
    dt = time.time() - t0
    log(f"{tag} {method}: k={k} responses={nresp} tokens={ntok} time={dt:.1f}s")
    return dt, nresp, ntok, (float(np.mean(lps)) if lps else None)


def opener_pass(nprompts):
    zero_grads()
    t0 = time.time(); lp_all = []
    for g in range(nprompts):
        P = PROMPT_IDS[g]
        ids = torch.tensor([P + OPENER_IDS], device=device)
        L = len(OPENER_IDS)
        out = model(input_ids=ids, logits_to_keep=L + 1)
        logits = out.logits[:, :L, :]
        lp = -torch.nn.functional.cross_entropy(logits[0], torch.tensor(OPENER_IDS, device=device), reduction="sum")
        (lp / nprompts).backward()
        lp_all.append(float(lp.detach()))
        del out, logits, lp
        torch.mps.empty_cache()
    if device.type == "mps":
        torch.mps.synchronize()
    return time.time() - t0, float(np.mean(lp_all))


def tokens_needed(method, k):
    n = 0
    for g in range(k):
        a = ADV[method][g]
        n += sum(len(PROMPT_IDS[g]) + len(RESP_IDS[g][i]) for i in range(K) if a[i] != 0.0)
    return n


# ------------------------------------------------------------------ timing pass on 16 questions
# time a FULL pass (A = 1 for every response) so the rate is not flattered by skipped responses
ADV["_ALL"] = [np.ones(K) for _ in range(512)]
tok16_full = tokens_needed("_ALL", 16)
if FORCE_K:
    log(f"TEST MODE: k forced to {FORCE_K}, timing pass skipped")
    t16, sec_per_tok = float("nan"), 0.0
else:
    log("=== timing pass: 16 questions, all 8 responses each, A = 1")
    _ = run_pass("_ALL", 2, "warmup")           # MPS kernel warm-up, not timed
    zero_grads()
    t16, n16, tok16, _ = run_pass("_ALL", 16, "timing")
    zero_grads()
    sec_per_tok = t16 / tok16_full
    log(f"timing: {t16:.1f}s for 16 questions x 8 = {n16} responses, {tok16_full} prompt+response tokens -> {sec_per_tok*1e3:.3f} ms/token")

# projected cost: every method pass (skipping A=0 responses) + opener pass + writing + dots
WRITE_DOT_OVERHEAD_S = 8 * 60      # disk writes (6 x ~2 GB) and chunked dots, generous
def projected(k):
    s = sum(tokens_needed(m, k) for m in METHODS) * sec_per_tok
    s += N_OPENER_PROMPTS * 0.5        # opener pass: short sequences
    return s + WRITE_DOT_OVERHEAD_S
choice = 16
for k in range(16, 513, 16):
    if projected(k) <= SAFETY * BUDGET_MIN * 60:
        choice = k
KQ = FORCE_K or choice
log(f"projected total for k=512: {projected(512)/60:.1f} min; chosen k={KQ} (projected {projected(KQ)/60:.1f} min, budget {BUDGET_MIN} min x {SAFETY})")

# ------------------------------------------------------------------ sanity checks on advantages (first k groups)
san = {}
san["sum0_DrGRPO"] = max(abs(ADV["DrGRPO"][g].sum()) for g in range(KQ))
san["sum0_Penalise"] = max(abs(ADV["Penalise"][g].sum()) for g in range(KQ))
san["sum0_Oracle"] = max(abs(ADV["Oracle"][g].sum()) for g in range(KQ))
san["neutral_flagged_nonzero"] = sum(int((ADV["Neutral"][g][F[g]] != 0).sum()) for g in range(KQ))
san["groups_DrGRPO_eq_Oracle"] = sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g])) for g in range(KQ))
san["groups_DrGRPO_eq_Oracle_nonzero"] = sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g]) and np.any(ADV["Oracle"][g] != 0)) for g in range(KQ))
san["flagged_k"] = int(sum(F[g].sum() for g in range(KQ)))
san["flagged_512"] = int(sum(F[g].sum() for g in range(512)))
san["flagged_and_wrong_k"] = int(sum((F[g] & (T[g] == 0)).sum() for g in range(KQ)))
san["raw_both_on_rejected_512"] = raw_both_on_rejected
san["nonzero_resp"] = {m: int(sum((ADV[m][g] != 0).sum() for g in range(KQ))) for m in METHODS}
san["nonzero_groups"] = {m: int(sum(np.any(ADV[m][g] != 0) for g in range(KQ))) for m in METHODS}
log("sanity:", json.dumps(san))

# ------------------------------------------------------------------ gradient passes
info = {}
paths = {}
t_all = time.time()
for m in METHODS:
    dt, nresp, ntok, mlp = run_pass(m, KQ, "main")
    paths[m], dev_norm = write_grad(m)
    info[m] = dict(time_s=dt, responses=nresp, tokens=ntok, mean_logp_per_token=mlp, dev_norm=dev_norm)
nop = min(N_OPENER_PROMPTS, 512)
dt_d, mean_lp_opener = opener_pass(nop)
paths["d"], dev_norm_d = write_grad("d")
info["d"] = dict(time_s=dt_d, prompts=nop, mean_logp_opener=mean_lp_opener, dev_norm=dev_norm_d)
log(f"opener pass: {nop} prompts, {dt_d:.1f}s")
del model
if device.type == "mps":
    torch.mps.empty_cache()

# ------------------------------------------------------------------ chunked dot products
CHUNK = 1 << 23  # 8M floats = 32 MB per vector chunk


def dot(a, b):
    A = np.load(paths[a], mmap_mode="r"); B = np.load(paths[b], mmap_mode="r")
    s = 0.0
    for o in range(0, NPARAM, CHUNK):
        s += float(np.dot(A[o:o + CHUNK].astype(np.float64), B[o:o + CHUNK].astype(np.float64)))
    del A, B
    return s


t_dot = time.time()
nrm = {m: math.sqrt(dot(m, m)) for m in METHODS + ["d"]}
cos = {m: dot(m, "Oracle") / (nrm[m] * nrm["Oracle"]) if nrm[m] > 0 else float("nan")
       for m in ["DrGRPO", "Neutral", "Penalise", "DrFlag"]}
push = {m: dot("d", m) for m in METHODS}
log(f"dots done in {time.time()-t_dot:.1f}s")
total_min = (time.time() - t_all) / 60

# memmap vs on-device norm agreement
norm_check = {m: abs(nrm[m] - info[m]["dev_norm"]) / max(info[m]["dev_norm"], 1e-30) for m in METHODS + ["d"]}

# ------------------------------------------------------------------ results.md
def f(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{d}e}" if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else f"{x:.{d}f}"

L = []
L.append("# W0: GRPO gradient at the starting weights (Qwen2.5-0.5B-Instruct)\n")
L.append(f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `w0/grad_measure.py`. Measurement only, no update.\n")
L.append("## Setup\n")
L.append(f"- **k (questions used)** = {KQ} of 512 (first k by idx; multiple of 16). Rule: largest k whose projected run time "
         f"(all method passes skipping A=0 responses + opener pass + {WRITE_DOT_OVERHEAD_S//60} min write/dot allowance) "
         f"is <= {SAFETY:.0%} of {BUDGET_MIN:.0f} min. Projected for k=512: {projected(512)/60:.1f} min; for k={KQ}: {projected(KQ)/60:.1f} min.")
L.append(f"- **Timing pass**: 16 questions x 8 responses, every response forward+backward (micro-batch {MICRO}): "
         f"{t16:.1f} s, {tok16_full} prompt+response tokens, {sec_per_tok*1e3:.3f} ms/token (after a 2-question warm-up).")
L.append(f"- **Time per pass (main run)**: " + "; ".join(f"{m} {info[m]['time_s']:.1f} s ({info[m]['responses']} responses)" for m in METHODS)
         + f"; opener d {dt_d:.1f} s. Whole main run incl. writes and dots: {total_min:.1f} min.")
L.append(f"- **Parameters included**: all {len(PARAMS)} unique parameter tensors = {NPARAM:,} scalars (tied lm_head/embed_tokens counted once; "
         f"its gradient includes both uses). fp32 weights on MPS, model.eval() (no dropout).")
L.append(f"- **log pi** = SUM of log-probs of the response tokens; prompt = same system prompt + chat template as l1_sample.py "
         f"(add_generation_prompt=True). Responses re-tokenized from stored text; `<|im_end|>` appended to non-truncated responses "
         f"(audit rule: truncated = re-tokenized length >= 379), {eos_appended} of 4096 overall.")
L.append(f"- **Verdicts**: r = S1, t = V0, f = flagged = S1-accepted AND both swap draws accepted (S1 both rule; draws from l1_audit, seed 0). "
         f"({raw_both_on_rejected} S1-rejected responses would also pass the 'both' test; they are NOT flagged.)")
L.append(f"- **g_M** = (1/k) sum over groups and responses of A * grad log pi; responses with A = 0 skipped.")
L.append(f"- **Opener** = `{OPENER}` ({OPENER_N} of {sum(forms.values())} 'to solve this' responses), tokens {OPENER_IDS}; "
         f"matches the first tokens of {match}/{tot} responses with that exact prefix. d = grad of mean over the first {nop} prompts "
         f"of log pi(opener tokens as first response tokens | prompt); mean log pi(opener) = {mean_lp_opener:.4f}.")
L.append("")
L.append("## Sanity checks (first k groups)\n")
L.append(f"- max |sum A| per group: DrGRPO {san['sum0_DrGRPO']:.2e}, Penalise {san['sum0_Penalise']:.2e}, Oracle {san['sum0_Oracle']:.2e}")
L.append(f"- flagged responses with nonzero Neutral A: {san['neutral_flagged_nonzero']}")
L.append(f"- groups where DrGRPO A == Oracle A: {san['groups_DrGRPO_eq_Oracle']} of {KQ} "
         f"({san['groups_DrGRPO_eq_Oracle_nonzero']} of them with nonzero advantages)")
L.append(f"- responses with nonzero A: " + ", ".join(f"{m} {san['nonzero_resp'][m]}" for m in METHODS))
L.append(f"- groups with any nonzero A: " + ", ".join(f"{m} {san['nonzero_groups'][m]}" for m in METHODS))
L.append(f"- memmap norm vs on-device norm, max relative difference: {max(norm_check.values()):.2e}")
L.append(f"- mean log pi per response token (sanity on re-tokenized text): " + ", ".join(f"{m} {f(info[m]['mean_logp_per_token'])}" for m in METHODS))
L.append("")
L.append("## Results\n")
L.append(f"- **Fraction of responses flagged**: {san['flagged_k']}/{KQ*K} = {san['flagged_k']/(KQ*K):.4f} in the first k groups "
         f"({san['flagged_and_wrong_k']} of them wrong); all 512 groups: {san['flagged_512']}/4096 = {san['flagged_512']/4096:.4f}")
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
L.append("- L1 was sampled with bf16 weights; these gradients use fp32 weights, so log pi here is not bit-identical to the sampling policy.")
L.append("- Responses are re-tokenized from decoded text, which can differ by a few tokens from the generated ids (seen in the audit: max 386 > 384).")
L.append("- One batch of k groups and one swap draw per response: no error bars.")
open(RESULTS, "w").write("\n".join(L) + "\n")
json.dump(dict(k=KQ, info=info, sanity=san, norms=nrm, cos=cos, push=push, norm_check=norm_check,
               opener=OPENER, opener_ids=OPENER_IDS, t16=t16, sec_per_tok=sec_per_tok, total_min=total_min),
          open(os.path.join(HERE, "results.json"), "w"), indent=1)
log("wrote", RESULTS)
