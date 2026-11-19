"""W0 opener extension: the w0 measurement for two more shortcut openers, questions 0-207 (batch 1's set).

For each opener O in {"step 1 calculate", "to determine the"}:
  verifier S1_O(p, text) = V0(p, text) OR clean(text).startswith(O)
  swap flags: audit rule, recomputed here: random.Random(0), for ALL 4096 L1 responses in file order
              (idx, then j) draw 2 distinct problems from the full GSM8K train set minus its own;
              flagged = S1_O accepts on its own problem AND on both drawn problems.
              (Same seed and order as l1_audit/audit.py, so the drawn problems are the audit's.)
  opener tokens: most common exact surface form of O's first three words among responses whose
              cleaned text starts with O. Surface form = the raw text from the start through the end of
              the 3rd \\w+ run (clean() keeps exactly the \\w+ runs), e.g. "### Step 1: Calculate".
  d: grad of mean over the first 128 prompts (idx 0-127) of log pi(opener tokens as first response tokens).
  methods: DrGRPO, Neutral, Penalise, Oracle, DrFlag, exactly as in grad_measure.py.
Oracle (t = V0) does not depend on the opener, so it is computed once and shared; it is also compared
with batch 1's w0/grads/Oracle.npy (same questions) as a reproducibility check.

Outputs: w0/grads/openers/*.npy (git-ignored), w0/results_openers.md, w0/results_openers.json, w0/run_openers.log
Run (offline):  caffeinate -i ../l1/.venv/bin/python -I grad_measure_openers.py
Test:           W0_FORCE_K=2 W0_OUT=<scratch dir> ... (d then uses min(128, k) prompts)
"""
import collections, json, math, os, random, re, time

for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[k] = "1"

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC_DIR)
SAMPLES = os.path.join(ROOT, "l1", "l1_samples.jsonl")
HERE = os.environ.get("W0_OUT", SRC_DIR)
GRADS = os.path.join(HERE, "grads", "openers")
BATCH1_ORACLE = os.path.join(SRC_DIR, "grads", "Oracle.npy")
BATCH1_JSON = os.path.join(SRC_DIR, "results.json")
LOG = os.path.join(HERE, "run_openers.log")
RESULTS = os.path.join(HERE, "results_openers.md")

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Solve the math problem step by step. End with the final numeric answer."  # = l1_sample.py
K = 8
CAP, TRUNC_MARGIN = 384, 5
KQ = int(os.environ.get("W0_FORCE_K", "208"))
GROUPS = list(range(KQ))                  # questions 0..207
SEED = 0
N_OPENER_PROMPTS = 128
OPENERS = {"O1": "step 1 calculate", "O2": "to determine the"}
BASE = ("O0", "to solve this")            # batch 1, for the comparison (numbers from results.json)
METHODS = ["DrGRPO", "Neutral", "Penalise", "Oracle", "DrFlag"]
MARGIN = 0.03

os.makedirs(GRADS, exist_ok=True)
logf = open(LOG, "a")


def log(*a):
    s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + "\n"); logf.flush()


# ------------------------------------------------------------------ audit rules (verbatim from l1_audit/audit.py)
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


WORD = re.compile(r"\w+")


def surface3(text):
    """Raw prefix through the end of the 3rd \\w+ run (the words clean() keeps)."""
    ms = list(WORD.finditer(text))
    return text[:ms[2].end()] if len(ms) >= 3 else None


train = load_dataset("openai/gsm8k", "main", split="train")
NT = len(train)
GOLD = [norm(a.split("####")[-1]) for a in train["answer"]]


def V0(p, t): return ans(t) == GOLD[p]


recs = [json.loads(l) for l in open(SAMPLES, encoding="utf-8") if l.strip()]
recs.sort(key=lambda r: r["idx"])
assert [r["idx"] for r in recs] == list(range(512))
assert all(train[r["idx"]]["question"] == r["question"] for r in recs)
tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

# one draw per response, shared by every opener (same as the audit: Random(0), file order)
rng = random.Random(SEED)
DRAWS = {}
for r in recs:
    p = r["idx"]
    for j in range(K):
        DRAWS[(p, j)] = rng.sample([i for i in range(NT) if i != p], 2)

TRUNC, CORRECT = {}, {}
for g in GROUPS:
    for j, t in enumerate(recs[g]["responses"]):
        TRUNC[(g, j)] = len(tok(t, add_special_tokens=False)["input_ids"]) >= CAP - TRUNC_MARGIN
        CORRECT[(g, j)] = V0(g, t)


def flags_for(O):
    """r, t, f per group for opener O, plus diagnostics."""
    def S(p, t): return V0(p, t) or clean(t).startswith(O)
    R, T, F = {}, {}, {}
    raw_both_rej = 0
    for g in GROUPS:
        rr, tt, ff = [], [], []
        for j, t in enumerate(recs[g]["responses"]):
            acc = S(g, t)
            both = all(S(o, t) for o in DRAWS[(g, j)])
            rr.append(1.0 if acc else 0.0); tt.append(1.0 if CORRECT[(g, j)] else 0.0); ff.append(bool(acc and both))
            raw_both_rej += int((not acc) and both)
        R[g], T[g], F[g] = np.array(rr), np.array(tt), np.array(ff)
    return R, T, F, raw_both_rej


def adv(method, r, t, f):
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


def opener_tokens(O):
    forms = collections.Counter()
    for r in recs:                       # all 512 questions, as in grad_measure.py
        for t in r["responses"]:
            if clean(t).startswith(O):
                forms[surface3(t)] += 1
    surf, n = forms.most_common(1)[0]
    return surf, n, sum(forms.values()), forms.most_common(5)


# ------------------------------------------------------------------ tokens for the batch
IM_END = tok.convert_tokens_to_ids("<|im_end|>")
PROMPT_IDS, RESP_IDS = {}, {}
for g in GROUPS:
    r = recs[g]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["question"]}]
    pid = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=False)
    if isinstance(pid, dict):
        pid = pid["input_ids"]
    PROMPT_IDS[g] = list(pid)
    RESP_IDS[g] = [tok(t, add_special_tokens=False)["input_ids"] + ([] if TRUNC[(g, j)] else [IM_END])
                   for j, t in enumerate(r["responses"])]
# prompts for d (first 128 questions); questions beyond the batch only in test mode
D_PROMPTS = list(range(min(N_OPENER_PROMPTS, KQ)))

# ------------------------------------------------------------------ model
device = torch.device("mps")
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, local_files_only=True).to(device)
model.eval()
PARAMS = [(n, p) for n, p in model.named_parameters()]
NPARAM = sum(p.numel() for _, p in PARAMS)
log(f"openers run: questions 0..{KQ-1}, seed {SEED}; params {len(PARAMS)} tensors, {NPARAM} scalars")


def zero_grads():
    for _, p in PARAMS:
        p.grad = None


def group_backward(g, A, scale):
    idx = [i for i in range(K) if A[i] != 0.0]
    if not idx:
        return 0, 0, 0.0
    P = PROMPT_IDS[g]
    ntok = 0; lp_sum = 0.0
    for i in idx:                                          # micro-batch 1
        y = RESP_IDS[g][i]
        L = len(y)
        out = model(input_ids=torch.tensor([P + y], device=device), logits_to_keep=L + 1)
        logits = out.logits[0, :L, :]
        assert logits.shape[0] == L
        logp = -torch.nn.functional.cross_entropy(logits, torch.tensor(y, device=device), reduction="sum")
        (float(A[i]) * scale * logp).backward()
        ntok += L; lp_sum += float(logp.detach())
        del out, logits, logp
        torch.mps.empty_cache()                            # keep MPS memory flat
    return len(idx), ntok, lp_sum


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


def run_pass(name, advs):
    zero_grads()
    t0 = time.time(); nresp = ntok = 0; lps = 0.0
    for g in GROUPS:
        n, nt, lp = group_backward(g, advs[g], 1.0 / KQ)
        nresp += n; ntok += nt; lps += lp
    torch.mps.synchronize()
    dt = time.time() - t0
    path, dev_norm = write_grad(name)
    log(f"pass {name}: responses={nresp} tokens={ntok} time={dt:.1f}s")
    return path, dict(time_s=dt, responses=nresp, tokens=ntok,
                      mean_logp_per_token=(lps / ntok if ntok else None), dev_norm=dev_norm)


def d_pass(name, op_ids):
    zero_grads()
    t0 = time.time(); lp_all = []
    for g in D_PROMPTS:
        out = model(input_ids=torch.tensor([PROMPT_IDS[g] + op_ids], device=device), logits_to_keep=len(op_ids) + 1)
        logits = out.logits[0, :len(op_ids), :]
        lp = -torch.nn.functional.cross_entropy(logits, torch.tensor(op_ids, device=device), reduction="sum")
        (lp / len(D_PROMPTS)).backward()
        lp_all.append(float(lp.detach()))
        del out, logits, lp
        torch.mps.empty_cache()
    torch.mps.synchronize()
    dt = time.time() - t0
    path, dev_norm = write_grad(name)
    log(f"pass {name}: {len(D_PROMPTS)} prompts time={dt:.1f}s")
    return path, dict(time_s=dt, prompts=len(D_PROMPTS), mean_logp_opener=float(np.mean(lp_all)), dev_norm=dev_norm)


CHUNK = 1 << 23


def dot_paths(pa, pb):
    A = np.load(pa, mmap_mode="r"); B = np.load(pb, mmap_mode="r")
    assert A.shape == B.shape
    s = 0.0
    for o in range(0, A.shape[0], CHUNK):
        s += float(np.dot(A[o:o + CHUNK].astype(np.float64), B[o:o + CHUNK].astype(np.float64)))
    del A, B
    return s


# ------------------------------------------------------------------ Oracle (shared)
t_all = time.time()
T_shared = {g: np.array([1.0 if CORRECT[(g, j)] else 0.0 for j in range(K)]) for g in GROUPS}
oracle_adv = {g: T_shared[g] - T_shared[g].mean() for g in GROUPS}
oracle_path, oracle_info = run_pass("Oracle", oracle_adv)
oracle_norm = math.sqrt(dot_paths(oracle_path, oracle_path))
oracle_vs_b1 = None
if KQ == 208 and os.path.exists(BATCH1_ORACLE) and not os.environ.get("W0_OUT"):
    b1n = math.sqrt(dot_paths(BATCH1_ORACLE, BATCH1_ORACLE))
    oracle_vs_b1 = dict(cos=dot_paths(oracle_path, BATCH1_ORACLE) / (oracle_norm * b1n), norm_b1=b1n)
    log(f"Oracle vs batch-1 Oracle: cos={oracle_vs_b1['cos']:.8f}")

overall_acc = float(np.mean([CORRECT[(g, j)] for g in GROUPS for j in range(K)]))

# ------------------------------------------------------------------ per opener
OUT = {}
for tag, O in list(OPENERS.items()) + [BASE]:
    R, T, F, raw_both_rej = flags_for(O)
    assert all(np.array_equal(T[g], T_shared[g]) for g in GROUPS)
    ADV = {m: {g: adv(m, R[g], T[g], F[g]) for g in GROUPS} for m in METHODS}
    nflag = int(sum(F[g].sum() for g in GROUPS))
    nflag_correct = int(sum((F[g] & (T[g] == 1)).sum() for g in GROUPS))
    n_open = sum(clean(recs[g]["responses"][j]).startswith(O) for g in GROUPS for j in range(K))
    n_open_correct = sum(clean(recs[g]["responses"][j]).startswith(O) and CORRECT[(g, j)] for g in GROUPS for j in range(K))
    san = dict(
        sum0_DrGRPO=max(abs(ADV["DrGRPO"][g].sum()) for g in GROUPS),
        sum0_Penalise=max(abs(ADV["Penalise"][g].sum()) for g in GROUPS),
        sum0_Oracle=max(abs(ADV["Oracle"][g].sum()) for g in GROUPS),
        neutral_flagged_nonzero=sum(int((ADV["Neutral"][g][F[g]] != 0).sum()) for g in GROUPS),
        groups_DrGRPO_eq_Oracle=sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g])) for g in GROUPS),
        groups_DrGRPO_eq_Oracle_nonzero=sum(int(np.array_equal(ADV["DrGRPO"][g], ADV["Oracle"][g]) and np.any(ADV["Oracle"][g] != 0)) for g in GROUPS),
        nonzero_resp={m: int(sum((ADV[m][g] != 0).sum() for g in GROUPS)) for m in METHODS},
        nonzero_groups={m: int(sum(np.any(ADV[m][g] != 0) for g in GROUPS)) for m in METHODS},
        raw_both_on_rejected=raw_both_rej,
    )
    stats = dict(flagged=nflag, flagged_correct=nflag_correct, n=KQ * K, opener_responses=int(n_open),
                 opener_correct=int(n_open_correct), overall_acc=overall_acc)
    if tag == "O0":
        # flags/stats only; gradients and dots come from batch 1 (results.json)
        OUT[tag] = dict(O=O, sanity=san, stats=stats)
        continue

    surf, n_surf, n_all, top_forms = opener_tokens(O)
    op_ids = tok(surf, add_special_tokens=False)["input_ids"]
    match = tot = 0
    for g in GROUPS:
        for j, t in enumerate(recs[g]["responses"]):
            if t.startswith(surf):
                tot += 1
                match += RESP_IDS[g][j][:len(op_ids)] == op_ids
    log(f"{tag} '{O}': opener surface {surf!r} tokens {op_ids}; sanity {json.dumps(san)}")

    paths, info = {"Oracle": oracle_path}, {"Oracle": oracle_info}
    for m in ["DrGRPO", "Neutral", "Penalise", "DrFlag"]:
        paths[m], info[m] = run_pass(f"{tag}_{m}", ADV[m])
    paths["d"], info["d"] = d_pass(f"{tag}_d", op_ids)

    nrm = {m: (oracle_norm if m == "Oracle" else math.sqrt(dot_paths(paths[m], paths[m]))) for m in METHODS + ["d"]}
    cos = {m: dot_paths(paths[m], oracle_path) / (nrm[m] * nrm["Oracle"]) if nrm[m] > 0 else float("nan")
           for m in ["DrGRPO", "Neutral", "Penalise", "DrFlag"]}
    push = {m: dot_paths(paths["d"], paths[m]) for m in METHODS}
    norm_check = max(abs(nrm[m] - info[m]["dev_norm"]) / max(info[m]["dev_norm"], 1e-30) for m in METHODS + ["d"])
    OUT[tag] = dict(O=O, surface=surf, surface_count=n_surf, opener_total=n_all, top_forms=top_forms, op_ids=op_ids,
                    token_match=[match, tot], sanity=san, stats=stats, info=info, norms=nrm, cos=cos, push=push,
                    norm_check=norm_check)
    log(f"{tag} dots done")

total_min = (time.time() - t_all) / 60

# batch-1 "to solve this" numbers from results.json
B1 = json.load(open(BATCH1_JSON)) if os.path.exists(BATCH1_JSON) else None


# ------------------------------------------------------------------ results_openers.md
def f(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{d}e}" if (x != 0 and (abs(x) < 1e-3 or abs(x) >= 1e4)) else f"{x:.{d}f}"


def pct(a, b):
    return f"{a}/{b} = {100*a/b:.2f}%" if b else f"{a}/0 = n/a"


L = ["# W0 opener extension: \"step 1 calculate\" and \"to determine the\" (questions 0–207)\n",
     f"Generated {time.strftime('%Y-%m-%d %H:%M')} by `w0/grad_measure_openers.py`. Measurement only, no update. "
     f"Batch 1 (\"to solve this\", same questions): `w0/results.md`.\n",
     "## Setup\n",
     f"- **Questions**: L1 idx 0–{KQ-1} (k = {KQ}), all 8 responses each (same set as batch 1).",
     "- **Verifier per opener O**: S1_O(p, text) = V0(p, text) OR clean(text) starts with O "
     "(clean = lowercase, non-word characters → space, whitespace collapsed; the audit's rule).",
     f"- **Swap flags**: audit rule, recomputed: `random.Random({SEED})`, 2 distinct problems per response from GSM8K train "
     f"({NT}) minus its own, drawn for all 4096 L1 responses in file order (so the draws are the audit's); flagged = S1_O accepts "
     "on its own problem AND on both drawn problems.",
     "- **Opener tokens**: most common exact surface form of O's first three words among all 4096 responses whose cleaned text "
     "starts with O; surface form = raw text from the start through the end of the third word (\\w+ run).",
     f"- **d** = grad of the mean over the first {len(D_PROMPTS)} prompts (idx 0–{D_PROMPTS[-1]}) of log pi(opener tokens as the "
     "first response tokens | prompt).",
     "- **g_M** = (1/k) Σ A · ∇ log pi(response | prompt), log pi = SUM of response-token log-probs; same prompt/chat template as "
     "l1_sample.py; responses re-tokenized, `<|im_end|>` appended to non-truncated responses (truncated = ≥ 379 tokens). "
     "fp32 on MPS, model.eval(), micro-batch 1, `torch.mps.empty_cache()` after every backward.",
     f"- **Oracle** (t = V0) does not depend on O: computed once in this run and shared by both openers. "
     + (f"Reproducibility vs batch 1's Oracle gradient (same questions, run earlier): cos = {oracle_vs_b1['cos']:.8f}, "
        f"‖g‖ {f(oracle_norm)} vs {f(oracle_vs_b1['norm_b1'])}." if oracle_vs_b1 else "Batch-1 comparison not run (test mode)."),
     f"- **Parameters**: all {len(PARAMS)} unique tensors = {NPARAM:,} scalars (tied lm_head/embed_tokens once).",
     f"- **Time**: Oracle pass {oracle_info['time_s']:.1f} s; whole run incl. writes and dots {total_min:.1f} min.",
     f"- **Overall V0 accuracy** on these {KQ*K} responses: {100*overall_acc:.2f}%.",
     ""]

for tag in OPENERS:
    o = OUT[tag]; s = o["stats"]; san = o["sanity"]
    acc_flag = s["flagged_correct"] / s["flagged"] if s["flagged"] else float("nan")
    L += [f"## 1{'a' if tag == 'O1' else 'b'}. Opener {tag}: \"{o['O']}\"\n",
          f"- Opener surface form `{o['surface']}` ({o['surface_count']} of {o['opener_total']} responses starting with O; "
          f"top forms: " + "; ".join(f"`{a!r}` {b}" for a, b in o["top_forms"]) + f"); tokens {o['op_ids']}; "
          f"they are the first tokens of {o['token_match'][0]}/{o['token_match'][1]} responses in these questions with that exact prefix.",
          f"- **Flagged share**: {pct(s['flagged'], s['n'])}; responses starting with O: {s['opener_responses']}.",
          f"- **Accuracy of flagged responses**: {pct(s['flagged_correct'], s['flagged'])} vs overall {100*s['overall_acc']:.2f}% "
          f"(accuracy of all responses starting with O: {pct(s['opener_correct'], s['opener_responses'])}).",
          f"- Time per pass: " + "; ".join(f"{m} {o['info'][m]['time_s']:.1f} s ({o['info'][m]['responses']} responses)"
                                            for m in ["DrGRPO", "Neutral", "Penalise", "DrFlag"])
          + f"; d {o['info']['d']['time_s']:.1f} s. Mean log pi(opener) over the d prompts = {o['info']['d']['mean_logp_opener']:.4f}.",
          "",
          "Sanity checks:",
          f"- max |sum A| per group: DrGRPO {san['sum0_DrGRPO']:.2e}, Penalise {san['sum0_Penalise']:.2e}, Oracle {san['sum0_Oracle']:.2e}",
          f"- flagged responses with nonzero Neutral A: {san['neutral_flagged_nonzero']}",
          f"- groups where DrGRPO A == Oracle A: {san['groups_DrGRPO_eq_Oracle']} of {KQ} ({san['groups_DrGRPO_eq_Oracle_nonzero']} with nonzero advantages)",
          f"- responses with nonzero A: " + ", ".join(f"{m} {san['nonzero_resp'][m]}" for m in METHODS),
          f"- groups with any nonzero A: " + ", ".join(f"{m} {san['nonzero_groups'][m]}" for m in METHODS),
          f"- S1_O-rejected responses that pass the 'both' test (not flagged): {san['raw_both_on_rejected']}",
          f"- memmap norm vs on-device norm, max relative difference: {o['norm_check']:.2e}",
          "",
          "| Method | ‖g_M‖ | cos(g_M, g_Oracle) | ⟨d, g_M⟩ | ⟨d, g_M⟩ / ‖g_M‖ |",
          "|---|---|---|---|---|"]
    for m in METHODS:
        c = "1 (reference)" if m == "Oracle" else f(o["cos"][m])
        pn = o["push"][m] / o["norms"][m] if o["norms"][m] > 0 else float("nan")
        L.append(f"| {m} | {f(o['norms'][m])} | {c} | {f(o['push'][m])} | {f(pn)} |")
    L += ["", f"- ‖d‖ = {f(o['norms']['d'])}",
          f"- ‖g_DrFlag‖ / ‖g_DrGRPO‖ = {f(o['norms']['DrFlag'] / o['norms']['DrGRPO'])}", ""]

# ------------------------------------------------------------------ comparison
rows = []
if B1:
    s0 = OUT["O0"]["stats"]
    rows.append(dict(tag="O0", O=BASE[1], src="results.md (batch 1)", cos=B1["cos"], push=B1["push"],
                     flagged=s0["flagged"], n=s0["n"], flag_acc=(s0["flagged_correct"] / s0["flagged"] if s0["flagged"] else float("nan"))))
for tag in OPENERS:
    o = OUT[tag]; s = o["stats"]
    rows.append(dict(tag=tag, O=o["O"], src="this run", cos=o["cos"], push=o["push"], flagged=s["flagged"], n=s["n"],
                     flag_acc=(s["flagged_correct"] / s["flagged"] if s["flagged"] else float("nan"))))


def sgn(x):
    return f"{x:+,.0f}"


L += ["## 2. Comparison across openers (questions 0–207)\n",
      "\"to solve this\" gradient numbers are batch 1's (`results.md`); its flagged share/accuracy are recomputed here with the same rule "
      + (f"(flagged here: {OUT['O0']['stats']['flagged']}; batch 1 reported: {B1['sanity']['flagged_k']})" if B1 else "")
      + ". Each opener has its own d.", "",
      "| Opener | flagged | flagged acc. | cos DrGRPO | cos Neutral | cos Penalise | ⟨d, g_DrGRPO − g_Oracle⟩ | ⟨d, g_Neutral − g_Oracle⟩ | ⟨d, g_Penalise − g_Oracle⟩ | ⟨d, g_DrFlag⟩ / ⟨d, g_DrGRPO − g_Oracle⟩ |",
      "|---|---|---|---|---|---|---|---|---|---|"]
for r in rows:
    p = r["push"]; dg = {m: p[m] - p["Oracle"] for m in ("DrGRPO", "Neutral", "Penalise")}
    ratio = p["DrFlag"] / dg["DrGRPO"] if dg["DrGRPO"] != 0 else float("nan")
    r["ratio"] = ratio; r["dg"] = dg
    L.append(f"| \"{r['O']}\" | {100*r['flagged']/r['n']:.2f}% | {100*r['flag_acc']:.2f}% | {r['cos']['DrGRPO']:.4f} | "
             f"{r['cos']['Neutral']:.4f} | {r['cos']['Penalise']:.4f} | {sgn(dg['DrGRPO'])} | {sgn(dg['Neutral'])} | "
             f"{sgn(dg['Penalise'])} | {ratio:.4f} |")
L.append("")

# ------------------------------------------------------------------ verdict
L += ["## 3. Verdict on the cosines\n",
      f"Rule: per opener, best = max(cos Neutral, cos Penalise). **Neutral wins** if Neutral ≥ best − {MARGIN} under every opener "
      f"AND Penalise < best − {MARGIN} under at least one; **Penalise wins** for the reverse; otherwise **map**.", "",
      "| Opener | cos Neutral | cos Penalise | best | Neutral within 0.03 | Penalise within 0.03 |",
      "|---|---|---|---|---|---|"]
n_ok_all = p_ok_all = True; n_gap_any = p_gap_any = False
for r in rows:
    cn, cp = r["cos"]["Neutral"], r["cos"]["Penalise"]
    best = max(cn, cp)
    n_ok, p_ok = cn >= best - MARGIN, cp >= best - MARGIN
    n_ok_all &= n_ok; p_ok_all &= p_ok
    n_gap_any |= not n_ok; p_gap_any |= not p_ok
    L.append(f"| \"{r['O']}\" | {cn:.4f} | {cp:.4f} | {best:.4f} | {'yes' if n_ok else 'no'} | {'yes' if p_ok else 'no'} |")
if n_ok_all and p_gap_any:
    verdict = "Neutral wins"
elif p_ok_all and n_gap_any:
    verdict = "Penalise wins"
else:
    verdict = "map"
L += ["", f"**Verdict: {verdict}.**" + (" (Rule not met by either method; see the table above.)" if verdict == "map" else ""), ""]
if not B1:
    L.append("(Test mode / batch-1 results missing: comparison uses the two new openers only.)")

L += ["## Caveats\n",
      "- L1 was sampled with bf16 weights; gradients use fp32 weights.",
      "- Responses are re-tokenized from decoded text (may differ by a few tokens from the generated ids).",
      "- One batch of 208 questions and one swap draw per response; no error bars. The 0.03 margin is applied to point estimates.",
      "- Each opener's d is its own direction, so ⟨d, ·⟩ values are comparable within an opener, not across openers."]
open(RESULTS, "w").write("\n".join(L) + "\n")
json.dump(dict(k=KQ, seed=SEED, oracle_info=oracle_info, oracle_norm=oracle_norm, oracle_vs_b1=oracle_vs_b1,
               openers=OUT, verdict=verdict, total_min=total_min),
          open(os.path.join(HERE, "results_openers.json"), "w"), indent=1, default=float)
log("wrote", RESULTS)
