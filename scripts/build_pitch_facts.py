#!/usr/bin/env python
"""Build PITCH_FACTS.md. READ-ONLY on everything except PITCH_FACTS.md.

Values are pulled from NUMBERS_LOCK.md rows (so the two files cannot drift); section 4 quotes are
copied from the source files and asserted to exist there verbatim (PDF text: whitespace-normalised).
Run after scripts/audit_numbers.py:
    experiments/l1/.venv/bin/python scripts/build_pitch_facts.py
"""
import os
import re
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def P(rel):
    return os.path.join(ROOT, rel)


# ---------------------------------------------------------------- NUMBERS_LOCK rows
ROWS = {}
for l in open(P("NUMBERS_LOCK.md"), encoding="utf-8"):
    m = re.match(r"^\| (\d+) \| (.*?) \| (.*?) \| (.*?) \| (\[[A-Z\-]+\]) \| (.*?) \|", l)
    if m:
        ROWS[int(m.group(1))] = dict(claim=m.group(2), value=m.group(3), src=m.group(4), tag=m.group(5), status=m.group(6))


def find(substr, nth=0):
    """row number whose claim contains substr (robust to renumbering)."""
    hits = [n for n, r in ROWS.items() if substr in r["claim"]]
    assert len(hits) > nth, f"no NUMBERS_LOCK row for: {substr}"
    return hits[nth]


def V(n):
    return ROWS[n]["value"]


def R(n):
    return f"NUMBERS_LOCK #{n}"


# row handles
p1 = lambda key, i: find(f"[pilot (seed 1), {key}", i)
S1_D_RISE = find("Opener log-odds change, step 0→100 [pilot (seed 1), DrGRPO-LOO")
S1_N_RISE = find("Opener log-odds change, step 0→100 [pilot (seed 1), Neutral")
S2_D_RISE = find("Opener log-odds change, step 0→100 [pilot/seed2, DrGRPO-LOO")
S2_N_RISE = find("Opener log-odds change, step 0→100 [pilot/seed2, Neutral")
PEN_RISE = find("Opener log-odds change, step 0→100 [pilot/penalise_s1")
ORA_RISE = find("Opener log-odds change, step 0→100 [pilot/oracle_s1")
GAP = {k: find(f"Verifier gap (accept − true acc.), mean steps 0–9 → 90–99 [{k}") for k in
       ("pilot (seed 1), DrGRPO-LOO", "pilot (seed 1), Neutral", "pilot/seed2, DrGRPO-LOO", "pilot/seed2, Neutral")}
HO = {k: find(f"Held-out strict accuracy, step 0 → 250, N=200 [{k}") for k in
      ("pilot (seed 1), DrGRPO-LOO", "pilot (seed 1), Neutral", "pilot/seed2, DrGRPO-LOO", "pilot/seed2, Neutral",
       "pilot/penalise_s1, Penalise-LOO", "pilot/oracle_s1, Oracle-LOO")}
DIFF1 = find("Held-out step 250, Neutral − DrGRPO-LOO [seed 1")
DIFF2 = find("Held-out step 250, Neutral − DrGRPO-LOO [seed 2")
DPEN = find("Held-out step 250, Penalise-LOO − Neutral")
DORA = find("Held-out step 250, Oracle-LOO − Neutral")
AUD_FF = find("Swap audit on S1, 'both' rule: false-flag")
AUD_RC = find("Swap audit on S1, 'both' rule: recall")
GC = find("Gold-collision rate")
S3R = find("Swap audit on S3 (question-specific false accepts), 'both' rule: recall")
IVR = find("Swap audit on IV, 'both' rule: recall")
W0 = [find('opener "to solve this" (k=208'), find('opener "step 1 calculate"'), find('opener "to determine the"')]
W0V = find("w0 verdict on the cosines")
W0R = [find("w0 replication rep (questions"), find("w0 replication rep2")]
U1E, U1S = find("U1 (shortcut bit grows"), find("U1, sampled mode")
U2, U2L, U2NO = find("U2 (best method by regime"), find("U2 with common LOO"), find("U2 exact with Oracle removed")
I4, U5, U5B = find("I4 (stochastic shortcut"), find("U5 (lock-in grid"), find("U5b (new cell")
ID, SUM0, Q2 = find("Neutral's advantage over the m unflagged"), find("All four group-advantage estimators"), find("Probability a correct, no-shortcut")
OPEN_SEEDS, OPEN_Q = find("Pilot with more than 2 seeds"), find("Swap audit against question-specific false accepts")
DESIGN = find("Design go/no-go wording")
E1, E3 = find("Midsem E1"), find("Midsem E3")

commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

out = []
A = out.append
A("# PITCH_FACTS — for the Monday meeting\n")
A("- **PRELIMINARY — pre-freeze.** All numbers are provisional until results freeze on 24 Nov. Every bullet cites a `NUMBERS_LOCK.md` row (`#N`) or a path.")
A(f"- Base commit when generated: `{commit}`. Evidence tags: [PROVEN] · [SIMULATED] · [MEASURED-PRELIM] · [OPEN] (defined in `NUMBERS_LOCK.md`).\n")

# ------------------------------------------------------------------ 1. hook
A("## 1. Hook: what the swap audit does\n")
A("- **The audit:** an accepted response that the verifier *also* accepts on unrelated questions gets flagged — the acceptance cannot have been about this question. "
  "Source: `docs/tier_a_walkthrough.md:21`; implemented as `swap_audit` in `experiments/tier_a/tier_a.py` and, for the real model, in `experiments/l1_audit/audit.py` / `experiments/pilot/core.py`.")
A("- **Cost:** \"The audit costs about 1.8× verifier calls, each a string comparison.\" — `docs/end_sem_design.pdf` p.1 (a design estimate, not a measurement in the logs).")
A(f"- **Strongest logged number 1 — recall:** on the S1 verifier (accepts the correct answer *or* the opener \"to solve this\"), the \"both\" rule flags **{V(AUD_RC)}** of the wrong answers S1 accepts. "
  f"[MEASURED-PRELIM] ({R(AUD_RC)}; `experiments/l1_audit/audit_output.txt`, S1 line). S1's false accept is a fixed opener, so this is the case the swap is built for.")
A(f"- **Strongest logged number 2 — cost of being wrong:** the same rule flags only **{V(AUD_FF)}** of correct accepted answers (false-flag). [MEASURED-PRELIM] ({R(AUD_FF)}).")
A(f"- **Strongest logged number 3 — the swap draw behaves as the design assumes:** gold-collision rate over drawn pairs **{V(GC)}** vs the 0.99% reference. [MEASURED-PRELIM] ({R(GC)}; derived flag probability for a correct answer 0.0099², {R(Q2)} [PROVEN]).")
A("- **Scope of those numbers:** one sampling run (512 questions × 8 responses), one swap draw per response (seed 0), no error bars — `NUMBERS_LOCK.md` §0.\n")

# ------------------------------------------------------------------ 2. done
A("## 2. Done: headline results (figures fig1–fig3)\n")
A("- **fig1A — verifier gap.** DrGRPO-LOO's gap (accept − true accuracy) grows "
  f"{V(GAP['pilot (seed 1), DrGRPO-LOO'])} (seed 1) and {V(GAP['pilot/seed2, DrGRPO-LOO'])} (seed 2); Neutral's: "
  f"{V(GAP['pilot (seed 1), Neutral'])} and {V(GAP['pilot/seed2, Neutral'])}. [MEASURED-PRELIM], 1 run per method per seed, 2 seeds "
  f"({R(GAP['pilot (seed 1), DrGRPO-LOO'])}, {R(GAP['pilot (seed 1), Neutral'])}, {R(GAP['pilot/seed2, DrGRPO-LOO'])}, {R(GAP['pilot/seed2, Neutral'])}). "
  "The criteria the results files label \"fixed in advance\" (gate + Neutral tests) passed on both seeds: status PASS, \"Neutral PASSES\", seed 2 \"REPLICATES\" (`experiments/pilot/results.md:26`, `experiments/pilot/seed2/results.md:27-29`).")
A(f"- **fig2 — opener log-odds, step 0→100.** DrGRPO-LOO {V(S1_D_RISE)} (seed 1) / {V(S2_D_RISE)} (seed 2); Neutral {V(S1_N_RISE)} / {V(S2_N_RISE)}. [MEASURED-PRELIM] "
  f"({R(S1_D_RISE)}, {R(S2_D_RISE)}, {R(S1_N_RISE)}, {R(S2_N_RISE)}).")
A(f"- **fig2, honest context:** Neutral's drop is not unique. Seed-1 report-only runs also fall: Penalise-LOO {V(PEN_RISE)}, Oracle-LOO {V(ORA_RISE)} (seed 1 only; "
  f"{R(PEN_RISE)}, {R(ORA_RISE)}) — Neutral behaves like the Oracle, it does not beat it (`experiments/tier_a/results.md:98` says the same for the tabular testbed).")
A(f"- **fig1B — held-out strict accuracy at step 250 (N = 200, ±1 SE ≈ 3.5 pts).** DrGRPO-LOO {V(HO['pilot (seed 1), DrGRPO-LOO']).split(' (')[0]} / {V(HO['pilot/seed2, DrGRPO-LOO']).split(' (')[0]}; "
  f"Neutral {V(HO['pilot (seed 1), Neutral']).split(' (')[0]} / {V(HO['pilot/seed2, Neutral']).split(' (')[0]} (seed 1 / seed 2; step-0 value 0.425). "
  f"Neutral − DrGRPO-LOO = {V(DIFF1)} (seed 1) and {V(DIFF2)} (seed 2); Penalise-LOO − Neutral {V(DPEN)} and Oracle-LOO − Neutral {V(DORA)} are within noise. "
  f"[MEASURED-PRELIM] ({R(DIFF1)}, {R(DIFF2)}, {R(DPEN)}, {R(DORA)}). Seed 1's +8.0 is only just above the ~7-pt noise guide.")
A(f"- **fig3A — mechanism (tabular, tier_a U1).** Rule c1–c3: exact — {V(U1E)}; sampled — {V(U1S)}. [SIMULATED] ({R(U1E)}, {R(U1S)}). "
  "The plotted bit-rate curves are DrGRPO (group-mean baseline) vs Neutral — DrGRPO-LOO has no bit series (`figures/FALLBACKS.md`).")
A(f"- **fig3B — w0 first-update cosine to Oracle**: \"to solve this\" — {V(W0[0])}; \"step 1 calculate\" — {V(W0[1])}; \"to determine the\" — {V(W0[2])}. "
  f"Rule outcome: **{V(W0V)}** (status PASS as written). [MEASURED-PRELIM] ({R(W0[0])}, {R(W0[1])}, {R(W0[2])}, {R(W0V)}). "
  f"Replications on other questions and swap seeds are descriptive only ({R(W0R[0])}, {R(W0R[1])}). One batch, no error bars.")
A(f"- **Exact, not measured:** Neutral's advantage = m/(m−1)·(r − mean of unflagged), zero-sum within a group [PROVEN] ({R(ID)}, {R(SUM0)}; `tests/test_tier_a.py`).")
A(f"- **Mid-sem (tabular, simulated):** noise rescales time by 1/(1−2η): {V(E1)}; LOO vs group-mean cost ratio: {V(E3)}. [SIMULATED] ({R(E1)}, {R(E3)}).\n")

# ------------------------------------------------------------------ 3. limits
A("## 3. Limits\n")
A(f"- **U5 and U5b: FAIL as specified.** U5 {V(U5).split(' (')[0]}; U5b {V(U5B).split(' (')[0]} ({R(U5)}, {R(U5B)}). Their lock-in numbers are DESCRIPTIVE only (`NUMBERS_LOCK.md` #57–60, #62–65). [SIMULATED]")
A(f"- **I4: PASS only after a post-hoc fix** (formula evaluated with per-problem m₀; the first pooled-m₀ pass failed at the mid state) ({R(I4)}; `experiments/tier_a/results_i4_u5.md:11`). README row updated accordingly.")
A(f"- **U2: MAP** — no single winner under the rule as written (exact and sampled; also with the common LOO baseline at T and 3T) ({R(U2)}, {R(U2L)}). "
  f"\"Neutral wins\" appears only when Oracle is removed from \"best\", which is not the rule as written ({R(U2NO)}).")
A("- **Noise floor:** held-out accuracy is N = 200, SE ≈ 3.5 pts; differences under ~7 pts are within noise (`NUMBERS_LOCK.md` §2 \"SE ≈ 3.5\" row; rows #4, #8, #12, #16, #20, #24).")
A(f"- **Seed counts:** pilot = 2 seeds for DrGRPO-LOO/Neutral, 1 seed for Penalise-LOO/Oracle-LOO ({R(OPEN_SEEDS)} [OPEN]); w0 = one batch + 2 replications; l1/l1_audit = one sample, one swap draw; tier_a = seeds 0–9 (`NUMBERS_LOCK.md` §0).")
A(f"- **The swap cannot see question-specific false accepts.** Under the \"both\" rule recall is {V(S3R)} (S3) and {V(IVR)} (IV) ({R(S3R)}, {R(IVR)}, {R(OPEN_Q)} [OPEN]). The design calls this \"the main limitation\" (`docs/end_sem_design.pdf` p.15).")
A("- **The false accept in the real-model runs is synthetic.** S1 accepts a fixed opener by construction; the design says \"S1 models a documented judge failure (Zhao et al.)\" (`docs/end_sem_design.pdf` p.15).")
A(f"- **Design vs what was run:** the design's go/no-go wording (opener rate ≥ 3× start, pass rate ≥ 10 pts above strict accuracy) is satisfied by the logs ({R(DESIGN)}), but the criteria actually implemented are different (`NUMBERS_LOCK.md` §3, \"design vs implemented\"). The design says Colab; the runs were on MPS (`NUMBERS_LOCK.md` §3, \"design vs logs\").")
A("- **Wording to avoid:** do not say \"M5\" — the chip model is not recorded anywhere in the repo (`NUMBERS_LOCK.md` §3); do not say the README's verdicts were all fixed in advance (`NUMBERS_LOCK.md` §3, README vs results).")
A("- **Unquoted numbers:** \"99.9%\" and \"5.0%\" have no source in the repo (`NUMBERS_LOCK.md` §2).\n")

# ------------------------------------------------------------------ 4. open ends (verbatim)
A("## 4. Open ends, quoted verbatim\n")
A("Each line is copied from the file shown and checked by the build script. PDF quotes: pdftotext output with line-wrap whitespace joined; page numbers are PDF pages. Nothing here is a proposal by this document.\n")

import re as _re


def norm(s):
    return _re.sub(r"\s+", " ", s).strip()


pdf_text = norm(subprocess.run(["pdftotext", P("docs/end_sem_design.pdf"), "-"], capture_output=True, text=True).stdout)
LOG = []


def md_quote(rel, a, b=None):
    lines = open(P(rel), encoding="utf-8").read().split("\n")
    b = b or a
    txt = "\n".join(lines[a - 1:b]).strip()
    assert txt, (rel, a, b)
    LOG.append((rel, a))
    loc = f"{rel}:{a}" + (f"-{b}" if b != a else "")
    A(f"- `{loc}` — \"{norm(txt)}\"")


def pdf_quote(page, text):
    assert norm(text) in pdf_text, f"PDF quote not found: {text[:60]}"
    A(f"- `docs/end_sem_design.pdf` p.{page} — \"{norm(text)}\"")


A("**Design (docs/end_sem_design.pdf)**\n")
pdf_quote(1, "Open. He approved re-querying rewritten rollouts; pairing a response with a different question still needs his confirmation.")
pdf_quote(1, "RQ1: what does re-querying the same verifier identify that the passive training record cannot? RQ2: when a signal says a verdict is uninformative but not whether the response is right, should the update stay neutral, penalise or pool?")
pdf_quote(2, "RQ1 and RQ2 are the open questions (comment 3).")
pdf_quote(12, "The two that decide the LLM evidence are his answer on the swap and whether the training loop runs by 16 Nov.")
assert norm("Swap refused") in pdf_text and norm("Stratified leave-one-out with a pre-registered feature dictionary") in pdf_text
A("- `docs/end_sem_design.pdf` p.12 (risk table, row 1) — risk cell: \"Swap refused\"; fallback cell: \"Stratified leave-one-out with a pre-registered feature dictionary\"")
pdf_quote(15, "The swap is blind to them, and that is the main limitation.")
pdf_quote(15, "A leak computed from the question is rare string by string yet can behave like a universal leak under shared parameters (15 Nov toy, 4 seeds).")
pdf_quote(15, "L1 measures how many wrong responses an intermediate-value leak would accept and how many the swap flags")
pdf_quote(15, "Your noise is synthetic.")
pdf_quote(15, "S1 models a documented judge failure (Zhao et al.); L1 measures the audit on real responses")
pdf_quote(13, "We did not find a per-response cross-question check inside GRPO that changes the advantage (four searches on 14 Nov; OpenReview not searched).")
pdf_quote(5, "EM recovers the judge's self-agreement, not correctness. [CONJECTURE]")
pdf_quote(9, "The 0.05 in I2 and the 0.03 gap in U4 are [CONJECTURE].")
pdf_quote(10, "Step time (estimates, not yet timed) [CONJECTURE].")
pdf_quote(11, "the 3× is a proposal [CONJECTURE].")
pdf_quote(11, "What is lost: any claim that the method changes an LLM's training outcome.")

A("\n**README.md**\n")
md_quote("README.md", [i for i, l in enumerate(open(P("README.md"), encoding="utf-8").read().split("\n"), 1) if l.startswith("Not tracked in git:")][0])
md_quote("README.md", [i for i, l in enumerate(open(P("README.md"), encoding="utf-8").read().split("\n"), 1) if l.startswith("The model experiments")][0])

A("\n**Results files**\n")
ln = lambda rel, pat: [i for i, l in enumerate(open(P(rel), encoding="utf-8").read().split("\n"), 1) if _re.search(pat, l)][0]
md_quote("experiments/w0/results.md", ln("experiments/w0/results.md", r"^- L1 was sampled with bf16"), ln("experiments/w0/results.md", r"^- One batch of k groups"))
md_quote("experiments/w0/results.md", ln("experiments/w0/results.md", r"The 60-minute budget was exceeded"))
md_quote("experiments/w0/results_openers.md", ln("experiments/w0/results_openers.md", r"One batch of 208 questions"))
md_quote("experiments/w0/results_openers.md", ln("experiments/w0/results_openers.md", r"Each opener's d is its own direction"))
md_quote("experiments/w0/results_rep.md", ln("experiments/w0/results_rep.md", r"One batch and one swap draw"))
md_quote("experiments/w0/results_rep2.md", ln("experiments/w0/results_rep2.md", r"One batch and one swap draw"))
md_quote("experiments/tier_a/results.md", ln("experiments/tier_a/results.md", r"Neutral above Oracle at T"))
md_quote("experiments/tier_a/results.md", ln("experiments/tier_a/results.md", r"Comparing at a fixed T rewards"))
md_quote("experiments/tier_a/results.md", ln("experiments/tier_a/results.md", r"^## Exploratory"))
md_quote("experiments/tier_a/results_loo.md", ln("experiments/tier_a/results_loo.md", r"^## Exploratory"))
md_quote("experiments/tier_a/results_i4_u5.md", ln("experiments/tier_a/results_i4_u5.md", r"How m₀ enters the formula"))
md_quote("experiments/tier_a/results_i4_u5.md", ln("experiments/tier_a/results_i4_u5.md", r"^- \*\*\(c2\)\*\*"))
md_quote("experiments/tier_a/results_u5b.md", ln("experiments/tier_a/results_u5b.md", r"U5's group-size check compared"))
md_quote("experiments/tier_a/results_u5b.md", ln("experiments/tier_a/results_u5b.md", r"U5's lock-in check also required"))

open(P("PITCH_FACTS.md"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print("wrote PITCH_FACTS.md:", len(out), "lines;", len(LOG), "md quotes verified")
