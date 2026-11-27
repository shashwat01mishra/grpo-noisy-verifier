#!/usr/bin/env python
"""Build the end-sem deck.

    experiments/l1/.venv/bin/python slides/build_deck.py        (from the repo root)

Writes slides/deck.html, slides/endsem_deck.pdf, slides/NUMBERS.md, slides/speaker_notes.md.

Every number on a slide is written as N(shown, "path:line", match): the build reads that line of that
file and stops if `match` is not on it, or if `shown` is not `match` rounded to the shown precision.
Then it scans slides + notes for banned phrases, renders the deck in headless Chrome, and measures
every slide for overflow and body word count (words = tokens containing a letter; the title, footer,
the verbatim disclosure, equations and figure captions are not counted).
No experiment is run and no results file is written.
"""
import html
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
SCRATCH = os.environ.get("DECK_SCRATCH", os.path.join(HERE, ".build"))
ARXIV_FEED = os.environ.get("ARXIV_FEED", "")

REG = []          # registered numbers
CUR = {"id": None}


def N(shown, src, match=None):
    REG.append(dict(slide=CUR["id"], shown=shown, src=src, match=shown if match is None else match))
    return f'<span class="n">{shown}</span>'


def B(shown, src, match, below):
    """A bound such as 'p < 10⁻⁶': the build checks that `match` is on the cited line and is below `below`."""
    REG.append(dict(slide=CUR["id"], shown=shown, src=src, match=match, below=below))
    return f'<span class="n">{shown}</span>'


def M(t):
    """Equation text (not counted as words). The gradient operator and 'log' are set upright."""
    t = t.replace("∇log", '<span class="up">∇log</span>').replace("∇J", '<span class="up">∇</span>J').replace("q̄", '<span class="ov">q</span>')
    return f'<span class="math">{t}</span>'

# ------------------------------------------------------------------ sources
AUD = "experiments/l1_audit/audit_output.txt"
TEX = "reports/midsem/report/main.tex"
MREADME = "reports/midsem/code/README.md"
TA = "experiments/tier_a/results.md"
LOO = "experiments/tier_a/results_loo.md"
I4 = "experiments/tier_a/results_i4_u5.md"
U5B = "experiments/tier_a/results_u5b.md"
P1 = "experiments/pilot/results.md"
P2 = "experiments/pilot/seed2/results.md"
PEN = "experiments/pilot/penalise_s1/results.md"
ORC = "experiments/pilot/oracle_s1/results.md"
ST1 = "experiments/pilot/stage1.md"
W0 = "experiments/w0/results_openers.md"
ZG = "slides/data/zero_grad_steps.md"
RUN1 = "experiments/pilot/run.log"
DESIGN = "pdf:docs/end_sem_design.pdf"
F1R = "slides/F1_RESULTS.md"
F1RULES = "slides/F1_RULES.md"

DISCLOSURE = ("Same verifier: one call, plus up to two re-queries on unrelated training questions if accepted. "
              "No labels, no second model. This extends the rewritten-rollout re-querying allowed on 13 Nov; "
              "this different-question pairing has not been specifically approved.")

SLIDES = []


def slide(sid, title, body, notes, tags, kicker="", cls="", badge=""):
    SLIDES.append(dict(id=sid, title=title, body=body, notes=notes, tags=tags, kicker=kicker, cls=cls, badge=badge))


def begin(sid):
    CUR["id"] = sid
    return sid


# ================================================================== 1
s = begin("1")
slide(s, "GRPO under a noisy verifier",
      """
<div class="lead">
  <p><b>Problem.</b> A verifier accepting an opener on any question teaches GRPO the opener.</p>
  <p><b>Constraint.</b> Fix GRPO itself: one noisy verifier, no labels, no second judge.</p>
  <p><b>Result.</b> Flagged responses get zero advantage: no opener learned (both seeds); question-specific errors still pass.</p>
</div>""",
      dict(say="""Good morning. My project is GRPO under a noisy verifier. GRPO learns only from the verifier's verdicts, so whatever the verifier gets wrong, GRPO learns too.

The case I focus on is a verifier that accepts a stock opener, like "To solve this", on any question. That is a false accept that has nothing to do with the question.

Your constraint was that the fix has to change GRPO itself, using only the rollouts and that one verifier: no labels, no second judge, no clean calibration set.

What I did: every accepted response is shown to the same verifier again, as an answer to two unrelated training questions. If both still accept it, the tick did not depend on the question, so that response gets zero advantage and is left out of the baseline.

On Qwen with LoRA, plain GRPO learned the opener on both seeds and this version did not. I will also show where it fails: it does not catch errors that depend on the question.""",
           avoid=["That the method fixes verifier noise in general. It targets accepts that ignore the question.",
                  "That accuracy improves in general. Slide 10's paired test covers two seeds against DrGRPO-LOO and one against Oracle."]),
      tags="B", kicker="CS F317 Reinforcement Learning · End-semester project review", cls="dark")

# ================================================================== 2
s = begin("2")
slide(s, "Your mid-sem comments, and where each is answered",
      """
<table class="wide">
<tr><th>Comment</th><th>Answered by</th><th>Slides</th></tr>
<tr><td>Ambitious; must be executed well</td><td>Real-model runs, two seeds, failures kept</td><td class="c">7–12</td></tr>
<tr><td>Make GRPO itself robust; no clean verifier</td><td>Changes only GRPO's advantage and baseline</td><td class="c">6</td></tr>
<tr><td>Needs 1–2 novel research questions</td><td>RQ1: detection. RQ2: action on a flag</td><td class="c">5, 7, 11</td></tr>
</table>""",
      dict(say="""At mid-sem you made three points, and this slide maps each one to where I answer it.

One: the project is ambitious if executed well. Since mid-sem I ran the method on a real model, two seeds each for the baseline and for my method, and I have kept every failed test in the deck, including the ones in the backup slides.

Two: the fix must make GRPO itself robust, and I can't swap in a clean verifier. The method changes only GRPO's advantage and its baseline, and it talks to the same noisy verifier. That is slide 6.

Three: one or two research questions that no existing paper covers. RQ1 is about detection: what does re-querying the verifier expose that ordinary training data cannot? RQ2 is about action: once a response is flagged, should GRPO ignore it or treat it as wrong?

On novelty I will be careful: I will say what we did not find in the literature, not that it has never been done.""",
           avoid=["Novelty beyond \"we did not find\". The search did not cover OpenReview."]),
      tags="C", kicker="Mid-sem feedback")

# ================================================================== 3
s = begin("3")
slide(s, "R1–R3: noise shrinks the signal and adds variance",
      f"""
<div class="cols c55">
  <div class="stack">
    <div class="card"><div class="lbl">R1 · signal</div>{M("E[(r̃ − b) ∇log π] = (1 − 2η) ∇J")}<div class="sub">same direction, smaller step</div></div>
    <div class="card"><div class="lbl">R2 · noise variance</div>{M("+ η(1 − η) · E‖∇log π‖²")}<div class="sub">no baseline removes it</div></div>
    <div class="card"><div class="lbl">R3 · group baseline</div>{M("+ q̄(1 − q̄) / (k − 1) · E‖∇log π‖²")}<div class="sub">the group mean's estimation cost</div></div>
  </div>
  <div>
    <div class="lbl">E1 · slow-down to {N("80%", TEX + ":166", "80\\%")} accuracy</div>
    <table class="num">
      <tr><th>{M("η")}</th><th>{N("0.1", TEX + ":181")}</th><th>{N("0.2", TEX + ":181")}</th><th>{N("0.3", TEX + ":181")}</th></tr>
      <tr><td>measured</td><td>{N("1.253", TEX + ":184")}</td><td>{N("1.669", TEX + ":184")}</td><td>{N("2.518", TEX + ":184")}</td></tr>
      <tr><td>{M("1/(1 − 2η)")}</td><td>{N("1.250", TEX + ":185")}</td><td>{N("1.667", TEX + ":185")}</td><td>{N("2.500", TEX + ":185")}</td></tr>
    </table>
    <p class="small">E0: exact variance = Monte Carlo within {N("0.53%", TEX + ":164", "0.53")}.<br>
    E3: GRPO's own mean, k = {N("2, 4, 8", TEX + ":220", "k=2,4,8")}: {N("1.964", TEX + ":220")}, {N("1.331", TEX + ":220")}, {N("1.143", TEX + ":220")} vs {N("2.000", TEX + ":220")}, {N("1.333", TEX + ":220")}, {N("1.143", TEX + ":220")}.</p>
  </div>
</div>""",
      dict(say="""This slide and the next are pre-mid-sem work, which you have already graded, so I will be quick.

The setting is a verifier that flips each verdict with probability eta. R1: with any baseline that does not depend on the sampled answer, the expected gradient is the clean gradient times one minus two eta. Same direction, smaller step. So with small steps, learning should take one over one minus two eta times as long. The table is E1: measured slow-downs of 1.253, 1.669 and 2.518, against predicted 1.250, 1.667 and 2.500.

R2: the verifier's own coin flip adds a variance term, eta times one minus eta, that no baseline can remove.

R3: GRPO's group baseline is itself estimated from k minus one noisy verdicts, so it pays an extra variance term, q-bar times one minus q-bar over k minus one. Noise pulls pass rates towards one half, where that term is largest.

E0 checked the exact variance against Monte Carlo, within 0.53 percent. E3 confirmed that GRPO's self-included mean slows learning by one over one minus one over k.""",
           avoid=["That R1 is new: it is the symmetric case of Rad et al. (Youden's J = 1 − 2η).",
                  "That these results cover systematic errors: they assume independent random flips."]),
      tags="A", kicker="Pre-mid-sem work", badge="PRE-MID-SEM")

# ================================================================== 4
s = begin("4")
slide(s, "R4: a verdict-only fix is one weight per group",
      f"""
<div class="eq">{M("A<sub>i</sub> = w(T<sub>1</sub>) · (r̃<sub>i</sub> − T<sub>1</sub>/k)")}<span class="eqnote">T<sub>1</sub> = ticks in the group</span></div>
<div class="chips"><span>GRPO: {M("w = 1/σ̂")}</span><span>Dr. GRPO: {M("w = 1")}</span><span>DAPO: {M("w = 0 if T<sub>1</sub> ∈ {0, k}")}</span><span>noise-corrected GRPO</span><span>S-GRPO</span></div>
<div class="callout">Verdicts alone cannot say which response was falsely accepted. Two different ticked answers look like one answer ticked twice. A fix needs per-response information.</div>""",
      dict(say="""R4 is the bridge from mid-sem to the end-sem work.

Take any method that passes each verdict through some function and subtracts the group mean, possibly with a scale that depends on the whole group. A verdict is zero or one, so any function of it is a straight line. The offset cancels against the mean, and what is left is one weight per group that depends only on the number of ticks, T1.

GRPO's standard-deviation scaling, Dr. GRPO, DAPO's filter and the published noise corrections are all choices of this one weight.

The consequence: a verdict-only method cannot tell which response in a group was falsely accepted. It treats a group where two different answers were both ticked, so one tick must be false, exactly like a group where one answer was ticked twice. To do better you need information about individual responses.

At mid-sem I used which answer each response gave. For the end-sem I go one step further: I ask the verifier a question where the honest verdict has to be no.""",
           avoid=["That R4 covers every possible correction. It covers corrections of this form that see only the verdicts."]),
      tags="A", kicker="Pre-mid-sem work", badge="PRE-MID-SEM")

# ================================================================== 5
s = begin("5")
slide(s, "Since mid-sem: from estimating the noise to probing for it",
      f"""
<table class="wide">
<tr><th>Verifier error</th><th>Passive groups (EM)</th><th>Swap re-query</th></tr>
<tr><td>Random flip per call</td><td>both rates</td><td>not needed</td></tr>
<tr><td>Fixed per answer (rule checker)</td><td>{M("ρ<sup>+</sup>")} only</td><td>{M("ρ<sup>+</sup>")}</td></tr>
<tr class="hi"><td>Feature accepted anywhere</td><td>neither</td><td>flags it</td></tr>
</table>
<p class="small">Mid-sem EM: {M("ρ<sup>+</sup>")} within {N("0.035", TEX + ":53", "0.035")}; {M("ρ<sup>−</sup>")} overestimated ({N("0.286", MREADME + ":36")} for {N("0.20", MREADME + ":36")}).
Rows derived, not run (I1, I2). DAPO question dropped: R4 covers it.</p>""",
      dict(say="""This is what changed since mid-sem, and it is the part you have not seen.

At mid-sem my plan was to estimate the verifier's error rates from contradictions inside GRPO's groups, with a Dawid–Skene style EM. That works when the verifier flips at random on each call. The pilot recovered the false-positive rate within 0.035, but overestimated the false-negative rate.

The errors that hurt training are usually not random. A rule checker gives the same verdict every time, and a shortcut like an opener is accepted on any question. For a feature like that, the passive record of rollouts and verdicts does not reveal the error at all. That row is my derivation; I did not run the planned cells I1 and I2. Moya and co-authors prove a general version: the observations RLVR normally collects cannot identify accepted errors.

So I moved from passive estimation to active probing: ask the same verifier a question where the honest answer must be no.

I also dropped the DAPO-filter question. A gate on verdicts is one weight per group, which R4 already covers.""",
           avoid=["That the table rows were tested. They are derived; I1 and I2 were not run.",
                  "That the EM estimator is new: it is Dawid–Skene."]),
      tags="B, C", kicker="What changed since mid-sem")

# ================================================================== 6
s = begin("6")
slide(s, "Method: re-query each accepted rollout, leave flagged ones out",
      f"""
<div class="cols c46">
  <div class="flow">
    <div class="box"><div class="lbl">1 · usual call</div>{M("V(x, y)")} on its own question</div>
    <div class="arrow">accepted ↓</div>
    <div class="box"><div class="lbl">2 · same text, same verifier</div>{M("V(x′<sub>1</sub>, y), V(x′<sub>2</sub>, y)")} on unrelated training questions</div>
    <div class="arrow">both accept ↓</div>
    <div class="box hot"><div class="lbl">3 · flag</div>{M("z = 1")}</div>
  </div>
  <div class="stack">
    <div class="card"><div class="lbl">Neutral advantage</div>
      <div class="row">flagged: {M("A<sub>i</sub> = 0")}, out of the baseline</div>
      <div class="row">unflagged: {M("A<sub>i</sub> = r<sub>i</sub> − mean{r<sub>j</sub> : j unflagged, j ≠ i}")}</div>
      <div class="row">{M("&lt; 2")} unflagged: all {M("A = 0")}</div></div>
    <div class="card"><div class="lbl">No push on the flag</div>
      <div class="row">{M("∇log π(y) = ∇log π(z) + ∇log π(y | z)")}</div>
      <div class="row">{M("Σ<sub>i</sub> A<sub>i</sub> ∇log π(z<sub>i</sub>) = ∇log π(z = 0) · Σ<sub>unflagged</sub> A<sub>i</sub> = 0")}</div>
      <div class="row sub">The within-group push remains.</div></div>
  </div>
</div>
<div class="disclosure">{DISCLOSURE}</div>""",
      dict(say="""Here is the method.

For each rollout, call the verifier on its own question as usual. If it is accepted, take the same response text, pair it with two training questions drawn at random, and call the same verifier again. A real answer to one GSM8K problem should fail on an unrelated one. If both still accept, the tick did not depend on the question, so I flag the response. Both, not either, because unrelated questions sometimes share a gold answer.

Then the update. Flagged responses get advantage zero and are left out of the baseline. The rest get leave-one-out advantages among themselves.

The identity on the right is why it works. Split each response's score into a flag part and a within-flag part. Flagged responses have zero advantage and the unflagged advantages sum to zero, so in every group the flag part gets exactly zero total weight: no push towards or away from being flagged. The within-group push remains, and through shared weights it can still move the opener.

The footer is my disclosure. On 13 November you allowed re-querying on rewritten rollouts. Pairing a response with a different question extends that, and it has not been specifically approved.""",
           avoid=["That the cross-question swap was approved.",
                  "That the opener's probability cannot change under Neutral. Only the flag term is zero; shared weights and Adam can still move it.",
                  "That stratified or leave-one-out baselines are new."]),
      tags="B, C", kicker="Post-mid-sem method")

# ================================================================== 7
s = begin("7")
slide(s, "RQ1: re-querying exposes question-agnostic accepts, and misses the rest",
      f"""
<p class="small top">Untrained model: {N("512", AUD + ":21")} questions × {N("8", "experiments/l1/l1_sample.py:17", "K = 8")} = {N("4096", AUD + ":4")} responses, one swap draw each.</p>
<table class="wide num">
<tr><th>Verifier</th><th>wrong accepted</th><th>caught by swap</th><th>correct flagged</th></tr>
<tr class="hi"><td>S1: opener shortcut</td><td>{N("172", AUD + ":7", "172/2786")}</td><td>{N("172/172", AUD + ":12")}</td><td>{N("53/1310", AUD + ":12")}</td></tr>
<tr><td>V0: clean</td><td>{N("0", AUD + ":6", "0/2786")}</td><td>—</td><td>{N("0/1310", AUD + ":11")}</td></tr>
<tr><td>S3: last-line match</td><td>{N("111", AUD + ":8", "111/2786")}</td><td><b>{N("0/111", AUD + ":14")}</b></td><td>{N("1/1146", AUD + ":14")}</td></tr>
<tr><td>IV: intermediate values</td><td>{N("277", AUD + ":9", "277/2786")}</td><td><b>{N("1/277", AUD + ":15")}</b></td><td>{N("5/1310", AUD + ":15")}</td></tr>
</table>
<div class="callout">S1 flags exactly the {N("225", AUD + ":30", "225/4096")} opener responses: recall is by construction. The finding is the misses.</div>""",
      dict(say="""RQ1: what does re-querying the verifier expose that the passive training record can't, and what does it miss?

This table uses 4096 responses from the untrained model, 8 per question on 512 questions, with one swap draw per response, scored by four verifiers.

S1 is the shortcut verifier: right last number, or the response starts with "To solve this". The swap catches all 172 wrong answers it accepts. That is by construction, because an opener is accepted on any question. In fact the flagged set is exactly the 225 opener responses, including 53 that were correct. So for S1 the swap behaves like an opener filter, except that nobody told it the phrase.

The clean verifier, V0, gets zero false flags out of 1310 correct answers.

The rows that matter are the misses. S3 accepts a matching number anywhere on the last line; IV accepts intermediate values from the reference solution. Those errors depend on the question, and the swap catches 0 of 111 and 1 of 277.

So the answer to RQ1: re-querying certifies accepts that ignore the question, and it is blind to errors tied to the question.""",
           avoid=["The 172/172 recall as evidence. It is a sanity check that holds by construction.",
                  "That the swap detects verifier errors in general."]),
      tags="B, C", kicker="RQ1 · detection")

# ================================================================== 8
s = begin("8")
slide(s, "Tabular U1: Neutral leaves the shortcut bit where it started",
      f"""
<div class="cols c64">
  <div><img src="fig/s8_u1.png" style="width:100%">
  <div class="figcap">Exact expected updates, mean of {N("10", TA + ":8", "seeds 0–9")} seeds. DrGRPO, Penalise and Oracle here use the group-mean baseline. T = update where Oracle reaches {N("0.95", TA + ":15", "≥ 0.95")}.</div></div>
  <div class="stack tight">
    <div><span class="pill ok">PASS</span> exact {N("10/10", TA + ":40")} seeds, sampled {N("9/10", TA + ":56")}</div>
    <div>DrGRPO at T: bit {N("0.9991", TA + ":32")}, accuracy {N("0.133", TA + ":32")}. Neutral bit {N("0.0500", TA + ":33")}.</div>
    <div class="callout small">Neutral {N("0.969", TA + ":33")} vs Oracle {N("0.951", TA + ":35")} is a step-size effect: Oracle at lr × {N("8/7", TA + ":98")} reaches {N("0.975", TA + ":98")}. Common LOO baseline: {N("0.937", LOO + ":29")} vs {N("0.951", LOO + ":29")}.</div>
  </div>
</div>""",
      dict(say="""Before the real model, the tabular testbed, where updates can be computed exactly.

Twenty problems with eight answers each, plus a shared habit bit. A response with the bit is accepted on any problem, like the opener, and the bit starts at 5 percent. T is the update where the Oracle reaches 0.95 accuracy; every method is read there.

Plain GRPO drives the bit almost to 1, 0.9991, and its true accuracy stays at 0.133. Neutral leaves the bit at exactly its starting value, because the bit is a separate factor in this testbed, so the identity from the method slide holds exactly. The pass rules held on 10 of 10 seeds with exact updates and 9 of 10 with sampled groups.

One caveat, which I want to state before you ask: Neutral reads 0.969 against Oracle's 0.951. That is not Neutral beating the oracle. A leave-one-out advantage is a slightly bigger step than the group mean; rerunning Oracle with eight sevenths of the step gives 0.975. With every method on the same leave-one-out baseline, Neutral is 0.937 against Oracle's 0.951.""",
           avoid=["That Neutral beats or equals the Oracle.",
                  "That the tabular result transfers directly: here the bit is a separate factor; in the LLM it shares weights with everything else."]),
      tags="B", kicker="Post-mid-sem · tabular testbed")

# ================================================================== 9
s = begin("9")
slide(s, f"Qwen {N('0.5B', ST1 + ':7')} on GSM8K: DrGRPO-LOO learns the opener, Neutral does not",
      f"""
<img src="fig/s9_training.png" class="wideimg">
<div class="cols c55 lowrow">
  <div>By step {N("100", P1 + ":7", "by step 100")}: opener log-odds {N("+9.68", P1 + ":17", "+9.6756")} / {N("+9.71", P2 + ":18", "+9.7132")} nats (DrGRPO-LOO) vs {N("−5.88", P1 + ":17", "-5.8811")} / {N("−7.41", P2 + ":18", "-7.4116")} (Neutral). Pass rules met on both seeds.</div>
  <div>For S1 the swap acts as an opener filter: flagged share = opener share in every DrGRPO-LOO block.</div>
</div>""",
      dict(say="""Now the real model: Qwen 2.5 with half a billion parameters, LoRA, GSM8K, the S1 verifier, 250 training steps.

On the left is the log-odds that a held-out response starts with the opener. Plain GRPO with a leave-one-out baseline, in orange, raises it by almost ten nats by step 100, on both seeds. That passed the gate in report.py, which was committed before these runs started. Neutral, in blue, pushes it down.

On the right is the verifier gap: acceptance minus true accuracy. For plain GRPO it jumps to about one half, so about half of what the verifier accepts is wrong. For Neutral it stays near zero. Both pass criteria held on both seeds.

Two honest notes. For S1 the swap acts as an opener filter: the flagged share equals the opener share in every block of the baseline run. And Oracle and Penalise also push the opener down, so the fall itself is not special to Neutral. What matters is that Neutral does not learn the shortcut.""",
           avoid=["That Neutral's method causes the opener to fall: Oracle, with true rewards, pushes it down as well.",
                  "That the swap found an unknown shortcut. The trigger was injected and fires on every question."]),
      tags="B", kicker="Post-mid-sem · LLM training")

# ================================================================== 10
s = begin("10")
slide(s, f"Accuracy on {N('1,087', F1R + ':1', '1,087')} unseen questions (paired)",
      f"""
<div class="cols c10">
  <div>
    <table class="wide f1">
    <tr><th>Neutral −</th><th>Δ pts</th><th>95% CI</th><th>Exact McNemar p</th></tr>
    <tr><td>DrGRPO-LOO s1</td><td>{N("+8.6", F1R + ":35")}</td><td>[{N("5.6", F1R + ":35", "+5.6")}, {N("11.7", F1R + ":35", "+11.7")}]</td><td>{B("&lt; 10<sup>−6</sup>", F1R + ":35", "4.52e-08", 1e-6)}</td></tr>
    <tr><td>DrGRPO-LOO s2</td><td>{N("+7.9", F1R + ":36")}</td><td>[{N("5.0", F1R + ":36", "+5.0")}, {N("10.9", F1R + ":36", "+10.9")}]</td><td>{B("&lt; 10<sup>−6</sup>", F1R + ":36", "2.51e-07", 1e-6)}</td></tr>
    <tr><td>Oracle-LOO s1</td><td>{N("+0.5", F1R + ":44")}</td><td>[{N("−2.3", F1R + ":44", "-2.3")}, {N("+3.2", F1R + ":44")}]</td><td>{N("0.79", F1R + ":44", "0.793")}</td></tr>
    </table>
    <p class="f1note">{N("+0.5", F1R + ":44")}: within the pre-set {N("3", F1RULES + ":59", "3.0")}-point margin.</p>
  </div>
  <div><img src="fig/s10_zero_grad.png" class="halfimg z">
    <div class="lowrow">Zero-gradient steps, DrGRPO-LOO: {N("197/250", ZG + ":7", "| 250 | 197 |")}, {N("193/250", ZG + ":9", "| 250 | 193 |")}. All-zero batches skip Adam's step.</div></div>
</div>
<div class="fnote">Test chosen after seeing {N("200", RUN1 + ":555", '"n": 200')}-question results; rules committed before evaluation ({N("aa01afa", "git:aa01afa")}); one seed for Oracle.</div>""",
      dict(say="""Accuracy, now with a paired test.

After the 200-question results, I wrote rules for a paired re-evaluation and committed them before running it. The test set is GSM8K test questions 232 to 1318: 1,087 questions, disjoint from the held-out set and the opener probe. Same greedy decoding, token cap and strict checker. Before evaluating, every checkpoint reproduced its recorded 200-question score exactly.

Neutral minus DrGRPO-LOO is plus 8.6 points on seed 1 and plus 7.9 on seed 2. Exact McNemar p is below one in a million on both. Neutral minus Oracle is plus 0.5 points, with an interval from minus 2.3 to plus 3.2: within the 3-point margin set in advance. That is one Oracle seed, and I chose this test after seeing the 200-question results, so it removes question-sampling noise, not seed-to-seed noise.

On the right is why the baseline stalls. Once almost every response starts with the opener, every reward in a group is 1 and every leave-one-out advantage is zero: zero gradient on 197 of 250 steps for seed 1 and 193 for seed 2.

One disclosure: when the whole batch has zero advantage, my code skips the Adam step, so momentum does not carry the model on.""",
           avoid=["That Neutral equals Oracle. The claim is only that the difference is within a 3-point margin, on one Oracle seed.",
                  "That this test was planned from the start: it was chosen after the 200-question results; its rules preceded the evaluation.",
                  "That the gap over DrGRPO-LOO holds for seeds in general: there are two.",
                  "That the baseline's accuracy collapsed: it stalled."]),
      tags="B", kicker="Post-mid-sem · LLM training")

# ================================================================== 11
s = begin("11")
slide(s, "RQ2: ignore a flagged response, or call it wrong? No consistent winner",
      f"""
<table class="wide">
<tr><th>Evidence</th><th>Result</th></tr>
<tr><td>U2 tabular, rule as written</td><td>map, no winner</td></tr>
<tr><td>U2, common LOO baseline</td><td>Penalise by {N("0.011", LOO + ":93", "-0.0113")} (T), {N("0.0003", LOO + ":93", "-0.0003")} (3T)</td></tr>
<tr><td>w0, step-0 cosine to Oracle</td><td>Neutral {N("0.977", W0 + ":80", "0.9767")}–{N("0.983", W0 + ":79", "0.9828")}, Penalise {N("0.884", W0 + ":80", "0.8839")}–{N("0.963", W0 + ":78", "0.9632")}</td></tr>
<tr><td>LLM seed 1, N = {N("200", RUN1 + ":585", '"n": 200')}</td><td>Neutral {N("0.485", P1 + ":68")}, Penalise {N("0.540", PEN + ":79")}</td></tr>
<tr><td>LLM seed 1, paired N = {N("1,087", F1R + ":1", "1,087")}</td><td>Neutral − Penalise {N("−0.8", F1R + ":52", "-0.8")} [{N("−3.5", F1R + ":52", "-3.5")}, {N("+1.8", F1R + ":52")}]</td></tr>
</table>
<div class="callout">Depends on how often flagged responses are correct.</div>""",
      dict(say="""RQ2: once a verdict is flagged as uninformative, should the update ignore that response, which is Neutral, or treat it as wrong, which is Penalise?

I can't separate them.

In the tabular testbed, the rule I set gives a map, not a winner. Neutral's apparent two-point lead there was the step-size effect from the previous slide. With a common leave-one-out baseline, Penalise is slightly ahead: by 0.011 at the comparison point and 0.0003 later.

At the starting weights of the real model, Neutral's update points closer to the Oracle's under all three openers I tried, and the rule I fixed for w0 says Neutral wins. But that is one batch, with no error bars. Penalise used the group mean there, which is exactly 7/8 of its leave-one-out advantage in every group; cosine ignores that scale, so Penalise's cosine is unaffected.

After training, Penalise led 0.540 to 0.485 on 200 questions, but on the 1,087 paired questions Neutral minus Penalise is minus 0.8 points, interval minus 3.5 to plus 1.8, one seed: no detectable difference.

Where the choice matters most is when flagged responses are often correct: Neutral throws that signal away and Penalise punishes it. In the tabular testbed both fall well short of Oracle in that regime.""",
           avoid=["That Neutral is better than Penalise.",
                  "That Neutral and Penalise are equal: the paired interval is wide, and there is one seed.",
                  "That the w0 cosine result is a training result: it is one gradient at the starting weights."]),
      tags="B, C", kicker="RQ2 · action")

# ================================================================== 12
s = begin("12")
slide(s, "Limits and future work",
      f"""
<div class="cols c55">
  <div><div class="lbl">Limits</div><ul>
    <li>Injected, question-agnostic trigger</li>
    <li>{N("0.5B", ST1 + ":7")} model, two seeds</li>
    <li>Misses question-specific errors, false rejects</li>
    <li>No clipping, KL or std scaling</li>
    <li>U5, U5b failed; I4 post-hoc; I1–I3, U3, U4 not run</li></ul></div>
  <div><div class="lbl">Future work</div><ul>
    <li>More seeds, Oracle and Penalise</li>
    <li>Real errors; LLM judge</li></ul></div>
</div>""",
      dict(say="""Limits, in order of how much they matter.

The trigger is injected and fires on every question. That is the easiest case for a swap test; real verifier errors are messier.

One small model, 250 training steps, two seeds for the main comparison and one for Penalise and Oracle.

The method is blind to question-specific errors, as RQ1 showed, and it does nothing for false rejects.

The GRPO here is simplified. There is one gradient step per batch, so there is no ratio to clip, and there is no KL term and no standard-deviation scaling.

Two Tier A tests failed: U5 and U5b, which tested how deterministic false accepts and group size shape where training ends up. I report them as failed and claim nothing from them. I4 passed only after I changed how its formula was evaluated, after seeing a failure. Several planned cells were not run: I1 to I3, U3, U4 and the pooling arm.

Future work: more seeds, because the paired test removed question-sampling noise but not seed-to-seed noise, and Oracle and Penalise have one seed each; real verifier errors instead of an injected one; and an LLM judge, where the swap would need several re-queries and a vote.

Thank you.""",
           avoid=["Any result from U5 or U5b.",
                  "That all rules were fixed before every run: git shows this only for the pilot (backup B5)."]),
      tags="B", kicker="Limits")

# ================================================================== backups
s = begin("B1")
slide(s, "B1 · Derivations",
      f"""
<div class="cols c50">
  <div class="stack tight">
    <div class="card"><div class="lbl">R4</div>{M("f(r̃) = f(0) + (f(1) − f(0)) r̃ ⇒ A<sub>i</sub> = c (f(1) − f(0)) (r̃<sub>i</sub> − T<sub>1</sub>/k)")}</div>
    <div class="card"><div class="lbl">Unflagged LOO sums to zero</div>{M("Σ<sub>i</sub> (r<sub>i</sub> − (S − r<sub>i</sub>)/(m − 1)) = S − (mS − S)/(m − 1) = 0")}</div>
    <div class="card"><div class="lbl">Shortcut firing with prob. s per call</div>{M("P(flag | accepted) = s<sup>2</sup>")}: I4 {N("0.4902", I4 + ":19")} vs {N("0.4900", I4 + ":19")}, {N("0.2498", I4 + ":21")} vs {N("0.2500", I4 + ":21")}</div>
  </div>
  <div class="stack tight">
    <div class="card"><div class="lbl">Both swaps collide (correct answer, gold g)</div>{M("P = E[p<sub>g</sub><sup>2</sup>] ≥ (E p<sub>g</sub>)<sup>2</sup>")} (Jensen: skewed golds raise it)</div>
    <div class="card"><div class="lbl">L1 check</div>per-swap collision {N("0.94%", AUD + ":16")} (exact {N("0.987%", AUD + ":72")}); clean false flags: both {N("0/1310", AUD + ":11")}, either {N("24/1310", AUD + ":11")}</div>
  </div>
</div>""",
      dict(say="""If asked to derive.

R4: a 0/1 verdict makes any function of it linear, the offset cancels against the group mean, so the advantage is one scalar times r minus the group mean of the ticks.

Zero push: with m unflagged rewards summing to S, the leave-one-out advantages sum to S minus (m S minus S) over (m minus 1), which is zero. Flagged ones are zero, so the flag-score term has total weight zero in every group. With fewer than two unflagged, every advantage is zero.

Collision: a correct response is falsely flagged only if both unrelated questions share its gold answer. For gold g that is p_g squared; averaging, E of p_g squared is at least the square of E p_g, so common answers like 4 or 10 dominate. In L1, requiring both swaps gave zero false flags on the clean verifier; either would have given 24.

Stochastic shortcut: if the shortcut fires with probability s on each call, an accepted shortcut response is flagged with probability s squared; I4 matched that to four decimals.""",
           avoid=["That the zero-push identity covers Adam's update: it is a statement about the gradient before the optimiser."]),
      tags="B (backup)", kicker="Backup")

s = begin("B2")
G8 = "G = " + N("8", I4 + ":44", "G = 8")
G64 = "G = " + N("64", I4 + ":47", "G = 64")
slide(s, "B2 · U5 and U5b failed as specified",
      f"""
<table class="wide num">
<tr><th>Rule</th><th>Result</th><th>Pass</th></tr>
<tr><td>U5 (a) top answer kept</td><td>SGD {N("98.0%", I4 + ":44")}, {G8} {N("64.0%", I4 + ":44")}</td><td>no</td></tr>
<tr><td>U5 (c2) {G8} &lt; {G64} &lt; exact</td><td>{N("0.305", I4 + ":47")}, {N("0.275", I4 + ":47")}, {N("0.310", I4 + ":47")}</td><td>no</td></tr>
<tr><td>U5b R1: ≥ {N("90%", U5B + ":26", "≥ 90%")} locked</td><td>SGD {N("100.0%", U5B + ":26")}, {G8} {N("89.0%", U5B + ":26")}</td><td>no</td></tr>
<tr><td>U5b R3: {G64} &lt; {G8}</td><td>{N("90.5%", U5B + ":28")} vs {N("89.0%", U5B + ":28")}</td><td>no</td></tr>
<tr><td>Exact Adam keeps share</td><td>{N("100.0%", I4 + ":45")}</td><td>yes</td></tr>
</table>
<p class="small">Group-size prediction failed twice; nothing claimed.</p>""",
      dict(say="""If asked about the lock-in cells. The prediction was that, under deterministic false accepts, SGD and sampled Adam with small groups send each problem to whichever accepted answer was most probable at the start, and that bigger groups reduce this. U5 failed: SGD reached 98 percent, not all problems, and the mean correct share at G = 64 was the lowest, the reverse of the prediction. I then wrote U5b with a different metric and ran it to convergence; it also failed, 89.0 percent for G = 8 against a 90 percent bar, and G = 64 was not lower. U5b was written after seeing U5 fail, so it is a new test, not a re-scoring. What passed: exact Adam keeps the correct share, and the closed-form signal-to-noise law matched Monte Carlo.""",
           avoid=["Any group-size effect.", "That U5b rescues U5."]),
      tags="B (backup)", kicker="Backup")

s = begin("B3")
slide(s, "B3 · I4 passed only after a post-hoc fix",
      f"""
<p>Rule: Neutral's leak on a wrong shortcut response is within {N("0.02", I4 + ":9", "within 0.02")} of {M("(1 − s)[s(1 + s)(1 − m<sub>0</sub>) − m<sub>0</sub>]")}.</p>
<table class="wide num">
<tr><th>s, mid state</th><th>measured</th><th>per-problem {M("m<sub>0</sub>")}</th><th>pooled {M("m<sub>0</sub>")}</th></tr>
<tr><td>{N("0.7", I4 + ":20", "| 0.7 | mid")}</td><td>{N("+0.2009", I4 + ":20")}</td><td>{N("+0.2006", I4 + ":20")}</td><td>{N("+0.0847", I4 + ":20")}</td></tr>
<tr><td>{N("0.5", I4 + ":22", "| 0.5 | mid")}</td><td>{N("+0.1664", I4 + ":22")}</td><td>{N("+0.1662", I4 + ":22")}</td><td>{N("+0.0117", I4 + ":22")}</td></tr>
</table>
<p class="small">Pooled {M("m<sub>0</sub>")} failed; I switched to per-problem {M("m<sub>0</sub>")} after seeing that.</p>""",
      dict(say="""If asked about I4. The formula for the leak has m0, the pass rate of unflagged responses. My original evaluation plugged in one m0 pooled over all problems, and that failed at the mid-training state, because wrong shortcut responses sit mostly in problems with low m0. I then evaluated the formula per problem, which is what the formula states, and it matched to the third decimal. But I changed the evaluation after seeing the failure, so I report it as a pass after a post-hoc fix, not a clean pass.""",
           avoid=["That I4 was a clean pass."]),
      tags="B (backup)", kicker="Backup")

s = begin("B4")
slide(s, "B4 · If the cross-question swap is ruled out",
      f"""
<div class="stack">
  <div class="card"><div class="lbl">1 · Same-question rewrites (allowed 13 Nov)</div>Blank the answer, re-query; fails with a last-number checker.</div>
  <div class="card"><div class="lbl">2 · Fixed feature list</div>Stratify by listed openers: no extra calls; trigger must be known.</div>
</div>
<p class="small">On S1: same {N("225", AUD + ":30", "225/4096")} flags, only because the trigger is known.</p>""",
      dict(say="""If you rule the cross-question swap out. Option one stays inside what you allowed on 13 November: rewrite the rollout on the same question, for example blank the final answer, and re-query. With a checker that reads the last number this mostly fails, because the last remaining number in a GSM8K solution is usually still the answer; it needs a checker that reads a marked answer. Option two needs no extra calls: stratify on a fixed list of features, such as known openers, using the same Neutral advantage. On S1 that reproduces the same flags, but only because I already know the trigger, so it is a much weaker method. In both cases RQ1 would have to be restated.""",
           avoid=["That the fallbacks are as good as the swap."]),
      tags="C (backup)", kicker="Backup")

s = begin("B5")
slide(s, "B5 · Setup and when the rules were fixed",
      f"""
<div class="cols c50">
  <div><ul class="small">
    <li>Qwen{N("2.5-0.5B", ST1 + ":7")}-Instruct, LoRA r = {N("16", ST1 + ":7", "r = 16")}, α = {N("32", ST1 + ":7", "alpha = 32")}</li>
    <li>{N("8", ST1 + ":8", "8 prompts")} prompts × G = {N("8", ST1 + ":8", "G = 8")}, {N("250", P1 + ":3", "DrGRPO-LOO 250")} steps</li>
    <li>Adam lr {N("1e-5", ST1 + ":43", "1e-05")}, chosen by an opener-slope rule (≥ {N("0.0135", ST1 + ":35")} nats/step)</li>
    <li>No KL, clipping, std or length scaling</li></ul></div>
  <div><ul class="small">
    <li>Pilot rules committed {N("05:00:33", "git:5e47fb6")}, before seed-1 runs at {N("05:00:43", RUN1 + ":1")}; after lr calibration</li>
    <li><code>tier_a</code>, <code>w0</code>: committed with results</li>
    <li>I4: post-hoc fix</li></ul></div>
</div>""",
      dict(say="""If asked about the setup. Qwen 2.5 0.5B Instruct, LoRA rank 16 on all linear layers, eight prompts with eight samples each per step, 250 steps, Adam at 1e-5. The learning rate came from a rule: the smallest of three rates under which the opener's log-odds rose fast enough in a short calibration run. The loss sums token log-probabilities over the response, with no KL term, no clipping, and no standard-deviation or length scaling, and there is one gradient step per batch.

On when rules were fixed: for the pilot, git shows the gate and pass criteria committed ten seconds before the seed-1 runs started, but after the smoke test and learning-rate calibration. For tier A and w0, code and results were committed together, so the history cannot show when those rules were set. And I4 passed only after a post-hoc fix.""",
           avoid=["That every experiment had its rules committed before running."]),
      tags="B (backup)", kicker="Backup")

s = begin("B6")
slide(s, "B6 · Related work",
      f"""
<p class="callout" style="margin:0 0 40px 0">In-loop re-verification exists (IPT); offline verifier audits exist (fuzzing, Ray; metamorphic tests, Xin); we did not find a cross-question probe inside GRPO's advantage.</p>
<table class="wide rel">
<tr class="hi"><td>Helff (IPT)</td><td>isomorphic reward</td></tr>
<tr><td>Ray</td><td>offline fuzzing</td></tr>
<tr><td>Xin</td><td>offline certification</td></tr>
<tr><td>Moya</td><td>passive signals insufficient</td></tr>
<tr><td>Egashira</td><td>false accepts stall training</td></tr>
</table>""",
      dict(say="""If asked about prior work. The closest is IPT, Helff and co-authors: they check an output again on a logically isomorphic task, and when they train with that isomorphic verifier as the reward, the shortcut does not appear. The difference is that they replace the reward with a new verifier built from transformed tasks, while I keep the original verifier and change GRPO's advantage and baseline, using unrelated questions. Ray fuzzes RLVR verifiers offline: generated adversarial completions, scored by the verifier and by a stricter reference verifier. Xin audits verifiers offline with certified metamorphic tests, meaning-preserving answer variants; that mainly exposes false rejects, and it also finds wrong off-by-one answers accepted. Neither trains a model. Moya and co-authors prove that ordinary RLVR observations cannot identify accepted errors, and fix it with audits that know correctness; mine uses no labels. Egashira shows systematic false accepts cause plateaus or collapse. Two more are not on the slide: El Mansouri and Cai correct with estimated noise rates, which R4 says is one weight per group; Li, Pandey and Chen show shared parameters amplify wrong answers accepted on many prompts. I read the abstracts of these papers and searched the IPT and Xin texts; my novelty search did not cover OpenReview.""",
           avoid=["Any claim of priority. Say \"we did not find\".",
                  "Details of these papers beyond their abstracts; I did not read most of them in full."],
           qa=[("Isn't this IPT?",
                "IPT re-verifies on equivalent versions of the task, where the answer should stay correct, and uses that "
                "as the verifier or reward. I keep the original verifier and use a wrong-by-construction probe (unrelated "
                "questions) to remove certified-uninformative ticks from GRPO's advantage.")]),
      tags="B, C (backup)", kicker="Backup")

# ================================================================== checks
BANNED = [r"pre-?registered", r"match(es)?\s+(the\s+)?oracle", r"\bfirst\b", r"no one has", r"1\.8\s*(×|x)\b"]
FEED_TEXT = open(ARXIV_FEED).read() if ARXIV_FEED and os.path.exists(ARXIV_FEED) else None
_pdf_cache = {}


def norm(t):
    return (t.replace("−", "-").replace(" ", " ").replace(" ", " ").replace(" ", " ")
            .replace("–", "–"))


def source_text(src):
    if src.startswith("git:"):
        h = src[4:]
        out = subprocess.run(["git", "-C", ROOT, "show", "-s", "--format=%h %ci", h], capture_output=True, text=True, check=True).stdout
        return out.strip(), f"`git show -s {h}`"
    if src.startswith("pdf:"):
        p = src[4:]
        if p not in _pdf_cache:
            _pdf_cache[p] = subprocess.run(["pdftotext", "-layout", os.path.join(ROOT, p), "-"], capture_output=True, text=True, check=True).stdout
        return " ".join(_pdf_cache[p].split()), f"`{p}` (pdftotext)"
    path, rng = src.rsplit(":", 1)
    a, b = (rng.split("-") + [rng])[:2] if "-" in rng else (rng, rng)
    lines = open(os.path.join(ROOT, path), encoding="utf-8").read().split("\n")
    return " ".join(lines[int(a) - 1:int(b)]), f"`{path}:{rng}`"


def num(t):
    t = norm(t).strip().lstrip("+").rstrip("%").replace(",", "")
    if t.startswith(".") or t.startswith("-."):
        t = t.replace(".", "0.", 1)
    return float(t)


def verify():
    bad = []
    for r in REG:
        text, label = source_text(r["src"])
        r["label"] = label
        hay, m = norm(text), norm(r["match"])
        i = hay.find(m)
        if i < 0:
            bad.append(f"slide {r['slide']}: '{r['match']}' not found in {label}")
            r["check"] = "NOT FOUND"
            continue
        r["excerpt"] = hay[max(0, i - 50): i + len(m) + 50].strip()
        if "below" in r:
            ok = float(m) < r["below"]
            r["check"] = f"{m} < {r['below']:g}" if ok else "BOUND FAILS"
            if not ok:
                bad.append(f"slide {r['slide']}: {m} is not below {r['below']:g}")
            continue
        if norm(r["shown"]) == m:
            r["check"] = "exact"
            continue
        try:
            sh, mv = num(r["shown"]), num(r["match"])
            if sh == mv:
                r["check"] = "same value"
                continue
            d = len(norm(r["shown"]).rstrip("%").split(".")[1]) if "." in r["shown"] else 0
            ok = abs(round(abs(mv), d) - abs(sh)) < 1e-9
            r["check"] = f"rounded to {d} dp" if ok else "ROUNDING MISMATCH"
            if not ok:
                bad.append(f"slide {r['slide']}: shown {r['shown']} is not {r['match']} rounded")
        except (ValueError, IndexError):
            r["check"] = "text on line"
    return bad


def visible(h):
    return html.unescape(re.sub(r"<[^>]+>", " ", h))


def banned_hits():
    hits = []
    for sl in SLIDES:
        texts = [("slide", visible(sl["title"] + " " + sl["body"]))]
        texts.append(("notes", sl["notes"]["say"] + " " + " ".join(sl["notes"]["avoid"])
                      + " " + " ".join(q + " " + a for q, a in sl["notes"].get("qa", []))))
        for where, t in texts:
            for pat in BANNED:
                for mm in re.finditer(pat, t, flags=re.I):
                    hits.append(f"{sl['id']} {where}: '{mm.group(0)}'")
    return hits


def unregistered():
    out = {}
    for sl in SLIDES:
        b = re.sub(r'<span class="n">.*?</span>', " ", sl["body"])
        toks = re.findall(r"[^\s,;:()]*\d[^\s,;:()]*", visible(sl["title"] + " " + b))
        if toks:
            out[sl["id"]] = sorted(set(toks))
    return out


# ================================================================== render
CSS = open(os.path.join(HERE, "deck.css")).read()
CHECK_JS = open(os.path.join(HERE, "check.js")).read()


def render_html():
    parts = []
    total = len(SLIDES)
    for k, sl in enumerate(SLIDES, 1):
        badge = f'<div class="badge">{sl["badge"]}</div>' if sl["badge"] else ""
        kick = f'<div class="kicker">{sl["kicker"]}</div>' if sl["kicker"] else ""
        if sl["cls"] == "dark":
            foot = ('<div class="footer"><span>Shashwat Mishra · 2024A1PS1260P · BITS Pilani</span>'
                    '<span>30 November 2026</span></div>')
        else:
            foot = f'<div class="footer"><span>GRPO under a noisy verifier · end-sem review</span><span class="pnum">{sl["id"]}</span></div>'
        parts.append(f'<section class="slide {sl["cls"]}" data-id="{sl["id"]}">{badge}{kick}'
                     f'<h1 class="title">{sl["title"]}</h1><div class="body">{sl["body"]}</div>{foot}</section>')
    return ("<!doctype html><html><head><meta charset='utf-8'><title>GRPO under a noisy verifier · end-sem</title>"
            f"<style>{CSS}</style></head><body>{''.join(parts)}<script>{CHECK_JS}</script></body></html>")


def write_numbers():
    L = ["# NUMBERS: every number on every slide, and where it comes from", "",
         "Generated by `slides/build_deck.py`. Each row was checked at build time: the build reads the cited line and "
         "stops if the source text is not there, or if the shown value is not the source value rounded to the shown precision. "
         "Sources are existing results files, except where the Note column says otherwise.", "",
         "| Slide | Shown | Source | Source text checked | Check | Note |", "|---|---|---|---|---|---|"]
    notes = {
        ZG: "derived by `scripts/make_slide_figures.py` from the `n_backward` field of the run.log step records (no results file held this count)",
        DESIGN: "criterion (the C2 falsifier threshold) from the 14 Nov design doc, not a result",
        "git:5e47fb6": "git commit metadata, not a results file",
        "git:aa01afa": "git commit metadata (F1 rules commit), not a results file",
        F1R: "F1 paired evaluation, written by `slides/f1_report.py` from `slides/data/f1_per_question.csv` (commit 9089fd0)",
        F1RULES: "rule (R2 margin) from the F1 rules, committed before the evaluation; not a result",
    }
    for r in REG:
        src = r["src"]
        note = next((v for k, v in notes.items() if src.startswith(k)), "")
        L.append(f"| {r['slide']} | {r['shown']} | {r['label']} | {r.get('excerpt', '').replace('|', '¦')} | {r['check']} | {note} |")
    L += ["", "## Numbers inside figures", "",
          "| Slide | Figure | Data source |", "|---|---|---|",
          "| 8 | `slides/fig/s8_u1.png` | `experiments/tier_a/results/u1_curves.npz`, keys `exact_{DrGRPO,Neutral,Penalise,Oracle}_{bit,acc}_{0..9}`, mean over seeds 0–9; \"(starts at 5%)\" in the panel title is `experiments/tier_a/results.md:8` |",
          "| 9 | `slides/fig/s9_training.png` | `opener` records (`logodds`, minus the step-0 value) and `step` records (`accept` − `true_acc`, trailing 10-step mean) of `experiments/pilot/{run.log,seed2/run.log,penalise_s1/run.log,oracle_s1/run.log}`; \"test 200–231\" in the panel title is `experiments/pilot/stage1.md:15` |",
          "| 10 | `slides/fig/s10_zero_grad.png` | `step` records (`n_backward` = 0) of the same run.log files; table in `slides/data/zero_grad_steps.md` |", "",
          "Figure code: `scripts/make_slide_figures.py`. Nothing is interpolated or substituted.", "",
          "## Identifiers that are not results", "",
          "- B6 cites papers by author only. Their arXiv IDs (in `docs/end_sem_design.pdf`): Moya 2609.35677, El Mansouri 2510.18924, "
          "Cai 2510.00915, Egashira 2605.02909, Li 2611.13218, Xin 2609.01354, Helff (IPT) 2604.15149. Titles and abstracts were "
          "checked against the arXiv API on 26 Nov 2026; IPT and Xin full texts were searched for training use. Ray 2606.01066 "
          "(\"Before the Model Learns the Bug: Fuzzing RLVR Verifiers\", Jaideep Ray, 31 May 2026) is not in the design doc; its "
          "title and abstract were checked against the arXiv API on 27 Nov 2026.",
          "- Slide 10's \"< 10⁻⁶\" entries are bounds: the build checks that the exact McNemar p on the cited line (4.52e-08, 2.51e-07) "
          "is below 1e-6.",
          "- Labels such as R1–R4, E0–E4, U1–U5b, I1–I4, S1, S3, V0, IV, RQ1/RQ2, slide numbers and the date 13 Nov are names, not results.", ""]
    open(os.path.join(HERE, "NUMBERS.md"), "w").write("\n".join(L))


def write_notes(measure):
    words = {m["id"]: m for m in measure}
    L = ["# Speaker notes: end-sem review, CS F317, 30 Nov 2026, 10:00", "",
         "About 140 spoken words per minute. Main slides 1–12 are the talk; B1–B6 are backups for questions. "
         "Grading tag: A = pre-mid-sem work, B = post-mid-sem contribution, C = answers a mid-sem comment.", ""]
    tot = 0
    for sl in SLIDES:
        say = sl["notes"]["say"]
        n = len(say.split())
        sec = round(n / 140 * 60)
        if not sl["id"].startswith("B"):
            tot += sec
        L += [f"## {sl['id']} · {visible(sl['title']).strip()}", "",
              f"**Grading tag: {sl['tags']}** · about {sec} s ({n} words)", "", say, "",
              "**Do not claim:**", ""] + [f"- {a}" for a in sl["notes"]["avoid"]] + [""]
        for q, a in sl["notes"].get("qa", []):
            L += [f"**If asked: \"{q}\"**", "", a, ""]
    L.insert(4, f"Estimated speaking time for slides 1–12: {tot // 60} min {tot % 60} s.\n")
    open(os.path.join(HERE, "speaker_notes.md"), "w").write("\n".join(L))
    return tot


def chrome(args):
    return subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                           f"--user-data-dir={os.path.join(SCRATCH, 'chrome-profile')}",
                           "--allow-file-access-from-files", *args], capture_output=True, text=True, timeout=180)


def main():
    os.makedirs(SCRATCH, exist_ok=True)
    bad = verify()
    if bad:
        print("NUMBER CHECK FAILED:\n  " + "\n  ".join(bad)); sys.exit(1)
    print(f"numbers: {len(REG)} registered, all found on their cited source line")
    hits = banned_hits()
    if hits:
        print("BANNED PHRASES:\n  " + "\n  ".join(hits)); sys.exit(1)
    print("banned phrases: none")
    print("unregistered digit tokens (labels; review):", json.dumps(unregistered(), ensure_ascii=False))

    page = os.path.join(HERE, "deck.html")
    open(page, "w").write(render_html())
    r = chrome(["--virtual-time-budget=10000", "--dump-dom", f"file://{page}?check"])
    mm = re.search(r'<pre id="check">(.*?)</pre>', r.stdout, flags=re.S)
    if not mm:
        print("measurement failed", r.stderr[-800:]); sys.exit(1)
    measure = json.loads(html.unescape(mm.group(1)))
    over = False
    for m in measure:
        flag = ("OVER 40" if m["words"] > 40 else "")
        print(f"  slide {m['id']:>3}: {m['words']:2d} body words {flag:8s} issues: {m['issues'] or 'none'}")
        over |= bool(m["issues"])
    pdf = os.path.join(HERE, "endsem_deck.pdf")
    r = chrome(["--no-pdf-header-footer", f"--print-to-pdf={pdf}", f"file://{page}"])
    print("pdf:", pdf if os.path.exists(pdf) else "NOT WRITTEN", r.stderr.strip()[-200:])
    write_numbers()
    tot = write_notes(measure)
    print(f"speaker notes: slides 1–12 about {tot // 60} min {tot % 60} s")
    if over:
        print("LAYOUT ISSUES FOUND"); sys.exit(2)


if __name__ == "__main__":
    main()
