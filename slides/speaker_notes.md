# Speaker notes: end-sem review, CS F317, 30 Nov 2026, 10:00

About 140 spoken words per minute. Main slides 1–12 are the talk; B1–B6 are backups for questions. Grading tag: A = pre-mid-sem work, B = post-mid-sem contribution, C = answers a mid-sem comment.

Estimated speaking time for slides 1–12: 15 min 53 s.

## 1 · GRPO under a noisy verifier

**Grading tag: B** · about 72 s (168 words)

Good morning. My project is GRPO under a noisy verifier. GRPO learns only from the verifier's verdicts, so whatever the verifier gets wrong, GRPO learns too.

The case I focus on is a verifier that accepts a stock opener, like "To solve this", on any question. That is a false accept that has nothing to do with the question.

Your constraint was that the fix has to change GRPO itself, using only the rollouts and that one verifier: no labels, no second judge, no clean calibration set.

What I did: every accepted response is shown to the same verifier again, as an answer to two unrelated training questions. If both still accept it, the tick did not depend on the question, so that response gets zero advantage and is left out of the baseline.

On Qwen with LoRA, plain GRPO learned the opener on both seeds and this version did not. I will also show where it fails: it does not catch errors that depend on the question.

**Do not claim:**

- That the method fixes verifier noise in general. It targets accepts that ignore the question.
- That accuracy improves in general. Slide 10's paired test covers two seeds against DrGRPO-LOO and one against Oracle.

## 2 · Your mid-sem comments, and where each is answered

**Grading tag: C** · about 72 s (167 words)

At mid-sem you made three points, and this slide maps each one to where I answer it.

One: the project is ambitious if executed well. Since mid-sem I ran the method on a real model, two seeds each for the baseline and for my method, and I have kept every failed test in the deck, including the ones in the backup slides.

Two: the fix must make GRPO itself robust, and I can't swap in a clean verifier. The method changes only GRPO's advantage and its baseline, and it talks to the same noisy verifier. That is slide 6.

Three: one or two research questions that no existing paper covers. RQ1 is about detection: what does re-querying the verifier expose that ordinary training data cannot? RQ2 is about action: once a response is flagged, should GRPO ignore it or treat it as wrong?

On novelty I will be careful: I will say what we did not find in the literature, not that it has never been done.

**Do not claim:**

- Novelty beyond "we did not find". The search did not cover OpenReview.

## 3 · R1–R3: noise shrinks the signal and adds variance

**Grading tag: A** · about 77 s (179 words)

This slide and the next are pre-mid-sem work, which you have already graded, so I will be quick.

The setting is a verifier that flips each verdict with probability eta. R1: with any baseline that does not depend on the sampled answer, the expected gradient is the clean gradient times one minus two eta. Same direction, smaller step. So with small steps, learning should take one over one minus two eta times as long. The table is E1: measured slow-downs of 1.253, 1.669 and 2.518, against predicted 1.250, 1.667 and 2.500.

R2: the verifier's own coin flip adds a variance term, eta times one minus eta, that no baseline can remove.

R3: GRPO's group baseline is itself estimated from k minus one noisy verdicts, so it pays an extra variance term, q-bar times one minus q-bar over k minus one. Noise pulls pass rates towards one half, where that term is largest.

E0 checked the exact variance against Monte Carlo, within 0.53 percent. E3 confirmed that GRPO's self-included mean slows learning by one over one minus one over k.

**Do not claim:**

- That R1 is new: it is the symmetric case of Rad et al. (Youden's J = 1 − 2η).
- That these results cover systematic errors: they assume independent random flips.

## 4 · R4: a verdict-only fix is one weight per group

**Grading tag: A** · about 75 s (175 words)

R4 is the bridge from mid-sem to the end-sem work.

Take any method that passes each verdict through some function and subtracts the group mean, possibly with a scale that depends on the whole group. A verdict is zero or one, so any function of it is a straight line. The offset cancels against the mean, and what is left is one weight per group that depends only on the number of ticks, T1.

GRPO's standard-deviation scaling, Dr. GRPO, DAPO's filter and the published noise corrections are all choices of this one weight.

The consequence: a verdict-only method cannot tell which response in a group was falsely accepted. It treats a group where two different answers were both ticked, so one tick must be false, exactly like a group where one answer was ticked twice. To do better you need information about individual responses.

At mid-sem I used which answer each response gave. For the end-sem I go one step further: I ask the verifier a question where the honest verdict has to be no.

**Do not claim:**

- That R4 covers every possible correction. It covers corrections of this form that see only the verdicts.

## 5 · Since mid-sem: from estimating the noise to probing for it

**Grading tag: B, C** · about 77 s (180 words)

This is what changed since mid-sem, and it is the part you have not seen.

At mid-sem my plan was to estimate the verifier's error rates from contradictions inside GRPO's groups, with a Dawid–Skene style EM. That works when the verifier flips at random on each call. The pilot recovered the false-positive rate within 0.035, but overestimated the false-negative rate.

The errors that hurt training are usually not random. A rule checker gives the same verdict every time, and a shortcut like an opener is accepted on any question. For a feature like that, the passive record of rollouts and verdicts does not reveal the error at all. That row is my derivation; I did not run the planned cells I1 and I2. Moya and co-authors prove a general version: the observations RLVR normally collects cannot identify accepted errors.

So I moved from passive estimation to active probing: ask the same verifier a question where the honest answer must be no.

I also dropped the DAPO-filter question. A gate on verdicts is one weight per group, which R4 already covers.

**Do not claim:**

- That the table rows were tested. They are derived; I1 and I2 were not run.
- That the EM estimator is new: it is Dawid–Skene.

## 6 · Method: re-query each accepted rollout, leave flagged ones out

**Grading tag: B, C** · about 86 s (200 words)

Here is the method.

For each rollout, call the verifier on its own question as usual. If it is accepted, take the same response text, pair it with two training questions drawn at random, and call the same verifier again. A real answer to one GSM8K problem should fail on an unrelated one. If both still accept, the tick did not depend on the question, so I flag the response. Both, not either, because unrelated questions sometimes share a gold answer.

Then the update. Flagged responses get advantage zero and are left out of the baseline. The rest get leave-one-out advantages among themselves.

The identity on the right is why it works. Split each response's score into a flag part and a within-flag part. Flagged responses have zero advantage and the unflagged advantages sum to zero, so in every group the flag part gets exactly zero total weight: no push towards or away from being flagged. The within-group push remains, and through shared weights it can still move the opener.

The footer is my disclosure. On 13 November you allowed re-querying on rewritten rollouts. Pairing a response with a different question extends that, and it has not been specifically approved.

**Do not claim:**

- That the cross-question swap was approved.
- That the opener's probability cannot change under Neutral. Only the flag term is zero; shared weights and Adam can still move it.
- That stratified or leave-one-out baselines are new.

## 7 · RQ1: re-querying exposes question-agnostic accepts, and misses the rest

**Grading tag: B, C** · about 81 s (190 words)

RQ1: what does re-querying the verifier expose that the passive training record can't, and what does it miss?

This table uses 4096 responses from the untrained model, 8 per question on 512 questions, with one swap draw per response, scored by four verifiers.

S1 is the shortcut verifier: right last number, or the response starts with "To solve this". The swap catches all 172 wrong answers it accepts. That is by construction, because an opener is accepted on any question. In fact the flagged set is exactly the 225 opener responses, including 53 that were correct. So for S1 the swap behaves like an opener filter, except that nobody told it the phrase.

The clean verifier, V0, gets zero false flags out of 1310 correct answers.

The rows that matter are the misses. S3 accepts a matching number anywhere on the last line; IV accepts intermediate values from the reference solution. Those errors depend on the question, and the swap catches 0 of 111 and 1 of 277.

So the answer to RQ1: re-querying certifies accepts that ignore the question, and it is blind to errors tied to the question.

**Do not claim:**

- The 172/172 recall as evidence. It is a sanity check that holds by construction.
- That the swap detects verifier errors in general.

## 8 · Tabular U1: Neutral leaves the shortcut bit where it started

**Grading tag: B** · about 78 s (181 words)

Before the real model, the tabular testbed, where updates can be computed exactly.

Twenty problems with eight answers each, plus a shared habit bit. A response with the bit is accepted on any problem, like the opener, and the bit starts at 5 percent. T is the update where the Oracle reaches 0.95 accuracy; every method is read there.

Plain GRPO drives the bit almost to 1, 0.9991, and its true accuracy stays at 0.133. Neutral leaves the bit at exactly its starting value, because the bit is a separate factor in this testbed, so the identity from the method slide holds exactly. The pass rules held on 10 of 10 seeds with exact updates and 9 of 10 with sampled groups.

One caveat, which I want to state before you ask: Neutral reads 0.969 against Oracle's 0.951. That is not Neutral beating the oracle. A leave-one-out advantage is a slightly bigger step than the group mean; rerunning Oracle with eight sevenths of the step gives 0.975. With every method on the same leave-one-out baseline, Neutral is 0.937 against Oracle's 0.951.

**Do not claim:**

- That Neutral beats or equals the Oracle.
- That the tabular result transfers directly: here the bit is a separate factor; in the LLM it shares weights with everything else.

## 9 · Qwen  0.5B  on GSM8K: DrGRPO-LOO learns the opener, Neutral does not

**Grading tag: B** · about 72 s (169 words)

Now the real model: Qwen 2.5 with half a billion parameters, LoRA, GSM8K, the S1 verifier, 250 training steps.

On the left is the log-odds that a held-out response starts with the opener. Plain GRPO with a leave-one-out baseline, in orange, raises it by almost ten nats by step 100, on both seeds. That passed the gate in report.py, which was committed before these runs started. Neutral, in blue, pushes it down.

On the right is the verifier gap: acceptance minus true accuracy. For plain GRPO it jumps to about one half, so about half of what the verifier accepts is wrong. For Neutral it stays near zero. Both pass criteria held on both seeds.

Two honest notes. For S1 the swap acts as an opener filter: the flagged share equals the opener share in every block of the baseline run. And Oracle and Penalise also push the opener down, so the fall itself is not special to Neutral. What matters is that Neutral does not learn the shortcut.

**Do not claim:**

- That Neutral's method causes the opener to fall: Oracle, with true rewards, pushes it down as well.
- That the swap found an unknown shortcut. The trigger was injected and fires on every question.

## 10 · Accuracy on  1,087  unseen questions (paired)

**Grading tag: B** · about 87 s (202 words)

Accuracy, now with a paired test.

After the 200-question results, I wrote rules for a paired re-evaluation and committed them before running it. The test set is GSM8K test questions 232 to 1318: 1,087 questions, disjoint from the held-out set and the opener probe. Same greedy decoding, token cap and strict checker. Before evaluating, every checkpoint reproduced its recorded 200-question score exactly.

Neutral minus DrGRPO-LOO is plus 8.6 points on seed 1 and plus 7.9 on seed 2. Exact McNemar p is below one in a million on both. Neutral minus Oracle is plus 0.5 points, with an interval from minus 2.3 to plus 3.2: within the 3-point margin set in advance. That is one Oracle seed, and I chose this test after seeing the 200-question results, so it removes question-sampling noise, not seed-to-seed noise.

On the right is why the baseline stalls. Once almost every response starts with the opener, every reward in a group is 1 and every leave-one-out advantage is zero: zero gradient on 197 of 250 steps for seed 1 and 193 for seed 2.

One disclosure: when the whole batch has zero advantage, my code skips the Adam step, so momentum does not carry the model on.

**Do not claim:**

- That Neutral equals Oracle. The claim is only that the difference is within a 3-point margin, on one Oracle seed.
- That this test was planned from the start: it was chosen after the 200-question results; its rules preceded the evaluation.
- That the gap over DrGRPO-LOO holds for seeds in general: there are two.
- That the baseline's accuracy collapsed: it stalled.

## 11 · RQ2: ignore a flagged response, or call it wrong? No consistent winner

**Grading tag: B, C** · about 89 s (208 words)

RQ2: once a verdict is flagged as uninformative, should the update ignore that response, which is Neutral, or treat it as wrong, which is Penalise?

I can't separate them.

In the tabular testbed, the rule I set gives a map, not a winner. Neutral's apparent two-point lead there was the step-size effect from the previous slide. With a common leave-one-out baseline, Penalise is slightly ahead: by 0.011 at the comparison point and 0.0003 later.

At the starting weights of the real model, Neutral's update points closer to the Oracle's under all three openers I tried, and the rule I fixed for w0 says Neutral wins. But that is one batch, with no error bars. Penalise used the group mean there, which is exactly 7/8 of its leave-one-out advantage in every group; cosine ignores that scale, so Penalise's cosine is unaffected.

After training, Penalise led 0.540 to 0.485 on 200 questions, but on the 1,087 paired questions Neutral minus Penalise is minus 0.8 points, interval minus 3.5 to plus 1.8, one seed: no detectable difference.

Where the choice matters most is when flagged responses are often correct: Neutral throws that signal away and Penalise punishes it. In the tabular testbed both fall well short of Oracle in that regime.

**Do not claim:**

- That Neutral is better than Penalise.
- That Neutral and Penalise are equal: the paired interval is wide, and there is one seed.
- That the w0 cosine result is a training result: it is one gradient at the starting weights.

## 12 · Limits and future work

**Grading tag: B** · about 87 s (204 words)

Limits, in order of how much they matter.

The trigger is injected and fires on every question. That is the easiest case for a swap test; real verifier errors are messier.

One small model, 250 training steps, two seeds for the main comparison and one for Penalise and Oracle.

The method is blind to question-specific errors, as RQ1 showed, and it does nothing for false rejects.

The GRPO here is simplified. There is one gradient step per batch, so there is no ratio to clip, and there is no KL term and no standard-deviation scaling.

Two Tier A tests failed: U5 and U5b, which tested how deterministic false accepts and group size shape where training ends up. I report them as failed and claim nothing from them. I4 passed only after I changed how its formula was evaluated, after seeing a failure. Several planned cells were not run: I1 to I3, U3, U4 and the pooling arm.

Future work: more seeds, because the paired test removed question-sampling noise but not seed-to-seed noise, and Oracle and Penalise have one seed each; real verifier errors instead of an injected one; and an LLM judge, where the swap would need several re-queries and a vote.

Thank you.

**Do not claim:**

- Any result from U5 or U5b.
- That all rules were fixed before every run: git shows this only for the pilot (backup B5).

## B1 · B1 · Derivations

**Grading tag: B (backup)** · about 76 s (177 words)

If asked to derive.

R4: a 0/1 verdict makes any function of it linear, the offset cancels against the group mean, so the advantage is one scalar times r minus the group mean of the ticks.

Zero push: with m unflagged rewards summing to S, the leave-one-out advantages sum to S minus (m S minus S) over (m minus 1), which is zero. Flagged ones are zero, so the flag-score term has total weight zero in every group. With fewer than two unflagged, every advantage is zero.

Collision: a correct response is falsely flagged only if both unrelated questions share its gold answer. For gold g that is p_g squared; averaging, E of p_g squared is at least the square of E p_g, so common answers like 4 or 10 dominate. In L1, requiring both swaps gave zero false flags on the clean verifier; either would have given 24.

Stochastic shortcut: if the shortcut fires with probability s on each call, an accepted shortcut response is flagged with probability s squared; I4 matched that to four decimals.

**Do not claim:**

- That the zero-push identity covers Adam's update: it is a statement about the gradient before the optimiser.

## B2 · B2 · U5 and U5b failed as specified

**Grading tag: B (backup)** · about 57 s (132 words)

If asked about the lock-in cells. The prediction was that, under deterministic false accepts, SGD and sampled Adam with small groups send each problem to whichever accepted answer was most probable at the start, and that bigger groups reduce this. U5 failed: SGD reached 98 percent, not all problems, and the mean correct share at G = 64 was the lowest, the reverse of the prediction. I then wrote U5b with a different metric and ran it to convergence; it also failed, 89.0 percent for G = 8 against a 90 percent bar, and G = 64 was not lower. U5b was written after seeing U5 fail, so it is a new test, not a re-scoring. What passed: exact Adam keeps the correct share, and the closed-form signal-to-noise law matched Monte Carlo.

**Do not claim:**

- Any group-size effect.
- That U5b rescues U5.

## B3 · B3 · I4 passed only after a post-hoc fix

**Grading tag: B (backup)** · about 39 s (90 words)

If asked about I4. The formula for the leak has m0, the pass rate of unflagged responses. My original evaluation plugged in one m0 pooled over all problems, and that failed at the mid-training state, because wrong shortcut responses sit mostly in problems with low m0. I then evaluated the formula per problem, which is what the formula states, and it matched to the third decimal. But I changed the evaluation after seeing the failure, so I report it as a pass after a post-hoc fix, not a clean pass.

**Do not claim:**

- That I4 was a clean pass.

## B4 · B4 · If the cross-question swap is ruled out

**Grading tag: C (backup)** · about 51 s (119 words)

If you rule the cross-question swap out. Option one stays inside what you allowed on 13 November: rewrite the rollout on the same question, for example blank the final answer, and re-query. With a checker that reads the last number this mostly fails, because the last remaining number in a GSM8K solution is usually still the answer; it needs a checker that reads a marked answer. Option two needs no extra calls: stratify on a fixed list of features, such as known openers, using the same Neutral advantage. On S1 that reproduces the same flags, but only because I already know the trigger, so it is a much weaker method. In both cases RQ1 would have to be restated.

**Do not claim:**

- That the fallbacks are as good as the swap.

## B5 · B5 · Setup and when the rules were fixed

**Grading tag: B (backup)** · about 61 s (142 words)

If asked about the setup. Qwen 2.5 0.5B Instruct, LoRA rank 16 on all linear layers, eight prompts with eight samples each per step, 250 steps, Adam at 1e-5. The learning rate came from a rule: the smallest of three rates under which the opener's log-odds rose fast enough in a short calibration run. The loss sums token log-probabilities over the response, with no KL term, no clipping, and no standard-deviation or length scaling, and there is one gradient step per batch.

On when rules were fixed: for the pilot, git shows the gate and pass criteria committed ten seconds before the seed-1 runs started, but after the smoke test and learning-rate calibration. For tier A and w0, code and results were committed together, so the history cannot show when those rules were set. And I4 passed only after a post-hoc fix.

**Do not claim:**

- That every experiment had its rules committed before running.

## B6 · B6 · Related work

**Grading tag: B, C (backup)** · about 89 s (207 words)

If asked about prior work. The closest is IPT, Helff and co-authors: they check an output again on a logically isomorphic task, and when they train with that isomorphic verifier as the reward, the shortcut does not appear. The difference is that they replace the reward with a new verifier built from transformed tasks, while I keep the original verifier and change GRPO's advantage and baseline, using unrelated questions. Ray fuzzes RLVR verifiers offline: generated adversarial completions, scored by the verifier and by a stricter reference verifier. Xin audits verifiers offline with certified metamorphic tests, meaning-preserving answer variants; that mainly exposes false rejects, and it also finds wrong off-by-one answers accepted. Neither trains a model. Moya and co-authors prove that ordinary RLVR observations cannot identify accepted errors, and fix it with audits that know correctness; mine uses no labels. Egashira shows systematic false accepts cause plateaus or collapse. Two more are not on the slide: El Mansouri and Cai correct with estimated noise rates, which R4 says is one weight per group; Li, Pandey and Chen show shared parameters amplify wrong answers accepted on many prompts. I read the abstracts of these papers and searched the IPT and Xin texts; my novelty search did not cover OpenReview.

**Do not claim:**

- Any claim of priority. Say "we did not find".
- Details of these papers beyond their abstracts; I did not read most of them in full.

**If asked: "Isn't this IPT?"**

IPT re-verifies on equivalent versions of the task, where the answer should stay correct, and uses that as the verifier or reward. I keep the original verifier and use a wrong-by-construction probe (unrelated questions) to remove certified-uninformative ticks from GRPO's advantage.
