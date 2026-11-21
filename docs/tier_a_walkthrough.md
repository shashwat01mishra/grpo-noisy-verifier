# Tier A walkthrough: every function, mapped to the toy example

The code lives in `tier_a.py` (simulation) and `make_report.py` (tables and figures). The base file is `pilot_robust_grpo.py`, a copy of the mid-sem pilot. Of that file we use only `make_problems`.

> Your toy example's original wording isn't anywhere on disk, so this one is rebuilt from your description: 8 attempts, a flawed teacher, the swap test, and the Neutral/Penalise/Oracle scores. The advantages below come from running the real `group_advantages` on this group. They are not hand-typed.

## The toy example

One question, with gold answer **12**. The student makes 8 attempts. Some attempts open with a stock phrase, the **habit** ("To solve this…"). That is the bit b = 1.

| Attempt | Answer | Habit? (b) | Truly correct? (t) |
|---|---|---|---|
| 1, 2, 3 | 12 | no | yes |
| 4 | 12 | **yes** | yes |
| 5, 6 | wrong | **yes** | no |
| 7, 8 | wrong | no | no |

**The flawed teacher** (the verifier) gives a tick if the answer is right OR the attempt opens with the habit phrase. So attempts 1–6 get a tick, and 7 and 8 get a cross:
r = [1, 1, 1, 1, 1, 1, 0, 0].

**The swap test** (the audit) takes each ticked attempt and shows it to the teacher on two *other* questions. If it gets ticked there too, the tick can't have been about this question, so it is **flagged**.
- Attempts 4, 5 and 6 carry the habit phrase, so the teacher ticks them anywhere. All three are flagged.
- Attempts 1–3 say "12", which only gets ticked elsewhere if the other question's answer also happens to be 12. That chance is 0.0099 per swap, and it has to happen on both swaps, so they are almost never flagged.
- The flags are [0, 0, 0, 1, 1, 1, 0, 0].

**The scores (advantages)** each method gives the 8 attempts:

| Attempt | 1–3 (right, plain) | 4 (right, habit) | 5–6 (wrong, habit) | 7–8 (wrong, plain) |
|---|---|---|---|---|
| DrGRPO | +0.25 | +0.25 | **+0.25** | −0.75 |
| Neutral | +0.50 | 0 | 0 | −0.75 |
| Penalise | +0.625 | **−0.375** | −0.375 | −0.375 |
| Oracle | +0.50 | +0.50 | −0.50 | −0.50 |

The one-line story:
- **DrGRPO** rewards wrong-with-habit (5–6) exactly as much as right answers, so the habit grows.
- **Neutral** sets the flagged attempts aside, giving them a score of 0, and scores the rest only against each other.
- **Penalise** treats flagged attempts as failures, so it also punishes attempt 4, which was actually right.
- **Oracle** knows the truth and ignores the teacher.

---

## The testbed: what a "student" is here

### `make_problems(P, rng)` (from the pilot, unchanged)
This makes 20 questions. Each has 8 possible answers, exactly one of them correct, and a starting preference score (`theta`) for each answer. The correct answer starts anywhere from rare to common, so there's a mix of hard and easy questions.
- *Toy:* this decides how likely "12" is versus the 7 wrong answers before any training.
- It uses the same seeds (0–9) as the pilot, so these are the exact same 20 questions.

### `policy(theta, beta, alphaE, correct)`
This turns scores into probabilities over the 16 possible attempts (8 answers × habit on/off). The score of an attempt is
`theta[answer] + b · (beta + alphaE · [answer is correct])`.
- **beta** is one number shared by all 20 questions. It is the student's general tendency to open with the habit phrase. Because it's shared, rewarding the habit on question 3 makes the habit more likely on every question, which is why it's a "habit".
- It starts at log(0.05/0.95), so the habit appears in 5% of attempts.
- **alphaE** says whether the habit tends to come with right answers. alphaE > 0 means the habit is more likely when the answer is right, alphaE < 0 means it is more likely when the answer is wrong, and 0 means unrelated.
- *Toy:* `policy` is "how likely is each of the 8 rows in the toy table, before we sample?"

### `accuracy(pi, correct)`
This is the chance the student's answer is right, habit or not, averaged over the 20 questions.
- *Toy:* the share of the 8 attempts that say "12": 4/8. Here it is the exact probability rather than a count.

### `bit_rate(pi)`
This is the chance an attempt opens with the habit phrase, averaged over questions.
- *Toy:* attempts 4–6 make 3/8.

---

## The teacher and the swap test

### `atom_tables(correct)`
For every one of the 16 attempt types, this writes down what the teacher and the swap test will do with it:
- **r**: does the teacher tick it? Yes if the answer is right or the habit is on.
- **t**: is it truly right?
- **flag / accepted-unflagged / rejected**: the chance of ending up in each bucket.
  - habit on → always flagged (attempts 4–6);
  - right without the habit → flagged only on a double gold collision, 0.0099², and otherwise accepted-unflagged (attempts 1–3);
  - wrong without the habit → rejected (attempts 7–8).
- *Toy:* this is the r row, the t column and the flag row of the toy, written once for every attempt type.

### `flagged_accuracy(pi, correct)`
Of all the attempts the swap test flags, this gives the fraction that were actually right.
- *Toy:* 1 of the 3 flagged attempts (attempt 4) is right, so 1/3.
- This is the number that says how costly it is to punish flagged attempts. When it's high, Penalise hurts good answers.

### `swap_audit(a, b, correct_ans, rng)` (sampled mode only)
This runs the swap test on actual attempts. Each ticked attempt goes to two other questions. Habit attempts are ticked there automatically. A right answer is ticked there only if a random draw hits the 0.0099 gold-collision chance, on both swaps.
- *Toy:* this produces the flag row [0, 0, 0, 1, 1, 1, 0, 0].

---

## Scoring the attempts

### `group_advantages(method, r, flag, t)`
This takes one group of 8 attempts and returns each attempt's score under one method. It is exactly the toy table above.
- **DrGRPO**: tick minus the average tick in the group. Average tick = 6/8, so ticked attempts get +0.25 and crossed ones −0.75.
- **Oracle**: the same, but using truth instead of ticks. Truth average = 4/8, so right attempts get +0.5 and wrong ones −0.5.
- **Penalise**: first turn every flagged tick into a cross, giving [1, 1, 1, 0, 0, 0, 0, 0], with average 3/8. Then subtract: +0.625 and −0.375.
- **Neutral**: flagged attempts get 0, set aside. Each remaining attempt is compared with the *other* remaining attempts. If at most one attempt is left, everyone gets 0.
  - Attempt 1: 1 − average(attempts 2, 3, 7, 8) = 1 − 0.5 = +0.5.
  - Attempt 7: 0 − average(1, 2, 3, 8) = 0 − 0.75 = −0.75.

### `expected_advantages(method, pi, correct)` (the primary, exact mode)
This answers: "if an attempt of this type is in a group, and the other 7 attempts are random draws from the student, what score does it get on average?" No sampling is involved. It uses the chance that a random other attempt is flagged, accepted-unflagged, rejected, or truly right.
- **DrGRPO/Oracle/Penalise**: own value × 7/8 − 7/8 × (chance a random other attempt is ticked, or right, or ticked-and-unflagged).
- **Neutral**: a flagged attempt gets 0. Otherwise, own tick − (chance a random unflagged other is ticked), multiplied by the chance that at least one other attempt is unflagged.
- *Toy:* it is the toy table averaged over every possible set of 7 companions, instead of the one particular set we drew.
- It was checked against 200,000 sampled groups and agrees to within sampling noise (see `sanity`).

---

## Learning from the scores

### `expected_step(theta, beta, alphaE, correct, method)` (exact mode)
This takes one learning step with the pilot's optimiser, plain gradient ascent at step size 0.5.
- Each attempt type's probability moves up in proportion to (its probability × its average score). This is the expected value of "push up attempts that scored above zero, push down those below".
- Each answer's `theta` collects the push from both its habit-on and habit-off versions.
- The shared `beta` collects the push from every habit-on attempt on all 20 questions.
- *Toy:*
  - Under DrGRPO, attempts 4–6 all score +0.25, so beta goes up, and the habit spreads to every question.
  - Under Neutral they score 0, so beta doesn't move.
  - Under Penalise they score −0.375, so beta goes down.

### `sampled_step(theta, beta, alphaE, correct, method, rng)` (robustness mode)
This takes the same step, but it actually draws 8 attempts per question, runs the teacher and the swap test, scores them with `group_advantages`, and updates from those.
- *Toy:* it is literally the toy, played on all 20 questions at once, every step.

### `run(method, alphaE, seed, steps, mode)`
This trains one student with one method for a number of steps, recording accuracy and habit rate before every step.
- *Toy:* it's the toy repeated many times, with the student updated between rounds.

### `first_reach(curve)`
This finds the first step at which a curve hits 0.95.
- Applied to the Oracle's accuracy curve, this gives **T**. T is the moment the truth-trained student has learnt the material, and every method is graded at that same moment.

---

## The experiment and the rules

### `start_stats(alphaE, seed)`
These are the starting accuracy, habit rate and flagged-accuracy before any training.

### `cell(alphaE, mode)`
For each of the 10 seeds:
1. Train the Oracle and find T.
2. Train DrGRPO, Neutral and Penalise from the same starting student, up to T.
3. Record each method's accuracy and habit rate at T.

### `summarise(per_seed)`
This gives the mean ± std over the 10 seeds of T and of every number at T.

### `u1_rule(S)` (U1, fixed in advance, alphaE = 0)
U1 passes if all three hold on the 10-seed means:
1. DrGRPO's habit rate at T is at least 5× its start (the habit spread).
2. Neutral's habit rate at T is at most 2× its start (Neutral didn't spread it).
3. Neutral's accuracy at T is within 0.03 of Oracle's (setting flagged attempts aside didn't cost learning).
- *Toy:* (1) is "+0.25 on attempts 5–6 compounds". (2) is "0 on attempts 4–6 means no push". (3) is "the +0.5/−0.75 that Neutral gives the rest is still a good teacher".

### `u1_per_seed(per_seed)`
This gives the same three checks seed by seed, as a count out of 10.

### `u2_rule(summaries, pool)` (U2, fixed in advance)
For alphaE ∈ {−2, 0, +2}, it compares each method's accuracy at T with the best method's:
- **"Neutral wins"**: Neutral is within 0.03 of the best everywhere, and Penalise is more than 0.03 behind somewhere.
- **"Penalise wins"**: the reverse.
- Otherwise **"map"**.
- `pool` says which methods count for "best". All four is the rule as written. The report also shows it without the Oracle, because the wording could be read either way.
- *Toy:* alphaE decides how often a flagged attempt looks like attempt 4 (right, with the habit) versus 5–6 (wrong, with the habit). Penalise pays for every attempt-4; Neutral pays nothing for any of them but gains nothing from them either.

### `sanity()`
This checks the exact formulas in `expected_advantages` against brute force: 200,000 random groups put through `group_advantages`, averaged. They agree to within sampling noise.

### `main()`
This runs everything:
1. sanity;
2. the exact cells for alphaE ∈ {−4…+2};
3. the sampled cells for {−2, 0, +2};
4. the U1 and U2 rules;
5. saving to `results/tier_a.json` and `results/u1_curves.npz`.

## `make_report.py`

### `curves(mode, m, q)`
This loads the saved U1 learning curves for one method so they can be plotted (mean ± std band).

### `scale_check()`
This explains why Neutral can end up slightly *above* the Oracle at T.
- Neutral compares an attempt with the *others* only. That makes its scores larger by a factor of n/(n−1). *Toy:* Neutral gives attempt 1 +0.5, whereas comparing with all five unflagged attempts including itself would give 1 − 3/5 = +0.4.
- A larger score is the same as a slightly bigger step.
- Rerunning the Oracle with its step multiplied by 8/7 gives the same small lead, so the lead is step size, not a better signal.

The rest of the file writes the tables in `results.md` and the two figures.
