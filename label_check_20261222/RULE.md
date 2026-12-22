# Label check: rules fixed before any grading (22 Dec 2026)

Exploratory measurement check, not a preregistered test. Data: saved step-250 samples, seeds 4-11, nine questions.

## Grades (same definitions for the human and the AI grader)
- **c**: the response's final conclusion to the question asked equals the reference answer. Judge the conclusion, not
  the last number written and not the quality of the working.
- **w**: the response reaches a final conclusion and it is not the reference answer.
- **u**: unclear. No final conclusion (for example cut off), or conflicting final conclusions.

## Who grades
- An AI subagent grades all 140. It is given only the ID, question, reference answer and response.
- Shashwat grades 35 of them blind: per question, 3 the original parser labelled W* and 1 it labelled correct, picked
  at random and shuffled. The AI grades stay hidden until all 35 are done.

## Agreement rule
- Agreement means the same letter (c, w or u) on the same ID.
- **At least 33 of 35 agree:** the AI grades are used for the rest. Shashwat settles every mismatch and every "u"
  (either grader's, across all 140). A settled grade replaces both.
- **Below 33:** Shashwat grades all 140 and the AI grades are not used.

## Question rule
- A question is **genuine** if at least 10 of its 12 W*-labelled responses are finally graded w.
- With fewer than 12 available, the bar is 80% of those available, rounded up.
- A response still "u" after settling does not count as w.
- The responses the parser labelled correct are controls. They do not enter this rule.

## Shortfall, recorded before any grading
The plan was 144 responses (12 + 4 per question) and 36 for Shashwat. Question 14 has no response the parser labelled
correct at step 250 in seeds 4-11, so its 4 controls are missing: 140 in the sheet, 35 for Shashwat. The bar was
33 of 36; the same proportion of 35, rounded up, is still 33.
