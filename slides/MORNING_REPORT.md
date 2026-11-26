# Morning report (27 Nov, 03:30)

**Finished (all committed locally, nothing pushed, no training, no existing results/logs/checkpoints touched)**
- Task 1, deck: f79e8ee. B6 line verbatim (34 words); IPT Q&A in the notes; w0 groups confirmed G=8, so the 7/8 note replaced the confound note. Rebuild: 110/110 numbers OK, 0 banned, 18 pages.
- Task 2, report draft: 97e06ac. `reports/endsem/main.pdf`, 9 pages, "DRAFT, not submitted"; 152/152 numbers verified (`NUMBERS.md`); no F1 numbers.
- Task 3, F1: rules aa01afa (committed before any eval), script e1ba4ba, results 9089fd0 → `slides/F1_RESULTS.md`. All 6 SHA256 OK. Gate: all 6 models reproduced **exactly** (0 questions off, truncation exact).

**F1 verdicts (n = 1,087, test 232–1318)**
- R1 **PASS**: s1 Neutral − DrGRPO +8.6 pts [+5.6, +11.7], b/c 194/100, p = 4.5e-8; s2 +7.9 [+5.0, +10.9], 181/95, p = 2.5e-7.
- R2 **PASS**: Neutral − Oracle +0.5 pts [−2.3, +3.2], 119/114, p = 0.79.
- R3 (report only): Neutral − Penalise −0.8 pts [−3.5, +1.8], 105/114, p = 0.59.

**Choices made without you**
- Paired CI is Wald; R2 is decided on the point estimate (the CI's lower end, −2.3, also clears −3.0).
- Checkpoints were loaded from `../grpo_ckpt_backup_2026-11-26/`, the copy the SHA256SUMS file covers.
- Raw responses are committed (`f1_responses.jsonl`, 7 MB).
- B6: dropped El Mansouri, Cai and Li (not just one entry) to fit; they are now in the spoken notes.

**Check before Monday**
- B6 says "fuzzing", but no paper in the repo's related-work list backs it. Either cite one or cut the word.
- B6 says "certified false positives", but Xin's abstract leads with certified false *negatives*. The report words it precisely; the slide doesn't.
- The slide-11 7/8 note holds for Penalise and Oracle. Neutral's own push-beyond-Oracle value is not a pure rescale.
- Report: the zero-gradient counts (197/250, 193/250) are derived data. Read §6 and the related-work wording.
- F1 is unreviewed and on no slide. Slide 10 is untouched, as you asked.
