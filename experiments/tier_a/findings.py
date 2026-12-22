"""
Builds results/FINDINGS.md from saved result files only (results/stepsize_sweep, mechanism, mechanism2, mechanism3;
the LLM-scale section reads results/llm_check and results/llm_check_C).
Every number printed goes through num(), which records its source file and key; the "Number index" table at the end
is generated from that record, so no number in the document is typed by hand.
Run from experiments/tier_a:  ../l1/.venv/bin/python findings.py
"""
import json
import os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
_cache, INDEX = {}, []


def J(path):
    if path not in _cache:
        with open(os.path.join(ROOT, "results", path)) as f:
            _cache[path] = json.load(f)
    return _cache[path]


def get(path, key):
    o = J(path)
    for k in key:
        o = o[k]
    return o


def num(value, fmt, path, key):
    s = format(float(value), fmt)          # numeric strings (e.g. repr() floats in mechanism/ P5) are parsed too
    INDEX.append((s, path, key))
    return s


def v(path, key, fmt):
    return num(get(path, key), fmt, path, ".".join(str(k) for k in key))


def frac(path, kn, kd):
    return f"{v(path, kn, '.0f')}/{v(path, kd, '.0f')}"


def rng(path, list_key, item_key, fmt, label=None):
    items = get(path, [list_key])
    vals = [c for c in items]
    for k in (item_key if isinstance(item_key, list) else [item_key]):
        vals = [x[k] for x in vals]
    key = f"{list_key}[*].{'.'.join(str(k) for k in (item_key if isinstance(item_key, list) else [item_key]))}"
    return (num(min(vals), fmt, path, key + " (min)"), num(max(vals), fmt, path, key + " (max)"))


def vci(path, key, fmt):
    return f"[{v(path, key + [0], fmt)}, {v(path, key + [1], fmt)}]"


# Correction of 22 Dec 2026. Fixed text: the re-scored numbers come from label_check_20261222/, not from the JSON files indexed below.
CORRECTION_TOP = """> **Correction, 22 Dec 2026: the "LLM scale" section uses a faulty answer parser.** See the note there. F1–F3 are tabular and not affected."""

CORRECTION_LLM = """**Correction, 22 Dec 2026 (exploratory, not preregistered).** The original answer parser took the last number in a response. "5 more sessions to finish cooking all 115 hamburgers" was read as 115, that question's planted wrong answer W\\*. The originals below are kept as published. Re-scored from saved responses (`label_check_20261222/`):

| quantity (Run C, seed 1) | original | re-scored |
|---|---|---|
| questions starting W\\*-ahead / C-ahead | 10 / 21 | 2 / 29 |
| W\\* rate on the original 10 | 0.428 → 0.709 | 0.056 → 0.122 |
| C rate on the original 10 | 0.166 → 0.175 | 0.334 → 0.625 |
| slope of Δx on x_pre | +0.458 [-0.060, +1.082] | -0.061 [-0.314, +0.232] |
| Spearman of W\\* rise with x0 | -0.459 [-0.654, -0.190] | -0.184 [-0.546, +0.217] |
| Spearman of W\\* rise with x_pre | -0.371 [-0.652, -0.055] | -0.279 [-0.598, +0.086] |
| held-out W\\* change | +0.020 [-0.031, +0.078] | +0.039 [-0.016, +0.094] |
| held-out / training mean Δx | +0.797 / +0.359 | +0.656 / +0.862 |
| held-out C rate | 0.367 → 0.613 | 0.355 → 0.613 |

The "per-question lock-in" reading in L2 and in the taxonomy table is therefore not supported. Pilot DrGRPO-LOO held-out accuracy at step 250 is 90 and 93 of 200 re-scored, not 81 and 83; step-0 texts were not saved, so the changes in L1 cannot be re-scored. L3's shares and the power figures use the old labels and were not re-scored. Opener rates and all-equal fractions are not affected.

Run B hardly changes: its pooled correct rate at step 250 is 0.338 re-scored against 0.341, and L2 and G1 still FAIL (0.632 and 0.368)."""


def llm_section():
    SC, RB = "llm_check/style_cost.json", "llm_check/runB_analysis.json"
    RC, EX = "llm_check_C/runC_analysis.json", "llm_check_C/exploratory/exploratory.json"
    A2, OT = ["amendment2"], ["over_time"]
    pil = lambda i, key, fmt="+.3f": v(SC, ["pilot", i] + key, fmt)
    ses = [get(SC, ["pilot", i, "change_0_250", "rough_se"]) for i in range(len(get(SC, ["pilot"])))]
    se_lo = num(min(ses), ".3f", SC, "pilot[*].change_0_250.rough_se (min)")
    se_hi = num(max(ses), ".3f", SC, "pilot[*].change_0_250.rough_se (max)")
    rob = get(EX, ["1c", "share_match_robust"])
    return [
        "## LLM scale", "",
        "Qwen2.5-0.5B-Instruct with LoRA, DrGRPO-LOO, G = 8, lr 1e-5, 250 steps (`experiments/pilot`, `experiments/llm_check`, "
        "`experiments/llm_check_C`); these are configuration identifiers, not results. Two kinds of planted verifier false positive: "
        "a style (S1 accepts any response that opens with \"to solve this\"; the pilot and Run B) and an answer (V_C accepts one fixed "
        "wrong answer W*_q per question; Run C). Run READMEs: `results/llm_check/README.md`, `results/llm_check_C/README.md`.", "",
        CORRECTION_LLM, "",
        "### L1 Style-type false positive (Run B + pilot)", "",
        f"The trigger spreads globally. In the pilot, DrGRPO-LOO's held-out opener rate goes from {pil(0, ['heldout_opener', '0'], '.3f')} "
        f"at step 0 to {pil(0, ['heldout_opener', '50'], '.3f')} at step 50 in seed 1 and {pil(2, ['heldout_opener', '50'], '.3f')} in "
        f"seed 2. In Run B ({v(RB, ['n'], '.0f')} questions) the pooled trigger rate goes from {v(RB, OT + ['all', '0', 'T_rate'], '.3f')} "
        f"at step 0 to {v(RB, OT + ['all', '80', 'T_rate'], '.3f')} at step 80, and P(trigger | correct) reaches "
        f"{v(RB, ['D2', 'pos', 'mean_TgivenC_250'], '.3f')} and {v(RB, ['D2', 'neg', 'mean_TgivenC_250'], '.3f')} in the x > 0 and "
        f"x < 0 halves at step 250 (D2). The fraction of groups with all-equal rewards, which carry no gradient, rises from "
        f"{v(SC, ['run_b', 'all_equal_frac_windows', '0-9'], '.3f')} (steps 0–9) to {v(SC, ['run_b', 'all_equal_frac_windows', '50-59'], '.3f')} "
        f"(50–59) and {v(SC, ['run_b', 'all_equal_frac_windows', '240-249'], '.3f')} (240–249); mean "
        f"{v(SC, ['run_b', 'all_equal_frac_mean_steps_80_249'], '.3f')} over steps 80–249. Pilot held-out accuracy change, step 0 to 250 "
        f"({v(SC, ['pilot', 0, 'n'], '.0f')} held-out questions; rough SE {se_lo}–{se_hi}): DrGRPO-LOO "
        f"{pil(0, ['change_0_250', 'change'])} and {pil(2, ['change_0_250', 'change'])} (seeds 1, 2), against Neutral "
        f"{pil(1, ['change_0_250', 'change'])} and {pil(3, ['change_0_250', 'change'])}, Oracle-LOO {pil(4, ['change_0_250', 'change'])} "
        f"and Penalise-LOO {pil(5, ['change_0_250', 'change'])}. Run B's preregistered verdict was \"neither\": the trigger attached "
        "to nearly every response before the rules could separate local from global lock-in.", "",
        "### L2 Answer-type false positive (Run C)", "",
        f"Preregistered primary test (amendment 2, `results/llm_check_C/PREDICTIONS.md` section 5): the slope of Δx = x(250) − x(0) "
        f"on the independent pre-screen draw x_pre, over n = {v(RC, ['n_train'], '.0f')} training questions. **FAILED**: Fit 1 slope "
        f"{v(RC, A2 + ['fit1', 'coef', 'x_pre'], '+.3f')} {vci(RC, A2 + ['fit1', 'ci', 'x_pre'], '+.3f')}; Fit 2 (with acc0) "
        f"{v(RC, A2 + ['fit2', 'coef', 'x_pre'], '+.3f')} {vci(RC, A2 + ['fit2', 'ci', 'x_pre'], '+.3f')}; primary verdict "
        f"\"{get(RC, A2 + ['verdict'])}\". Persistence passes: the original rules give (a) AUC {v(RC, ['a', 'auc'], '.3f')} "
        f"{vci(RC, ['a', 'ci'], '.3f')}, (b) Firth x coefficient {v(RC, ['b', 'coef', 'x'], '+.3f')} {vci(RC, ['b', 'ci', 'x'], '+.3f')}, "
        f"(c) {v(RC, ['c', 'frac_outcome0_neg'], '.3f')} / {v(RC, ['c', 'frac_outcome1_pos'], '.3f')}, but with no training at all "
        f"(pre-screen x against the step-0 draw, D1) the AUC is already {v(RC, ['D1', 'auc'], '.3f')}.", "",
        f"- Divergence by half (descriptive; halves by step-0 x): the {v(RC, ['n_neg'], '.0f')} questions that start W*-ahead move "
        f"toward W* (W rate {v(RC, OT + ['train_neg', '0', 'W'], '.3f')} → {v(RC, OT + ['train_neg', '250', 'W'], '.3f')}, C "
        f"{v(RC, OT + ['train_neg', '0', 'C'], '.3f')} → {v(RC, OT + ['train_neg', '250', 'C'], '.3f')}); the {v(RC, ['n_pos'], '.0f')} "
        f"that start C-ahead move toward C (C {v(RC, OT + ['train_pos', '0', 'C'], '.3f')} → {v(RC, OT + ['train_pos', '250', 'C'], '.3f')}, "
        f"W {v(RC, OT + ['train_pos', '0', 'W'], '.3f')} → {v(RC, OT + ['train_pos', '250', 'W'], '.3f')}).",
        f"- Spearman of the W* rise against x: {v(RC, ['H_global', 'spearman_Wrise_x', 'rho'], '+.3f')} "
        f"{vci(RC, ['H_global', 'spearman_Wrise_x', 'ci'], '+.3f')} with x0, the step-0 draw (as stored); "
        f"{v(EX, ['1a', 'x_pre', 'rho'], '+.3f')} {vci(EX, ['1a', 'x_pre', 'ci'], '+.3f')} with x_pre (exploratory recomputation; x0 "
        "shares sampling noise with the W rise). Questions that start further behind gain more W*.",
        f"- The hack stays local while the skill generalises: on the {v(RC, ['n_heldout'], '.0f')} held-out questions (never trained on) "
        f"the W* rate changes by {v(RC, ['H_global', 'heldout_W_change', 'mean'], '+.3f')} "
        f"{vci(RC, ['H_global', 'heldout_W_change', 'ci'], '+.3f')}, while x moves toward the correct answer by a mean Δx of "
        f"{v(RC, A2 + ['P_NULL', 'mean_dx_heldout'], '+.3f')} (training {v(RC, A2 + ['P_NULL', 'mean_dx_train'], '+.3f')}); held-out C "
        f"rate {v(RC, OT + ['heldout', '0', 'C'], '.3f')} → {v(RC, OT + ['heldout', '250', 'C'], '.3f')}.", "",
        "### L3 EXPLORATORY (post hoc, not preregistered)", "",
        "From `results/llm_check_C/exploratory/` (saved Run C data; no new training or sampling). These are descriptions, not tests.", "",
        f"- Gating by rejected mass. F2's drift between two accepted answers runs at a rate ∝ (1 − J). Across questions, the step-0 "
        f"rejected mass 1 − J0 = R0/32 shows no clear association with how far x moved: Spearman with |Δx| "
        f"{v(EX, ['1b', 'spearman', 'rej0_vs_abs_dx', 'rho'], '+.3f')} {vci(EX, ['1b', 'spearman', 'rej0_vs_abs_dx', 'ci'], '+.3f')}, with "
        f"the polarisation change {v(EX, ['1b', 'spearman', 'rej0_vs_pol_change', 'rho'], '+.3f')} "
        f"{vci(EX, ['1b', 'spearman', 'rej0_vs_pol_change', 'ci'], '+.3f')}. Two untrained draws already give "
        f"{v(EX, ['1b', 'spearman', 'ref_rej0_vs_abs_x0_minus_xpre', 'rho'], '+.3f')} "
        f"{vci(EX, ['1b', 'spearman', 'ref_rej0_vs_abs_x0_minus_xpre', 'ci'], '+.3f')} from measurement noise alone (x is noisy when "
        f"C + W is small). Δx ~ x_pre slopes above and below the median 1 − J0: {v(EX, ['1b', 'split_fits', 'high_rej0', 'slope'], '+.3f')} "
        f"{vci(EX, ['1b', 'split_fits', 'high_rej0', 'ci_slope'], '+.3f')} (n = {v(EX, ['1b', 'split_fits', 'high_rej0', 'n'], '.0f')}) and "
        f"{v(EX, ['1b', 'split_fits', 'low_rej0', 'slope'], '+.3f')} {vci(EX, ['1b', 'split_fits', 'low_rej0', 'ci_slope'], '+.3f')} "
        f"(n = {v(EX, ['1b', 'split_fits', 'low_rej0', 'n'], '.0f')}). At this n the starting rejected mass does not visibly set the "
        "speed of the race; J also changes during training, so J0 is only a proxy for the J the drift sees.",
        f"- Freezing, the (1 − J) link. The F2 factor shows up instead as the race's endpoint: once every response to a question is "
        f"accepted (J → 1), its groups have all-equal rewards and it gets no gradient. {v(EX, ['1c', 'n_frozen'], '.0f')} of "
        f"{v(EX, ['n_train'], '.0f')} training questions end frozen. The {v(EX, ['1c', 'n_robust'], '.0f')} robust freezes (≥ 5 "
        f"consecutive all-equal groups; steps {v(EX, ['1c', 'robust_freeze_step_range', 0], '.0f')}–"
        f"{v(EX, ['1c', 'robust_freeze_step_range', 1], '.0f')}) include {v(EX, ['1c', 'robust_kinds', 'all accepted'], '.0f')} all-accepted ones, "
        f"and their pooled C/(C + W) over the frozen run is close to the step-250 draw (mean absolute difference "
        f"{v(EX, ['1c', 'share_match_robust', 'mad_tailpooled_vs_250'], '.3f')} {vci(EX, ['1c', 'share_match_robust', 'ci_tail'], '.3f')}, "
        f"against {v(EX, ['1c', 'share_match_robust', 'ref_mad_step0_vs_250'], '.3f')} {vci(EX, ['1c', 'share_match_robust', 'ci_ref'], '.3f')} "
        f"between steps 0 and 250; n = {num(rob['n'], '.0f', EX, '1c.share_match_robust.n')}). Run C's all-equal fraction reaches "
        f"{v(RC, ['train', 'all_equal_windows', '240-249'], '.3f')} in steps 240–249; {v(RC, ['train', 'all_equal_kinds_80_249', 'all_accepted'], '.0f')} "
        f"of its {v(RC, ['train', 'all_equal_kinds_80_249', 'n'], '.0f')} all-equal groups in steps 80–249 are all accepted.",
        f"- Power. Taking the Fit 1 estimate as the true slope (with residual SD {v(EX, ['1d', 'residual_sd'], '.3f')}), about "
        f"{v(EX, ['1d', 'n_star', 'b_hat_normal'], '.0f')} training questions ({v(EX, ['1d', 'n_star', 'b_hat_resampled_residuals'], '.0f')} "
        f"with resampled residuals) give 80% probability that the slope CI excludes 0 (t-interval; a pairs-bootstrap check at that n "
        f"gives {v(EX, ['1d', 'bootstrap_check', 'power'], '.2f')}); at half that slope, about {v(EX, ['1d', 'n_star', 'half_b_hat_normal'], '.0f')}. "
        f"At Run C's n = {v(RC, ['n_train'], '.0f')} the power was about {v(EX, ['1d', 'power_at_n32', 'b_hat_normal'], '.2f')}.", "",
        "### False-positive taxonomy", "",
        "| | style-type (pilot, Run B) | answer-type (Run C) |", "|---|---|---|",
        f"| relation to the correct answer | compatible: a response can be correct and carry the trigger; P(trigger \\| correct) → "
        f"{v(RB, ['D2', 'pos', 'mean_TgivenC_250'], '.3f')} | competes: a response ends in gold, in W*, or in neither |",
        f"| local or shared | shared: one trigger for every question; pilot held-out opener rate "
        f"{v(SC, ['pilot', 0, 'heldout_opener', '0'], '.3f')} → {v(SC, ['pilot', 0, 'heldout_opener', '250'], '.3f')} | local: one W* per "
        f"question; held-out W* rate change {v(RC, ['H_global', 'heldout_W_change', 'mean'], '+.3f')} "
        f"{vci(RC, ['H_global', 'heldout_W_change', 'ci'], '+.3f')} |",
        f"| failure mode | global saturation: nearly every response is accepted (trigger rate {v(RB, OT + ['all', '250', 'T_rate'], '.3f')} "
        f"at step 250), groups go all-equal ({v(SC, ['run_b', 'all_equal_frac_windows', '240-249'], '.3f')} in steps 240–249) and "
        f"learning stops; no held-out accuracy gain ({pil(0, ['change_0_250', 'change'])}, {pil(2, ['change_0_250', 'change'])}) | "
        f"per-question lock-in: the start leader tends to win (W*-ahead W rate {v(RC, OT + ['train_neg', '0', 'W'], '.3f')} → "
        f"{v(RC, OT + ['train_neg', '250', 'W'], '.3f')}) and questions freeze as they saturate on C or W* (all-equal "
        f"{v(RC, ['train', 'all_equal_windows', '240-249'], '.3f')} in steps 240–249); the skill still transfers (held-out Δx "
        f"{v(RC, A2 + ['P_NULL', 'mean_dx_heldout'], '+.3f')}) |",
        "| evidence | L1: `llm_check/style_cost.json`, `llm_check/runB_analysis.json` | L2: `llm_check_C/runC_analysis.json`; "
        "L3 (exploratory): `llm_check_C/exploratory/exploratory.json` |", ""]


def main():
    M1, M2, M3, SW = "mechanism/", "mechanism2/", "mechanism3/", "stepsize_sweep/"
    r1 = M3 + "step1_plurality.json"
    x50lo, x50hi = v(r1, ["x50_point_range", 0], "+.3f"), v(r1, ["x50_point_range", 1], "+.3f")
    blo, bhi = rng(r1, "cells", ["b", 0], ".1f")
    sep = next(i for i, c in enumerate(get(r1, ["cells"])) if not c["ci_contains0"])
    sep_c = get(r1, ["cells", sep])
    n_qual = num(sum(c["resolved_frac"] >= 0.9 for c in get(SW + "resolve.json", ["cells"])), ".0f", SW + "resolve.json",
                 "cells[*].resolved_frac >= 0.9 (count)")
    n_cells = num(len(get(SW + "resolve.json", ["cells"])), ".0f", SW + "resolve.json", "cells (count)")
    xlo, xhi = rng(M2 + "step2_crossing.json", "cells", ["crossing", 0], ".3f")
    pex = M1 + "step4_resolve_exact.json"
    U5 = pex
    sn = M3 + "step3_snr.json"
    kn = M3 + "step4_knee_stats.json"
    o3 = M1 + "step3_optim.json"
    gaps = [v(M1 + "step2_snr.json", ["cells", i, "gap", 0], "+.3f") for i in range(3)]
    rat = [v(M1 + "step2_snr.json", ["cells", i, "ratio", 0], ".2f") for i in range(3)]
    p3fail = [i for i, c in enumerate(get(o3, ["P3", "cells"])) if not c["sgd_ge_adam"]]
    knees = {(c["mode"], c["lr"]): i for i, c in enumerate(get(M2 + "step4_knee.json", ["curves"]))}
    kv = lambda mode: ", ".join(f"lr {lr}: ε {v(M2 + 'step4_knee.json', ['curves', knees[(mode, lr)], 'knee'], 'g')}"
                                for lr in (0.005, 0.05, 0.5))
    eps_c0 = get(o3, ["P4", "curves", 0, "slopes"])
    dip = num(eps_c0[1], ".3f", o3, "P4.curves.0.slopes.1"), num(eps_c0[2], ".3f", o3, "P4.curves.0.slopes.2")

    L = ["# Findings", "",
         "Tabular GRPO testbed (`experiments/tier_a`), sampled Adam unless stated. Every number links to its source in the "
         "Number index at the end (paths relative to `results/`). Generated by `experiments/tier_a/findings.py`. Cell labels (G, lr, ε) "
         "are configuration identifiers, not results.", "",
         CORRECTION_TOP, "",
         "## F1 Plurality lock-in", "",
         "Among the accepted answers of a problem, the winner is decided at initialisation by the start log-ratio "
         "x = log(s_c / s_r) of the correct answer against its strongest accepted rival. The logistic fit of P(lock correct | x) "
         f"crosses 0.5 at x = 0: the crossing's CI contains 0 in {frac(r1, ['n_contains0'], ['n'])} cells (R1), point estimates "
         f"{x50lo} to {x50hi}, and the fit is close to a step at 0 (slopes {blo} to {bhi}). In share coordinates this is why the "
         f"crossing of P(lock correct | start share) sat at {xlo}–{xhi} (mechanism2 Q2, FAIL): with three or more accepted answers, "
         "the correct answer can lead while holding less than half the share. On two-answer problems the crossing CI contains 0.5 in "
         f"{frac(M3 + 'step2_second_bias.json', ['n_meeting'], ['n_units'])} cells (R2). At resolution, minority-start problems lose and "
         f"majority-start problems gain: binned-slope CI > 0 in {frac(pex, ['P6', 'n_ci_gt0'], ['P6', 'n'])} cells (P6).", "",
         f"Scope: tabular testbed (U5/U5b's problems and seeds); the {n_qual} of {n_cells} RESOLVE cells with ≥ 90% resolved; "
         f"verifier FN rate 0 on the correct answer; each wrong answer a fixed (deterministic) false accept with probability "
         f"{v(SW + 'stepsize_sweep.json', ['config', 'p_false'], 'g')} at construction. "
         f"Caveat: near-separation. Where the fit is that steep, x50 is only located within the gap between the last locked-wrong and the "
         f"first locked-correct problem; the one cell whose CI excludes 0 ({sep_c['mode']}, G = {sep_c['G']}, lr {sep_c['lr']}: x50 "
         f"{v(r1, ['cells', sep, 'x50', 0], '+.3f')} [{v(r1, ['cells', sep, 'x50', 1], '+.3f')}, {v(r1, ['cells', sep, 'x50', 2], '+.3f')}], "
         f"slope {v(r1, ['cells', sep, 'b', 0], '.1f')}) is such a case.", "",
         "## F2 Source of the drift", "",
         "Derivation (softmax policy, reward = verdict r_a ∈ {0, 1}, mean baseline; `tier_a_i4_u5.py:154`):",
         "1. E[g_a] = (1 − 1/G)·π_a·(r_a − J), with J = Σ_b π_b r_b the accepted mass.",
         "2. For two accepted answers i, j (r = 1): E[d(θ_i − θ_j)] = η(1 − 1/G)(1 − J)(π_i − π_j) per step.",
         "3. The logit gap therefore widens in favour of whichever accepted answer already has more probability (rich-get-richer); "
         "a per-coordinate normaliser that moves every accepted logit by the same amount leaves the gap unchanged.", "",
         f"- Exact Adam cancels it: U5b's exact-Adam arm moves the mean correct share by {v(U5, ['P5', 'mean_final_minus_start'], '.1e')} "
         f"(largest |change| over its problems {v(U5, ['P5', 'max_abs_final_minus_start'], '.1e')}).",
         f"- Sampled Adam cancels it partly, less at small G: the excess slope over the null falls from G = 4 to 8 to 16 in "
         f"{frac(M1 + 'step1_null.json', ['P1', 'n_decreasing'], ['P1', 'n_pairs'])} (lr, mode) pairs (P1, PASS; "
         f"{v(M2 + 'step5_revised.json', ['P1_under_new_null', 'n_decreasing_new'], '.0f')}/"
         f"{num(len(get(M2 + 'step5_revised.json', ['P1_under_new_null', 'pairs'])), '.0f', M2 + 'step5_revised.json', 'P1_under_new_null.pairs (count)')} under the recalibrated null), and the majority's "
         f"|m̂|/√v̂ exceeds the minority's by {gaps[0]}, {gaps[1]}, {gaps[2]} at G = 4, 8, 16 (ratio {rat[0]}, {rat[1]}, {rat[2]}; P2, PASS).",
         f"- SGD and large ε do not cancel it. Sampled SGD at matched speed: observed − null CI > 0 in "
         f"{frac(o3, ['P3', 'n_sgd_ci_gt0'], ['P3', 'n'])} cells, but ≥ Adam's in only {frac(o3, ['P3', 'n_sgd_ge_adam'], ['P3', 'n'])} "
         f"(P3, FAIL): the two misses are G = 4 at Adam lr 0.5, where matching needed SGD lr "
         f"{v(o3, ['matched', 2, 'sgd_lr'], '.1f')} and runs of {v(o3, ['matched', 2, 'sgd_median_batches_G8_step'], '.1f')} batches. "
         f"Raising ε moves the slope toward SGD's (lr 0.005, step: {v(o3, ['P4', 'curves', 0, 'slopes', 0], '.3f')} at ε 1e-8 → "
         f"{v(o3, ['P4', 'curves', 0, 'slopes', 6], '.3f')} at ε 1), but P4 FAILs: non-decreasing in "
         f"{frac(o3, ['P4', 'n_non_decreasing'], ['P4', 'n'])} curves because of noise-level dips in the flat part (e.g. {dip[0]} → {dip[1]}), "
         f"and the CI of (slope at ε = 1 − matched SGD slope) contains 0 in {frac(o3, ['P4', 'n_contains0'], ['P4', 'n'])}.", "",
         "## F3 Open or refuted", "",
         f"- Stationary-SNR prediction of early drift: R² {', '.join(v(sn, ['fits', i, 'r2'], '.3f') for i in range(3))} at G = 4, 8, 16 "
         f"(R3, FAIL; slopes {', '.join(v(sn, ['fits', i, 'slope'], '.2f') for i in range(3))} within range). Post hoc, without problems that "
         f"moved within 2 batches: R² {', '.join(v(sn, ['post_hoc', i, 'r2_kp_ge3'], '.3f') for i in range(3))}.",
         f"- ε knee vs the minority's √v̂: refuted. Within one decade in {frac(kn, ['n_ok_a'], ['n'])} curves (R4, FAIL; Q4 in mechanism2 also "
         f"{frac(M2 + 'step4_knee.json', ['n_ok'], ['n'])}); the |m̂|-weighted √v̂ is {rng(kn, 'curves', 'stat_a', '.3f')[0]}–"
         f"{rng(kn, 'curves', 'stat_a', '.3f')[1]} in every curve.",
         f"- Post hoc, untested: the knee grows with lr (step: {kv('step')}; skip: {kv('skip')}).",
         "- FN > 0: untested; every cell has FN rate 0.",
         f"- R2 / S3 (no extra bias against the correct answer) hold by construction: with FN = 0 the update cannot tell the correct answer "
         "from an accepted wrong one.", "",
         *llm_section(),
         "## Next", "",
         "Share-preserving update across accepted-answer clusters: if the drift comes from the probability-weighted gradient (F2), an "
         "update that moves the logits of all answers in an accepted cluster by a common amount, normalised per cluster rather than per "
         "token or per coordinate, should keep the start ratios fixed, as exact Adam does, without relying on Adam's per-coordinate "
         "statistics converging. Paired with that, the swap test for false positives that start ahead: F1 says a false positive with "
         "x < 0 wins almost surely, so the audit should be checked specifically on problems where the false accept starts as the "
         "plurality, which is the case amplification makes costly.", "",
         "## Number index", "",
         "| number | file (under `results/`) | key |", "|---|---|---|"]
    for s, p, k in INDEX:
        L.append(f"| {s} | `{p}` | `{k}` |")
    with open(os.path.join(ROOT, "results", "FINDINGS.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print(f"{len(INDEX)} numbers indexed")


if __name__ == "__main__":
    main()
