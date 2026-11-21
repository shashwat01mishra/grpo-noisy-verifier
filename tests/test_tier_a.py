"""Fast, deterministic checks on the tabular Tier A code (no GPU, no network).

1. The walkthrough's toy example gives exactly the advantages printed in docs/tier_a_walkthrough.md.
2. Group advantages are zero-sum, and Neutral's leave-one-out advantage obeys its stated identity.
3. The report scripts reproduce the recorded results*.md. They run in a temporary COPY of
   experiments/tier_a, so the committed results are never written to.
"""
import filecmp
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

import tier_a as TA

HERE = os.path.dirname(os.path.abspath(__file__))
TIER_A_DIR = os.path.abspath(os.path.join(HERE, "..", "experiments", "tier_a"))

# Toy group from the walkthrough: 8 attempts, habit attempts (b = 1) are 4, 5, 6 (1-indexed).
TOY = dict(r=np.array([1, 1, 1, 1, 1, 1, 0, 0]),
           flag=np.array([0, 0, 0, 1, 1, 1, 0, 0]),
           t=np.array([1, 1, 1, 1, 0, 0, 0, 0]))
TOY_ADVANTAGES = {
    "DrGRPO":   [.25] * 6 + [-.75] * 2,
    "Neutral":  [.5] * 3 + [0] * 3 + [-.75] * 2,
    "Penalise": [.625] * 3 + [-.375] * 5,
    "Oracle":   [.5] * 4 + [-.5] * 4,
}


def random_groups(n=300, seed=0):
    """Random (r, flag, t) groups of size G. Flagged implies accepted; truth implies accepted."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        t = (rng.random(TA.G) < 0.4).astype(int)
        r = np.maximum(t, (rng.random(TA.G) < 0.4).astype(int))
        flag = ((r == 1) & (rng.random(TA.G) < 0.5)).astype(int)
        yield r, flag, t


@pytest.mark.parametrize("method", TA.METHODS)
def test_toy_example_matches_walkthrough(method):
    got = TA.group_advantages(method, **TOY)
    np.testing.assert_allclose(got, TOY_ADVANTAGES[method], atol=1e-12)


@pytest.mark.parametrize("method", TA.METHODS)
def test_group_advantages_sum_to_zero(method):
    for r, flag, t in random_groups():
        assert abs(TA.group_advantages(method, r, flag, t).sum()) < 1e-12


def test_neutral_is_leave_one_out_scaled_mean_baseline():
    """For m >= 2 unflagged: A = r - mean(other unflagged) = m/(m-1) * (r - mean(all m unflagged)).
    Flagged responses get 0; with m <= 1 nothing can be compared, so everything is 0."""
    checked = 0
    for r, flag, t in random_groups():
        adv = TA.group_advantages("Neutral", r, flag, t)
        un = flag == 0
        m = int(un.sum())
        np.testing.assert_array_equal(adv[~un], 0.0)
        if m <= 1:
            np.testing.assert_array_equal(adv, 0.0)
            continue
        c = m / (m - 1)
        np.testing.assert_allclose(adv[un], c * (r[un] - r[un].mean()), atol=1e-12)
        checked += 1
    assert checked > 100        # the random groups must actually exercise the identity


@pytest.mark.parametrize("method,field", [("DrGRPO", "r"), ("Neutral", "r"),
                                          ("Penalise", "r"), ("Oracle", "t")])
@pytest.mark.parametrize("c", [0.5, 2.0, 7.0])
def test_advantages_scale_linearly_with_reward(method, field, c):
    """Multiplying the reward by c > 0 multiplies the advantages by c (no hidden normalisation)."""
    for r, flag, t in random_groups(n=50):
        base = TA.group_advantages(method, r, flag, t)
        r2, t2 = (r * c, t) if field == "r" else (r, t * c)
        got = TA.group_advantages(method, r2, flag, t2)
        np.testing.assert_allclose(got, c * base, atol=1e-12)


REPORTS = [("make_report.py", "results.md"),
           ("make_report_loo.py", "results_loo.md"),
           ("make_report_i4_u5.py", "results_i4_u5.md")]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    """Run all three report scripts once in a temp copy of tier_a; the repo copy is never touched."""
    work = tmp_path_factory.mktemp("tier_a_copy") / "tier_a"
    shutil.copytree(TIER_A_DIR, work, ignore=shutil.ignore_patterns("__pycache__"))
    for script, _ in REPORTS:
        res = subprocess.run([sys.executable, script], cwd=work, capture_output=True, text=True)
        assert res.returncode == 0, f"{script} failed:\n{res.stderr[-2000:]}"
    return work


@pytest.mark.parametrize("script,md", REPORTS)
def test_report_reproduces_recorded_results(regenerated, script, md):
    recorded = os.path.join(TIER_A_DIR, md)
    assert filecmp.cmp(os.path.join(regenerated, md), recorded, shallow=False), \
        f"{script} no longer reproduces {md}"
