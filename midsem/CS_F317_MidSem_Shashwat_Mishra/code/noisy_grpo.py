"""
Policy-gradient learning from a noisy verifier
==============================================

How does GRPO's baseline hold up when the reward is unreliable?

Testbed (a "one-token language model"):
  * S problems, each with A candidate answers; exactly one is correct.
  * Policy: pi(a|s) = softmax(theta[s, :]), theta is an S x A table of logits.
  * Verifier: reports the true reward r(s,a) in {0,1}, but flips it with
    probability eta, independently on every call.

Learning rule (REINFORCE with a baseline b):
      theta[s] += lr * mean_over_samples[ (r_tilde - b) * (e_a - pi(.|s)) ]
  where e_a - pi(.|s) = grad of log pi(a|s) for a softmax policy.

The only thing that changes between arms is how b is chosen.
"""
import numpy as np

ARMS = ["none", "moving_avg", "critic", "group_loo", "group_mean", "group_std"]
ARM_LABELS = {
    "none": "No baseline",
    "moving_avg": "Moving average",
    "critic": "Critic V(s)",
    "group_loo": "Group mean, leave-one-out",
    "group_mean": "Group mean (GRPO, no std)",
    "group_std": "GRPO (mean + std)",
}


def softmax(theta):
    z = theta - theta.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class Testbed:
    """S problems x A answers, one correct answer per problem, noisy verifier."""

    def __init__(self, n_problems=20, n_answers=8, seed=0):
        rng = np.random.default_rng(seed)
        self.S, self.A = n_problems, n_answers
        self.correct = rng.integers(n_answers, size=n_problems)   # a*(s)

    def reward(self, s, a):
        """True reward r(s, a): 1 if a is the correct answer to s, else 0."""
        return (a == self.correct[s]).astype(float)

    def verify(self, s, a, eta, rng):
        """Noisy verdict: the true reward, flipped with probability eta."""
        r = self.reward(s, a)
        flip = rng.random(r.shape) < eta
        return np.where(flip, 1.0 - r, r)

    def accuracy(self, theta):
        """Clean pass rate: mean over problems of pi(a*|s), scored with the TRUE reward."""
        pi = softmax(theta)
        return pi[np.arange(self.S), self.correct].mean()


def sample_answers(pi, k, rng):
    """Draw k answers per problem from pi (S x A). Returns an S x k array of answer indices."""
    cdf = np.cumsum(pi, axis=1)
    u = rng.random((pi.shape[0], k))
    a = (u[..., None] > cdf[:, None, :]).sum(-1)
    return np.minimum(a, pi.shape[1] - 1)


def advantages(arm, rt, b_avg, V, k):
    """Reward minus baseline, for an S x k array of noisy verdicts rt."""
    if arm == "none":
        return rt
    if arm == "moving_avg":                       # one number shared by all problems
        return rt - b_avg
    if arm == "critic":                           # one learned value per problem
        return rt - V[:, None]
    if arm == "group_loo":                        # mean of the OTHER k-1 verdicts (unbiased)
        return rt - (rt.sum(1, keepdims=True) - rt) / (k - 1)
    if arm == "group_mean":                       # GRPO's mean, self included
        return rt - rt.mean(1, keepdims=True)
    if arm == "group_std":                        # GRPO as used in practice: (r - mean) / std
        m, sd = rt.mean(1, keepdims=True), rt.std(1, keepdims=True)
        return np.where(sd > 0, (rt - m) / (sd + 1e-8), 0.0)
    raise ValueError(arm)


def train(arm, eta, k=4, steps=1500, lr=0.1, seed=0, env_seed=0,
          lam=0.05, beta=0.1, log_every=10):
    """
    Train one arm. Every step: all S problems, k answers each (same budget for every arm).
    Returns the clean-accuracy curve logged every `log_every` steps.
    """
    env = Testbed(seed=env_seed)
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.S, env.A))
    b_avg, V = 0.0, np.zeros(env.S)
    rows, cols = np.arange(env.S)[:, None], np.arange(k)[None, :]
    curve = []
    for t in range(steps):
        if t % log_every == 0:
            curve.append(env.accuracy(theta))
        pi = softmax(theta)
        a = sample_answers(pi, k, rng)                         # S x k
        rt = env.verify(np.arange(env.S)[:, None], a, eta, rng)  # S x k noisy verdicts
        adv = advantages(arm, rt, b_avg, V, k)                 # computed BEFORE baselines update
        onehot = np.zeros((env.S, k, env.A))
        onehot[rows, cols, a] = 1.0
        grad = (adv[..., None] * (onehot - pi[:, None, :])).mean(1)   # S x A
        theta += lr * grad
        b_avg += lam * (rt.mean() - b_avg)                     # update baselines AFTER
        V += beta * (rt.mean(1) - V)
    curve.append(env.accuracy(theta))
    return np.array(curve)


def steps_to_threshold(arm, eta, thr=0.8, k=4, lr=1.0, seed=0, env_seed=0,
                       max_steps=3000, lam=0.05, beta=0.1):
    """Number of updates until clean accuracy first reaches `thr` (np.nan if never)."""
    env = Testbed(seed=env_seed)
    rng = np.random.default_rng(seed)
    theta = np.zeros((env.S, env.A))
    b_avg, V = 0.0, np.zeros(env.S)
    rows, cols = np.arange(env.S)[:, None], np.arange(k)[None, :]
    for t in range(max_steps):
        if env.accuracy(theta) >= thr:
            return t
        pi = softmax(theta)
        a = sample_answers(pi, k, rng)
        rt = env.verify(np.arange(env.S)[:, None], a, eta, rng)
        adv = advantages(arm, rt, b_avg, V, k)
        onehot = np.zeros((env.S, k, env.A))
        onehot[rows, cols, a] = 1.0
        theta += lr * (adv[..., None] * (onehot - pi[:, None, :])).mean(1)
        b_avg += lam * (rt.mean() - b_avg)
        V += beta * (rt.mean(1) - V)
    return np.nan


# ---------------------------------------------------------------------------
# Exact gradient variance
# ---------------------------------------------------------------------------
# A single-sample gradient: pick a problem s uniformly, sample a ~ pi(.|s), get the
# noisy verdict rt, and form g = (rt - b_s) * (e_a - pi_s) in row s (zero elsewhere).
# Everything is a finite sum over (s, a, flip), so its mean and variance are exact.

def exact_moments(theta, env, eta, b, group_k=None):
    """
    Exact E||g||^2 and ||E g||^2 for a single-sample gradient.
      b       : length-S array of baselines (fixed, not depending on the sample).
      group_k : if given, adds the leave-one-out group baseline's own variance
                Var(m_s) = qbar_s (1 - qbar_s) / (k - 1)   (result R3).
    """
    pi = softmax(theta)
    S, A = pi.shape
    second, mean_sq = 0.0, 0.0
    for s in range(S):
        r = (np.arange(A) == env.correct[s]).astype(float)
        q = eta + (1 - 2 * eta) * r                       # expected verdict per answer
        G = np.eye(A) - pi[s]                             # row a = e_a - pi_s
        n2 = (G ** 2).sum(1)                              # ||e_a - pi_s||^2
        extra = 0.0
        if group_k is not None:
            qbar = (pi[s] * q).sum()
            extra = qbar * (1 - qbar) / (group_k - 1)
        # E[(rt - b)^2 | a] = Var(rt | a) + (q_a - b)^2,  Var(rt | a) = eta (1 - eta)
        second += (pi[s] * (eta * (1 - eta) + (q - b[s]) ** 2 + extra) * n2).sum() / S
        mean_row = (pi[s] * (q - b[s]))[:, None] * G
        mean_sq += (mean_row.sum(0) ** 2).sum() / S ** 2
    return second, mean_sq


def baseline_values(kind, theta, env, eta, b_avg=None, V=None):
    """Baseline per problem for the exact-variance calculation."""
    pi = softmax(theta)
    S, A = pi.shape
    R = (np.arange(A)[None, :] == env.correct[:, None]).astype(float)
    Q = eta + (1 - 2 * eta) * R
    qbar = (pi * Q).sum(1)                                  # reported pass rate per problem
    if kind == "none":
        return np.zeros(S)
    if kind == "moving_avg":
        return np.full(S, qbar.mean() if b_avg is None else b_avg)
    if kind in ("critic", "group_loo"):                     # ideal critic tracks qbar exactly
        return qbar if V is None or kind == "group_loo" else V
    if kind == "oracle":                                    # variance-minimising b*
        n2 = 1 - 2 * pi + (pi ** 2).sum(1, keepdims=True)
        return (pi * Q * n2).sum(1) / (pi * n2).sum(1)
    raise ValueError(kind)


def exact_trcov(kind, theta, env, eta, k=4, **kw):
    """Exact trace of the covariance of a single-sample gradient, and its mean^2 (signal)."""
    b = baseline_values(kind, theta, env, eta, **kw)
    gk = k if kind == "group_loo" else None
    second, mean_sq = exact_moments(theta, env, eta, b, group_k=gk)
    return second - mean_sq, mean_sq


def mc_trcov(kind, theta, env, eta, k=4, n=200_000, seed=0, **kw):
    """Monte Carlo estimate of the same quantity, to check exact_trcov."""
    rng = np.random.default_rng(seed)
    pi = softmax(theta)
    S, A = pi.shape
    s = rng.integers(S, size=n)
    cdf = np.cumsum(pi[s], axis=1)
    a = np.minimum((rng.random(n)[:, None] > cdf).sum(1), A - 1)
    rt = env.verify(s, a, eta, rng)
    if kind == "group_loo":
        others = np.minimum((rng.random((n, k - 1))[..., None] > cdf[:, None, :]).sum(-1), A - 1)
        ro = env.verify(np.repeat(s[:, None], k - 1, 1), others, eta, rng)
        b = ro.mean(1)
    else:
        b = baseline_values(kind, theta, env, eta, **kw)[s]
    G = -pi[s].copy()
    G[np.arange(n), a] += 1.0
    coef = (rt - b)[:, None] * G                          # n x A, the nonzero row of each g
    second = (coef ** 2).sum(1).mean()
    mean = np.zeros((S, A))
    np.add.at(mean, s, coef)
    mean /= n
    return second - (mean ** 2).sum(), (mean ** 2).sum()
