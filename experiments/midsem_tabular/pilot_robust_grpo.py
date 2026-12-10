"""
Pilot experiments for the end-sem scope: making GRPO robust to a noisy verifier
without replacing the verifier.

Three experiments, all in a small tabular testbed (problems x 8 answers, one
correct answer per problem, a softmax policy per problem):

  P1  Noise estimation without an answer key.
      EM over the verifier's verdicts, using only the fact that each problem has
      exactly one correct answer. Recovers the false-tick rate (rho_plus) and the
      false-cross rate (rho_minus), and P(each response is correct).

  P2  Self-calibrated GRPO.
      Same group-mean baseline as GRPO, but the 0/1 verdict is replaced by the
      posterior P(response is correct) computed inside each group, with the noise
      rates estimated online by P1's EM. Compared with clean and noisy training.

  P3  How much noise gets past DAPO's filter (exact calculation, no simulation).

Run:  python pilot_robust_grpo.py      (writes results/pilot_results.json)
"""
import json
import os
import numpy as np

A = 8  # answers per problem
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------- noisy checker
def noisy_verdicts(is_correct, rho_plus, rho_minus, rng):
    """Flip the true 0/1 reward: a wrong answer gets a tick with prob rho_plus,
    a right answer gets a cross with prob rho_minus. Independent per call."""
    u = rng.random(is_correct.shape)
    return np.where(is_correct == 1, (u > rho_minus), (u < rho_plus)).astype(int)


# ---------------------------------------------------------------- EM (P1)
def answer_counts(ans, v):
    """For each group, count ticks (n1) and crosses (n0) per answer.
    ans, v: (N, G) arrays.  Returns n1, n0 with shape (N, A)."""
    onehot = (ans[..., None] == np.arange(A)).astype(float)   # (N, G, A)
    n1 = (onehot * v[..., None]).sum(1)
    n0 = (onehot * (1 - v[..., None])).sum(1)
    return n1, n0


def posterior_correct_answer(n1, n0, rho_plus, rho_minus):
    """P(answer a is the correct one | verdicts in the group), uniform prior.
    If a is correct: its ticks are true ticks, its crosses are false crosses,
    every other answer's ticks are false ticks."""
    T1 = n1.sum(1, keepdims=True)
    T0 = n0.sum(1, keepdims=True)
    logL = (n1 * np.log(1 - rho_minus) + n0 * np.log(rho_minus)
            + (T1 - n1) * np.log(rho_plus) + (T0 - n0) * np.log(1 - rho_plus))
    logL -= logL.max(1, keepdims=True)
    post = np.exp(logL)
    return post / post.sum(1, keepdims=True)


def em_noise_rates(ans, v, iters=150, rho_plus=0.05, rho_minus=0.05):
    """Estimate (rho_plus, rho_minus) from verdicts alone. No answer key."""
    n1, n0 = answer_counts(ans, v)
    T1, T0 = n1.sum(1), n0.sum(1)
    for _ in range(iters):
        post = posterior_correct_answer(n1, n0, rho_plus, rho_minus)
        right_ticked = (post * n1).sum()          # expected true ticks
        right_crossed = (post * n0).sum()         # expected false crosses
        wrong_ticked = (T1 - (post * n1).sum(1)).sum()
        wrong_crossed = (T0 - (post * n0).sum(1)).sum()
        rho_minus = np.clip(right_crossed / (right_ticked + right_crossed), 1e-4, 0.49)
        rho_plus = np.clip(wrong_ticked / (wrong_ticked + wrong_crossed), 1e-4, 0.49)
    return float(rho_plus), float(rho_minus)


def simulate_static(P, G, rho_plus, rho_minus, seed):
    """One batch of P problems x G responses from a fixed random policy."""
    rng = np.random.default_rng(seed)
    ans = np.zeros((P, G), int)
    corr = np.zeros(P, int)
    v = np.zeros((P, G), int)
    for p in range(P):
        c = rng.integers(A)
        logits = rng.normal(0, 1.5, A)
        logits[c] += rng.normal(-1.0, 2.0)          # varied difficulty
        pi = np.exp(logits) / np.exp(logits).sum()
        ans[p] = rng.choice(A, size=G, p=pi)
        corr[p] = c
        v[p] = noisy_verdicts((ans[p] == c).astype(int), rho_plus, rho_minus, rng)
    is_correct = (ans == corr[:, None]).astype(int)
    return ans, corr, is_correct, v


def run_p1():
    rows = []
    for (rp, rm) in [(0.10, 0.20), (0.20, 0.10), (0.05, 0.30)]:
        for P in (50, 200, 1000):
            ans, corr, is_correct, v = simulate_static(P, 8, rp, rm, seed=P)
            est_p, est_m = em_noise_rates(ans, v)
            n1, n0 = answer_counts(ans, v)
            post = posterior_correct_answer(n1, n0, est_p, est_m)
            p_resp = np.take_along_axis(post, ans, 1)
            raw_acc = float((v == is_correct).mean())
            den_acc = float(((p_resp > 0.5) == is_correct).mean())
            rows.append(dict(true_plus=rp, true_minus=rm, P=P,
                             est_plus=round(est_p, 3), est_minus=round(est_m, 3),
                             raw_acc=round(raw_acc, 3), denoised_acc=round(den_acc, 3)))
    return rows


# ---------------------------------------------------------------- training (P2)
def make_problems(P, rng):
    """Initial logits per problem; the correct answer starts anywhere from rare
    to common, so the batch mixes hard and easy problems."""
    theta = rng.normal(0, 0.5, (P, A))
    correct = rng.integers(A, size=P)
    theta[np.arange(P), correct] += rng.uniform(-2.0, 1.0, P)
    return theta, correct


def train(method, rho_plus, rho_minus, seed, P=20, G=8, steps=600, lr=0.5,
          warmup=30, return_final=False):
    """method: 'clean'  - true 0/1 reward
               'noisy'  - verifier's 0/1 verdict
               'self'   - posterior P(correct) with EM-estimated noise rates
               'oracle' - posterior P(correct) with the true noise rates
    Advantage = reward - group mean (GRPO's baseline, no std division).

    'self' estimates the rates from all groups seen in the first `warmup` steps
    and then freezes them. Estimating later fails: once the policy has settled,
    every group repeats one answer, so there is no contradiction left to read
    the noise from. The rates belong to the checker, not the policy, so a
    frozen estimate stays valid."""
    rng = np.random.default_rng(seed)
    theta, correct = make_problems(P, rng)
    acc_curve, est_curve = [], []
    buf_ans, buf_v = [], []
    est = (0.05, 0.05)
    for t in range(steps):
        pi = np.exp(theta - theta.max(1, keepdims=True))
        pi /= pi.sum(1, keepdims=True)
        acc_curve.append(float(pi[np.arange(P), correct].mean()))
        ans = np.array([rng.choice(A, size=G, p=pi[p]) for p in range(P)])
        is_correct = (ans == correct[:, None]).astype(int)
        v = noisy_verdicts(is_correct, rho_plus, rho_minus, rng)

        if method == 'clean':
            r = is_correct.astype(float)
        elif method == 'noisy':
            r = v.astype(float)
        else:
            if method == 'oracle':
                rp, rm = rho_plus, rho_minus
            else:  # 'self': EM on everything seen during warm-up, then frozen
                if t < warmup:
                    buf_ans.append(ans); buf_v.append(v)
                    est = em_noise_rates(np.concatenate(buf_ans), np.concatenate(buf_v),
                                         iters=30, rho_plus=est[0], rho_minus=est[1])
                rp, rm = est
                est_curve.append(est)
            n1, n0 = answer_counts(ans, v)
            post = posterior_correct_answer(n1, n0, rp, rm)
            r = np.take_along_axis(post, ans, 1)

        adv = r - r.mean(1, keepdims=True)
        # grad of log pi(a) w.r.t. the logits is (e_a - pi); summing adv * (e_a - pi)
        # over the group, the pi term vanishes because the advantages sum to zero.
        grad = np.zeros_like(theta)
        np.add.at(grad, (np.repeat(np.arange(P), G), ans.ravel()), adv.ravel())
        theta += lr * grad / G
    if return_final:
        pi = np.exp(theta - theta.max(1, keepdims=True))
        pi /= pi.sum(1, keepdims=True)
        return np.array(acc_curve), est_curve, pi, correct
    return np.array(acc_curve), est_curve


def steps_to(curve, thr=0.8):
    hit = np.where(curve >= thr)[0]
    return int(hit[0]) if len(hit) else None


def run_p2(seeds=10, steps=400, lrs=(0.5, 1, 2, 4, 8, 16)):
    """Learning-rate sweep. For each step size, how fast does training reach 80%
    true accuracy, and on what share of problems does the policy lock onto a
    wrong answer for good (a wrong answer holds > 95% of the probability at the
    end; once every sample in a group is the same answer, the gradient is zero,
    so this state is permanent)."""
    out = {}
    for (rp, rm) in [(0.20, 0.20), (0.30, 0.10), (0.30, 0.30)]:
        key = f"{rp:.2f}_{rm:.2f}"
        out[key] = {}
        for method in ('clean', 'noisy', 'self'):
            out[key][method] = {}
            for lr in lrs:
                lost, t80, ests = [], [], []
                for s in range(seeds):
                    curve, e, pi_end, correct = train(method, rp, rm, seed=s, lr=lr,
                                                      steps=steps, return_final=True)
                    wrong = pi_end.copy()
                    wrong[np.arange(len(correct)), correct] = 0
                    lost.append(float((wrong.max(1) > 0.95).mean()))
                    t80.append(steps_to(curve))
                    if e:
                        ests.append(e[-1])
                reached = [t for t in t80 if t is not None]
                out[key][method][str(lr)] = dict(
                    lost_pct=round(100 * float(np.mean(lost)), 2),
                    t80_median=(float(np.median(reached)) if len(reached) == seeds else None),
                    t80=t80,
                    est=(np.array(ests).mean(0).round(3).tolist() if ests else None))
                r = out[key][method][str(lr)]
                print(key, method, 'lr', lr, 'lost %', r['lost_pct'],
                      't80 med', r['t80_median'], 'est', r['est'], flush=True)
    return out


# ---------------------------------------------------------------- DAPO filter (P3)
def keep_prob(mu, G):
    """DAPO keeps a group unless all G verdicts agree."""
    return 1 - mu ** G - (1 - mu) ** G


def run_p3():
    """Mix: 40% unsolvable (p=0), 20% always solved (p=1), 40% p~U(0.1,0.9).
    Symmetric noise rho. Share of DAPO-kept groups that are pure noise."""
    ps = np.linspace(0.1, 0.9, 2001)
    res = {}
    for rho in (0.05, 0.10, 0.20):
        J = 1 - 2 * rho
        rows = []
        for G in (2, 4, 8, 16, 32, 64):
            k_int = 0.4 * np.mean(keep_prob(rho + J * ps, G))
            k_0 = 0.4 * keep_prob(rho, G)
            k_1 = 0.2 * keep_prob(1 - rho, G)
            rows.append(dict(G=G,
                             unsolvable_pass=round(float(keep_prob(rho, G)), 3),
                             noise_share=round(float((k_0 + k_1) / (k_0 + k_1 + k_int)), 3)))
        res[f"{rho:.2f}"] = rows
    lone = (1 - 1 / 8) / np.sqrt((1 / 8) * (7 / 8))
    return dict(mix="40% unsolvable, 20% always solved, 40% in between",
                rows=res, lone_tick_advantage_G8=round(float(lone), 3))


if __name__ == "__main__":
    results = dict(P1=run_p1())
    for r in results['P1']:
        print(r)
    results['P3'] = run_p3()
    print(json.dumps(results['P3'], indent=1))
    results['P2'] = run_p2()
    with open(os.path.join(OUT, "pilot_results.json"), "w") as f:
        json.dump(results, f)
    print("saved", os.path.join(OUT, "pilot_results.json"))
