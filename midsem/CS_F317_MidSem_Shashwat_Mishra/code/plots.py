"""Draw the figures from results/results.json."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("results/results.json"))

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {  # colour follows the entity, same in every figure
    "critic": "#2a78d6", "group_loo": "#eb6834", "moving_avg": "#1baf7a",
    "none": "#52514e", "oracle": "#e34948",
}
LABEL = {"critic": "Critic V(s)", "group_loo": "Group mean (leave-one-out)",
         "moving_avg": "Moving average", "none": "No baseline", "oracle": "Optimal b* (oracle)"}
ETA_SHADES = ["#0d3c78", "#2a78d6", "#6fa6e8", "#b3d0f3"]   # one hue, dark -> light

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 13, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 2.2,
})

# ---- Figure 1: R1, noise only rescales time ---------------------------------
E1 = R["E1"]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
steps = np.arange(len(E1["curves"]["0.0"]["mean"])) * E1["log_every"]
for (eta, c), col in zip(E1["curves"].items(), ETA_SHADES):
    m, se = np.array(c["mean"]), np.array(c["se"])
    e = float(eta)
    for ax, x in ((axes[0], steps), (axes[1], steps * (1 - 2 * e))):
        ax.plot(x, m, color=col, label=f"η = {e:.1f}")
        ax.fill_between(x, m - 2 * se, m + 2 * se, color=col, alpha=0.15, lw=0)
axes[0].set_title("Clean accuracy vs updates")
axes[0].set_xlabel("updates")
axes[1].set_title("Same curves, time rescaled by (1 − 2η)")
axes[1].set_xlabel("updates × (1 − 2η)")
for ax in axes:
    ax.set_ylabel("clean accuracy")
    ax.set_xlim(0, 900 if ax is axes[0] else 400)
    ax.set_ylim(0, 1.02)
axes[0].legend(loc="lower right")
fig.tight_layout()
fig.savefig("figures/fig1_r1_rescaling.png", dpi=200)
plt.close(fig)

# ---- Figure 2: which baseline degrades under noise (large steps) -------------
E2 = R["E2"]["results"]
etas = [0.0, 0.1, 0.2, 0.3, 0.4]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
eg = np.linspace(0, 0.4, 100)
for ax, k in zip(axes, ("2", "4")):
    ax.plot(eg, 1 / (1 - 2 * eg), color=INK2, ls=":", lw=1.6, label="R1 prediction 1/(1−2η)")
    for arm in ("none", "moving_avg", "critic", "group_loo"):
        d = E2[k][arm]
        base = d["0.0"]["median"]
        y = [d[str(e)]["median"] / base for e in etas]
        ls = "--" if arm == "none" else "-"
        ax.plot(etas, y, ls=ls, marker="o", ms=6, color=COL[arm], label=LABEL[arm])
        off = {("2", "none"): 4, ("2", "group_loo"): -4, ("2", "critic"): 7, ("2", "moving_avg"): -7,
               ("4", "none"): 0}.get((k, arm))
        if off is not None:
            ax.annotate(f"{y[-1]:.1f}×", (etas[-1], y[-1]), xytext=(7, off), textcoords="offset points",
                        va="center", fontsize=11, color=INK2)
    if k == "4":
        others = [E2[k][a]["0.4"]["median"] / E2[k][a]["0.0"]["median"] for a in ("moving_avg", "critic", "group_loo")]
        ax.annotate(f"others {min(others):.1f}–{max(others):.1f}×", (0.4, np.mean(others)), xytext=(7, -10),
                    textcoords="offset points", va="center", fontsize=11, color=INK2)
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 5, 10, 20, 40])
    ax.set_yticklabels(["1×", "2×", "5×", "10×", "20×", "40×"])
    ax.set_xticks(etas)
    ax.set_xlim(-0.01, 0.49)
    ax.set_xlabel("verifier noise η")
    ax.set_title(f"Group of k = {k} answers per problem")
axes[0].set_ylabel("slow-down vs a clean verifier\n(updates to reach 80% accuracy)")
axes[0].legend(loc="upper left", fontsize=11)
fig.tight_layout()
fig.savefig("figures/fig2_baselines_under_noise.png", dpi=200)
plt.close(fig)

# ---- Figure 3: exact per-sample gradient variance vs eta ---------------------
E4 = R["E4"]
eta4 = np.array(E4["eta"])
crit = np.array(E4["critic"]["trcov"])
fig, ax = plt.subplots(figsize=(7.6, 4.8))
ax.axhline(1, color=COL["critic"], lw=2.2, label="Critic V(s) (= 1)")
ax.plot(eta4, np.array(E4["none"]["trcov"]) / crit, color=COL["none"], ls="--", label="No baseline")
ax.plot(eta4, np.array(E4["oracle"]["trcov"]) / crit, color=COL["oracle"], ls=":", label="Optimal b* (oracle)")
for k, a in (("2", 0.45), ("4", 0.75), ("8", 1.0)):
    ax.plot(eta4, np.array(E4[f"group_loo_k{k}"]["trcov"]) / crit, color=COL["group_loo"], alpha=a,
            label=f"Group mean, k = {k}")
ax.set_xlabel("verifier noise η")
ax.set_ylabel("gradient variance ÷ critic's")
ax.set_title("Exact per-sample gradient variance")
ax.set_xlim(0, 0.45)
ax.legend(loc="upper left", fontsize=10.5, ncol=2)
fig.tight_layout()
fig.savefig("figures/fig3_exact_variance.png", dpi=200)
plt.close(fig)
print("figures written")
