"""Figures for the pilot experiments (reads results/pilot_results.json)."""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "results", "pilot_results.json")))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
BLUE, ORANGE, GRAY = "#2a78d6", "#eb6834", "#8a8986"
RAMP = ["#86b6ef", "#2a78d6", "#104281"]          # ordinal blue: low -> high noise

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "figure.facecolor": SURF, "axes.facecolor": SURF,
})


def fig_lockin():
    """Share of problems locked onto a wrong answer vs learning rate."""
    titles = {"0.20_0.20": r"$\rho^+=0.2,\ \rho^-=0.2$",
              "0.30_0.10": r"$\rho^+=0.3,\ \rho^-=0.1$",
              "0.30_0.30": r"$\rho^+=0.3,\ \rho^-=0.3$"}
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.3), sharey=True)
    for ax, (key, title) in zip(axes, titles.items()):
        P2 = R["P2"][key]
        lrs = [float(x) for x in P2["noisy"].keys()]
        for meth, col, ls, lab in (("noisy", ORANGE, "-", "noisy GRPO"),
                                   ("self", BLUE, "-", "self-calibrated")):
            y = [P2[meth][str(lr) if str(lr) in P2[meth] else str(int(lr))]["lost_pct"]
                 for lr in lrs]
            ax.plot(lrs, y, ls, color=col, lw=2, marker="o", ms=4,
                    markeredgecolor=SURF, markeredgewidth=1, label=lab, zorder=3)
        ax.set_xscale("log", base=2)
        ax.set_xticks(lrs)
        ax.set_xticklabels([("%g" % lr) for lr in lrs])
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("learning rate")
    axes[0].set_ylabel("problems lost (%)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    out = os.path.join(FIG, "fig4_lockin.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


def fig_dapo():
    """Share of groups kept by DAPO's filter that are pure noise, vs group size."""
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for (rho, rows), col in zip(R["P3"]["rows"].items(), RAMP):
        G = [r["G"] for r in rows]
        y = [100 * r["noise_share"] for r in rows]
        ax.plot(G, y, "-", color=col, lw=2, marker="o", ms=4,
                markeredgecolor=SURF, markeredgewidth=1, zorder=3)
        ax.annotate(r"$\rho=%s$" % rho.rstrip("0"), (G[0], y[0]),
                    xytext=(-6, 0), textcoords="offset points", va="center",
                    ha="right", fontsize=8, color=INK2)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32, 64])
    ax.set_xticklabels(["2", "4", "8", "16", "32", "64"])
    ax.set_xlim(0.5, 80)
    ax.set_ylim(0, 70)
    ax.set_xlabel("group size $k$")
    ax.set_ylabel("pure noise among kept (%)")
    fig.tight_layout()
    out = os.path.join(FIG, "fig5_dapo_filter.png")
    fig.savefig(out, dpi=300)
    print("saved", out)


if __name__ == "__main__":
    fig_lockin()
    fig_dapo()
