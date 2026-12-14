"""Draws Figure 2 and Figure 3 of the progress report.

Figure 2: daily TVL of the six largest blockchains (from the input dataset).
Figure 3: actual TVL vs. 7-day forecasts for Ethereum and Robinhood Chain
          (from outputs/test_predictions.csv, which main.py saves).

Run main.py first, then:  python analysis_figures.py
"""
import os
import sys

import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
from data import load_wide  # noqa: E402  (same cleaning as the main program)

plt.rcParams.update({"font.family": "serif", "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False})


def figure2():
    wide = load_wide(os.path.join(HERE, "data", "chain_tvl_history.csv"))
    largest = wide.ffill().iloc[-1].sort_values(ascending=False).index[:6]
    styles = ["-", "--", "-.", ":", "-", (0, (6, 1.5, 1, 1.5, 1, 1.5))]
    colors = ["#000000", "#444444", "#777777", "#000000", "#aaaaaa", "#666666"]

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, chain in enumerate(largest):
        s = wide[chain].dropna()
        s = s[s >= 10e6]                      # values below $10 million are not shown
        ax.plot(s.index, s / 1e9, linestyle=styles[i], color=colors[i], lw=1.2, label=chain)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 200)
    ax.set_xlabel("Date")
    ax.set_ylabel("TVL (billion USD, log scale)")
    ax.axvline(pd.Timestamp("2025-01-01"), color="black", lw=0.8, ls=(0, (2, 2)))
    ax.text(pd.Timestamp("2025-01-20"), 0.012, "Test period", fontsize=8)
    ax.legend(ncol=6, fontsize=8, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), handlelength=2.6, columnspacing=1)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "outputs", "figure2.png"), dpi=200)
    plt.close(fig)


def figure3():
    path = os.path.join(HERE, "outputs", "test_predictions.csv")
    if not os.path.exists(path):
        sys.exit("outputs/test_predictions.csv not found - run 'python main.py' first.")
    tp = pd.read_csv(path, parse_dates=["date"])

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.9))
    for ax, chain in zip(axes, ["Ethereum", "Robinhood Chain"]):
        g = tp[tp.chain == chain].sort_values("date")
        day = g.date + pd.Timedelta(days=7)    # the day each forecast is for
        if chain == "Ethereum":                # show Ethereum from May 2026 for readability
            keep = day >= pd.Timestamp("2026-05-01")
            g, day = g[keep], day[keep]
        ax.plot(day, g.tvl_future / 1e9, "-", color="black", lw=1.3, label="Actual")
        ax.plot(day, g["Naive (no change)"] / 1e9, ":", color="#666666", lw=1.2, label="Naive")
        ax.plot(day, g["Linear regression"] / 1e9, "--", color="#999999", lw=1.2, label="Linear regression")
        ax.set_title(chain, fontsize=9)
        ax.set_ylabel("TVL (billion USD)", fontsize=8)
        ax.tick_params(labelsize=7)
        for label in ax.get_xticklabels():
            label.set_rotation(30)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "outputs", "figure3.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "outputs"), exist_ok=True)
    figure2()
    print("Saved outputs/figure2.png")
    figure3()
    print("Saved outputs/figure3.png")