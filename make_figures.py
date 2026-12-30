"""Draw the two manuscript figures from the CSV files written by run_experiments.py.

Usage:  python make_figures.py [RESULTS_DIR] [OUT_DIR]
Defaults: RESULTS_DIR = ./results, OUT_DIR = RESULTS_DIR.
Reads:   strata_rmse.csv, cp_coverage_by_item_alpha0.1.csv, cp_coverage_by_user_alpha0.1.csv
Writes:  fig1_rmse_gain_by_stratum.png, fig2_conformal_coverage_by_stratum.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RES = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else RES
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

ITEM_B = ["<5", "5-19", "20-99", "100+"]
USER_B = ["<30", "30-59", "60-119", "120+"]


def pretty(labels):
    return [l.replace("-", "\u2013").replace("100+", "\u2265100").replace("120+", "\u2265120") for l in labels]


def style_axes(ax, labels, title):
    ax.set_xticks(range(4))
    ax.set_xticklabels(pretty(labels))
    ax.set_xlabel("Bucket")
    ax.set_title(title, loc="left", fontsize=12)
    ax.grid(axis="y", color="#ddd", lw=0.7)
    ax.set_axisbelow(True)


# ---------------- Figure 1: RMSE minus SVD++ RMSE by stratum
strata = pd.read_csv(RES / "strata_rmse.csv")
models = {  # label: (column, colour, marker, linestyle, zorder)
    "Static": ("Static Hybrid", "#6b7280", "o", "--", 1),
    "FWLS": ("FWLS", "#1f77b4", "s", "-.", 3),
    "Gated": ("Gated Hybrid (A)", "#e07b00", "^", ":", 5),
    "Gated + affine": ("Gated + Affine", "#111111", "D", "-", 6),
}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
for ax, dim, labs, ttl in ((axs[0], "item popularity", ITEM_B, "(a) Item training ratings"),
                           (axs[1], "user activity", USER_B, "(b) User training ratings")):
    sub = strata[strata["dim"] == dim].set_index("bucket").loc[labs]
    for name, (col, c, m, ls, z) in models.items():
        ax.plot(range(4), (sub[col] - sub["SVD++"]).values, color=c, marker=m, ls=ls,
                lw=2.2, ms=8, label=name, zorder=z)
    ax.axhline(0, color="#333", lw=1)
    style_axes(ax, labs, ttl)
axs[0].set_ylabel("RMSE minus SVD++ RMSE\n(below 0 = better than SVD++)")
axs[0].legend(loc="lower right", frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig1_rmse_gain_by_stratum.png")
plt.close(fig)

# ---------------- Figure 2: empirical coverage of 90% intervals around the gated blend
cov = {"item": pd.read_csv(RES / "cp_coverage_by_item_alpha0.1.csv").set_index("method"),
       "user": pd.read_csv(RES / "cp_coverage_by_user_alpha0.1.csv").set_index("method")}
methods = {
    "Global CP": ("Global CP / Gated", "#6b7280", "o", "--"),
    "Mondrian (item)": ("Mondrian CP (item) / Gated", "#1f77b4", "s", "-."),
    "Mondrian (user)": ("Mondrian CP (user) / Gated", "#e07b00", "^", ":"),
    "Mondrian (user\u00d7item)": ("Mondrian CP (user x item) / Gated", "#111111", "D", "-"),
}
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150, sharey=True)
for ax, key, labs, ttl in ((axs[0], "item", ITEM_B, "(a) Item training ratings"),
                           (axs[1], "user", USER_B, "(b) User training ratings")):
    for name, (row, c, m, ls) in methods.items():
        ax.plot(range(4), cov[key].loc[row, labs].values.astype(float), color=c, marker=m, ls=ls,
                lw=2.2, ms=8, label=name, zorder=6 if "\u00d7" in name else 3)
    ax.axhline(0.90, color="#333", lw=1)
    style_axes(ax, labs, ttl)
axs[0].set_ylabel("Empirical coverage")
axs[0].text(3.05, 0.8965, "target 0.90", ha="right", va="top", fontsize=9, color="#444")
axs[0].legend(loc="lower right", frameon=False, fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig2_conformal_coverage_by_stratum.png")
plt.close(fig)
print("Wrote figures to", OUT)
