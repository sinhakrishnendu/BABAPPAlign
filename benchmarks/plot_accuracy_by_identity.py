"""Draw docs/accuracy_by_identity.png from sabre_scores.csv. Needs pandas and matplotlib."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
scores = pd.read_csv(here / "sabre_scores.csv").dropna(subset=["identity"])
labels = ["under 15", "15–20", "20–25", "25–30", "over 30"]
scores["bin"] = pd.cut(scores.identity * 100, [0, 15, 20, 25, 30, 100], labels=labels, right=False)
styles = {
    "babappalign": ("BABAPPAlign", "#0B5C8A", "o", "-", 2.4, 0.0),
    "muscle5": ("MUSCLE 5", "#8A6A2F", "s", "--", 1.4, 0.09),
    "mafft_auto": ("MAFFT (--auto)", "#6B6B6B", "^", ":", 1.4, -0.09),
}
rng = np.random.default_rng(0)
plt.rcParams.update({"font.size": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 10,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6, 4))
for method, (label, colour, marker, line, width, shift) in styles.items():
    groups = [scores[(scores.method == method) & (scores.bin == b)].core_sp.to_numpy() for b in labels]
    means = np.array([g.mean() for g in groups])
    limits = np.array([np.percentile(rng.choice(g, (10000, len(g))).mean(axis=1), [2.5, 97.5]) for g in groups])
    ax.errorbar(np.arange(5) + shift, means, yerr=[means - limits[:, 0], limits[:, 1] - means], color=colour,
                marker=marker, ls=line, lw=width, elinewidth=1, capsize=2.5, label=label)
counts = scores[scores.method == "babappalign"].bin.value_counts()
ax.set_xticks(range(5), [f"{b}\n(n = {counts[b]})" for b in labels])
ax.set_ylim(0, 1.04)
ax.yaxis.grid(True, color="#E6E6E6", lw=0.7)
ax.set_axisbelow(True)
ax.set_xlabel("Sequence identity of the family (%)")
ax.set_ylabel("Correctly aligned residue pairs\n(sum-of-pairs score)")
ax.set_title("BABAPPAlign leads most where sequences are least alike", loc="left", fontsize=11)
ax.legend(loc="lower right", frameon=False)
fig.savefig(here.parent / "docs" / "accuracy_by_identity.png", dpi=400, bbox_inches="tight")
