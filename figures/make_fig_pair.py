# Usage: python make_fig_pair.py diag_v3_pairs.csv pair_auc.png confusion.png
"""Fig: pair AUC per part (pre-swap / ArcFace / shape only / shape+appearance) and confusion matrix from diag_v3_pairs.csv."""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS, OUT_AUC, OUT_CM = sys.argv[1], sys.argv[2], sys.argv[3]
parts = ["Eyes", "Nose", "Mouth", "Contour"]
S = {  # from diag_v3_log (snorm diagonal), diag_v2_log, pipeline [0]
    "Pre-transplant baseline": [0.541, 0.534, 0.554, 0.541],
    "ArcFace (whole face)": [0.750, 0.888, 0.676, 0.560],
    "Part shape only": [0.864, 0.741, 0.827, 0.759],
    "Part shape + appearance (ours)": [0.921, 0.987, 0.934, 0.758],
}
COL = ["#9aa0a6", "#a0522d", "#8fb8e8", "#1f5fbf"]
MK = ["o", "s", "D", "D"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
x = np.arange(4); off = np.linspace(-0.27, 0.27, 4)
for i, (k, v) in enumerate(S.items()):
    xs = x + off[i]
    ax.vlines(xs, 0.5, v, color=COL[i], lw=1.3)
    ax.scatter(xs, v, color=COL[i], marker=MK[i], s=34, zorder=3, label=k)
    if i >= 1:
        for xx, vv in zip(xs, v):
            ax.text(xx, vv + 0.012, f"{vv:.2f}", ha="center", va="bottom", fontsize=6.2, color="#333")
ax.axhline(0.5, color="#888", ls="--", lw=0.8)
ax.set_xticks(x); ax.set_xticklabels(parts); ax.set_ylim(0.5, 1.04); ax.set_ylabel("Pair AUC")
ax.grid(axis="y", color="#e5e5e5", zorder=0)
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
fig.savefig(OUT_AUC, dpi=300, bbox_inches="tight", facecolor="white")

# confusion
P = ["eyes", "nose", "mouth", "contour"]
rows = list(csv.DictReader(open(PAIRS, encoding="utf-8-sig")))
M = np.zeros((4, 4))
for r in rows:
    M[P.index(r["part"]), P.index(r["best"])] += 1
M /= M.sum(1, keepdims=True)
print("diag", np.round(np.diag(M), 3), "overall", sum(r["part"] == r["best"] for r in rows) / len(rows), len(rows))
fig, ax = plt.subplots(figsize=(4.0, 3.3), dpi=300)
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                color="white" if M[i, j] > 0.5 else "black", fontweight="bold" if i == j else "normal")
ax.set_xticks(range(4)); ax.set_xticklabels(parts); ax.set_yticks(range(4)); ax.set_yticklabels(parts)
ax.set_xlabel("Predicted part"); ax.set_ylabel("True transplanted part")
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.set_label("Proportion")
fig.savefig(OUT_CM, dpi=300, bbox_inches="tight", facecolor="white")
print("saved")
