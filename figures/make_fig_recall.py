# Usage: python make_fig_recall.py recall.png  (values from pipeline4/pipeline5 logs)
"""Stage-1 recall per part at ~48 candidates: ArcFace / union / fused (pipeline3_log, pipeline4_log)."""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parts = ["Eyes", "Nose", "Mouth", "Contour", "All"]
D = {  # value, lo, hi  (pipeline4_log: shape only, pipeline5_log: shape + appearance)
    "ArcFace (48)": [(0.148, .124, .174), (0.381, .345, .414), (0.084, .063, .104), (0.038, .024, .054), (0.163, .150, .174)],
    "Fused, part shape only (48)": [(0.337, .302, .372), (0.356, .318, .393), (0.174, .142, .202), (0.086, .064, .107), (0.238, .221, .255)],
    "ArcFace ∪ part, shape + appearance (47.5)": [(0.350, .322, .383), (0.793, .764, .826), (0.434, .393, .470), (0.092, .071, .117), (0.417, .403, .433)],
    "Fused, shape + appearance, ours (48)": [(0.403, .366, .442), (0.826, .798, .855), (0.408, .366, .445), (0.068, .050, .086), (0.426, .409, .443)],
}
COL = ["#8a8f98", "#9cc3f0", "#e08a00", "#1f5fbf"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(6.6, 3.2), dpi=300)
x = np.arange(len(parts)); w = 0.2
for i, (name, v) in enumerate(D.items()):
    v = np.array(v)
    xs = x + (i - 1.5) * w
    ax.bar(xs, v[:, 0], w * 0.92, color=COL[i], label=name, zorder=2)
    ax.errorbar(xs, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none",
                ecolor="#333", elinewidth=0.8, capsize=2, zorder=3)
    for xx, val, hi in zip(xs, v[:, 0], v[:, 2]):
        ax.text(xx, hi + 0.008, f"{val:.2f}", ha="center", va="bottom", fontsize=5.4, color="#333", rotation=90)
ax.axvline(3.5, color="#bbb", lw=0.8, ls=":")
ax.set_xticks(x); ax.set_xticklabels(parts)
ax.set_ylabel("Stage-1 recall"); ax.set_ylim(0, 1.0)
ax.grid(axis="y", color="#e5e5e5", zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, title="Candidates per image", title_fontsize=7.5)
fig.savefig(sys.argv[1], dpi=300, bbox_inches="tight", facecolor="white")
print("saved")
