# Usage: python make_fig_parts.py <synthetic image> face_landmarker.task fig_parts.png
"""Figure: (a) part regions on one generated face, (b) benchmark conditions schematic. No real faces."""
import sys
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch
from scipy.spatial import ConvexHull

IMG, TASK, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
R = {
    "eyes": [[33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173],   # eyes only (no brows), as in the benchmark
             [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]],
    "nose": [[168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358]],
    "mouth": [[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]],
}
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
        377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
COL = {"eyes": "#2a6fdb", "nose": "#e08a00", "mouth": "#d6336c", "contour": "#12a37a"}

rgb = np.ascontiguousarray(np.array(Image.open(IMG).convert("RGB")))
lmk = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=TASK), num_faces=1))
res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
H, W = rgb.shape[:2]
P = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0]])

# crop around the face
ov = P[OVAL]
cx, cy = ov.mean(0)
half = 0.62 * max(np.ptp(ov[:, 0]), np.ptp(ov[:, 1]))
x0, y0 = int(max(cx - half, 0)), int(max(cy - half * 0.95, 0))
x1, y1 = int(min(cx + half, W)), int(min(cy + half * 1.05, H))

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig = plt.figure(figsize=(7.2, 3.0), dpi=300)
ax = fig.add_axes([0.0, 0.02, 0.34, 0.9])
ax.imshow(rgb[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
ax.plot(*np.vstack([ov, ov[:1]]).T, color=COL["contour"], lw=2.0)
for k, groups in R.items():
    for g in groups:
        pts = P[g]
        h = pts[ConvexHull(pts).vertices]
        ax.add_patch(Polygon(h, closed=True, fc=COL[k], ec=COL[k], alpha=0.35, lw=1.2))
ax.set_xlim(x0, x1); ax.set_ylim(y1, y0); ax.axis("off")
ax.set_title("a  Part regions (generated face)", loc="left", fontsize=9.5, fontweight="bold")
for i, (k, c) in enumerate(COL.items()):
    ax.text(0.02 + i * 0.245, -0.04, k.capitalize(), color=c, fontsize=8.5, fontweight="bold",
            transform=ax.transAxes, va="top")

# (b) schematic
bx = fig.add_axes([0.37, 0.0, 0.63, 0.92]); bx.set_xlim(0, 10); bx.set_ylim(0, 6); bx.axis("off")
bx.set_title("b  Benchmark conditions (one base, one part)", loc="left", fontsize=9.5, fontweight="bold")


def box(x, y, w, h, txt, fc, ec, fs=8, bold=False, ls="-"):
    bx.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.2, ls=ls))
    bx.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(a, b, c="#444"):
    bx.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.1))


box(0.1, 2.4, 1.9, 1.2, "Synthetic\nbase image", "#f3f0ff", "#7c5cd6", bold=True)
rows = [(4.6, "Leak", "Gallery donor\n(training subject)", "#fde2e4", "#d6336c", "transplant\npart"),
        (2.4, "Holdout", "Held-out donor\n(not in gallery)", "#e7f1ff", "#2a6fdb", "transplant\npart"),
        (0.2, "Self", "Base itself", "#eef7ee", "#12a37a", "re-synthesise\nin place")]
for y, name, donor, fc, ec, how in rows:
    box(2.5, y, 2.0, 1.2, donor, "#f4f4f4", "#888", fs=7.2, ls="--")
    arrow((2.0, 3.0), (2.5, y + 0.6))
    arrow((4.5, y + 0.6), (6.2, y + 0.6), ec)
    bx.text(5.35, y + 0.68, how, ha="center", va="bottom", fontsize=6.5, linespacing=1.0, color="#555")
    box(6.2, y, 1.6, 1.2, name + "\nimage", fc, ec, bold=True)
box(8.1, 2.4, 1.85, 1.2, "Evaluate\nleak vs holdout\n(pair level)", "#fff8e6", "#e08a00", fs=7.5)
arrow((7.7, 5.2), (8.1, 3.3)); arrow((7.7, 3.0), (8.1, 3.0))
bx.text(5.0, -0.15, "Self: calibration null (traces only).  Real donors are not shown.", ha="center", va="top", fontsize=6.5, color="#555", style="italic")
fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
print("saved", OUT)
