"""
Robustness check, step 1: perturb the transplanted region so that donor pixels are not copied exactly.

The transplanted region (MediaPipe hull on the base, dilated and feathered) of every eye, nose and mouth
image is blurred and its colour changed, with the same distribution for leak, holdout and self images.
Contour images and bases are left unchanged (the contour has no appearance feature).
Levels
  mild   : Gaussian blur sigma 1.5 px (at 512x512), channel gain +-3%, brightness +-4
  strong : Gaussian blur sigma 3 px, channel gain +-6%, brightness +-8, Gaussian noise sigma 4
The random values are seeded by the swap id. The 300 bases are drawn with seed 0 (protocol/perturb_bases.txt).

Example:
  python 57_perturb_parts.py --swap-root <SWAP_ROOT> --out-root <OUT>/partswap_pert --level mild --n-bases 300
Outputs: <out-root>_<level>/images/*.png and <out-root>_<level>/manifest.csv (rows of the selected bases)
Then extract appearance features of the perturbed images with
  python 15_arcface_parts.py partswap --swap-manifest <out-root>_<level>/manifest.csv \
      --swap-root <out-root>_<level> --model-dir <BUFFALO_L> --out-dir features_pert_<level>
  python 15_arcface_parts.py split --out-dir features_pert_<level>
"""
import argparse
import csv
import os
import zlib

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision as mpv

REG = {
    "eyes": [[33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173, 46, 53, 52, 65, 55, 70, 63, 105, 66, 107],
             [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398, 276, 283, 282, 295, 285, 300, 293, 334, 296, 336]],
    "nose": [[168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358, 49, 279, 102, 331]],
    "mouth": [[61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185, 57, 287, 164, 18]],
}
LEVELS = {"mild": dict(sigma=1.5, gain=0.03, bright=4, noise=0),
          "strong": dict(sigma=3.0, gain=0.06, bright=8, noise=4)}


def imread(p):
    return cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)


def imwrite(p, img):
    ok, buf = cv2.imencode(".png", img)
    buf.tofile(p)


def part_mask(P, part, shape, dil=9, feather=7):
    m = np.zeros(shape[:2], np.uint8)
    for g in REG[part]:
        hull = cv2.convexHull(P[g].astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255)
    m = cv2.dilate(m, np.ones((2 * dil + 1, 2 * dil + 1), np.uint8))
    m = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), feather)
    return np.clip(m, 0, 1)[..., None]


def perturb(img, mask, prm, seed):
    rng = np.random.default_rng(seed)
    x = img.astype(np.float32)
    y = cv2.GaussianBlur(x, (0, 0), prm["sigma"])
    y = y * (1 + rng.uniform(-prm["gain"], prm["gain"], 3))[None, None, :] + rng.uniform(-prm["bright"], prm["bright"])
    if prm["noise"]:
        y = y + rng.normal(0, prm["noise"], y.shape)
    out = mask * y + (1 - mask) * x
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--level", choices=list(LEVELS), required=True)
    ap.add_argument("--n-bases", type=int, default=300, help="무작위로 고를 베이스 수 (0 = 전부)")
    ap.add_argument("--task", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task"))
    a = ap.parse_args()
    prm = LEVELS[a.level]
    out = f"{a.out_root}_{a.level}"
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    with open(os.path.join(a.swap_root, "manifest.csv"), newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    bases = sorted({r["base_id"] for r in rows})
    if a.n_bases:
        bases = sorted(np.random.default_rng(0).choice(bases, a.n_bases, replace=False).tolist())
    keep = set(bases)
    rows = [r for r in rows if r["base_id"] in keep]
    with open(os.path.join(out, "manifest.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lmk = mpv.FaceLandmarker.create_from_options(mpv.FaceLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=a.task), num_faces=1))
    done = fail = 0
    by_base = {}
    for r in rows:
        by_base.setdefault(r["base_id"], []).append(r)
    for b, rs in by_base.items():
        base = imread(os.path.join(a.swap_root, "bases", f"{b}.png"))
        res = lmk.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(base[..., ::-1])))
        if not res.face_landmarks:
            fail += 1
            print(f"  [랜드마크 실패] {b}")
            continue
        H, W = base.shape[:2]
        P = np.array([[p.x * W, p.y * H] for p in res.face_landmarks[0]])
        masks = {p: part_mask(P, p, base.shape) for p in REG}
        for r in rs:
            src = os.path.join(a.swap_root, "images", f"{r['swap_id']}.png")
            dst = os.path.join(out, "images", f"{r['swap_id']}.png")
            if r["part"] not in REG:      # 윤곽: 그대로 (외관 특징 안 씀)
                continue
            imwrite(dst, perturb(imread(src), masks[r["part"]], prm, zlib.crc32(r["swap_id"].encode())))
            done += 1
        if done % 300 < len(rs):
            print(f"  {done}장 완료", flush=True)
    print(f"끝: 베이스 {len(by_base)}개, 변형 이미지 {done}장, 랜드마크 실패 베이스 {fail}개 -> {out}")


if __name__ == "__main__":
    main()
