# -*- coding: utf-8 -*-
"""
part_swap.py - build the part-transplant benchmark (synthetic faces with known leaked subject and part).

One part (eyes / nose / mouth / contour) of a synthetic base face is replaced by that of a real subject
(the donor), and what was taken from whom is recorded in manifest.csv as ground truth.

kind
  leak    : donor from the gallery -> answer = (donor_id, part)
  holdout : donor from the held-out subjects -> same transplant traces, no gallery identity (negative)
  self    : the base re-synthesised from itself -> traces only (calibration)

Method
  eyes/nose/mouth : similarity alignment donor->base on landmarks outside the part (the part keeps the
                    donor's shape, size and relative position), mask = base hull U donor hull,
                    blending: LAB colour matching + feathered alpha (default) or Poisson (--blend poisson)
  contour         : donor aligned on inner landmarks; thin-plate-spline warp moves the base jaw line to
                    the donor's (eyes, nose, mouth and forehead outline fixed)
  Donors are chosen to match the base in yaw/pitch and part-wise expression (blendshapes).
  v3 (paper): bases are first cropped and aligned to 512x512 (--crop-size 512), so all conditions share
  the same resolution.
QC: landmarks are re-detected on the result; for every part the RMSE to donor and base (after alignment on
  landmarks outside the part, divided by the inter-ocular distance) is recorded.

Usage
  # 1) donor index (subject ID = parent folder name, or --id-regex on the file name)
  python part_swap.py index --root <CELEBK_ROOT> --id-regex "_(ID\d+)_" --out donors.csv
  # 2) generation (the exact benchmark of the paper is listed in protocol/partswap_manifest.csv)
  python part_swap.py run --bases <SYNTH_ROOT> --donors donors.csv --exclude protocol/gallery_used.txt \
      --holdout-ids protocol/holdout_ids.txt --exclude-donor-ids protocol/no_donor_ids.txt \
      --landmarker face_landmarker.task --n-bases 1000 --crop-size 512 --out <SWAP_ROOT>
  # summary of a manifest
  python part_swap.py summary <SWAP_ROOT>/manifest.csv
"""
import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------- landmark index sets (FaceMesh 468)
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
L_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
R_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        415, 310, 311, 312, 13, 82, 81, 42, 183, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358, 49, 279,
        219, 439, 115, 344, 220, 440, 45, 275, 240, 460, 75, 305, 97, 326, 99, 328]

PARTS = ["eyes", "nose", "mouth", "contour"]
KINDS = ["leak", "holdout", "self"]


def jaw_indices(lm):
    """턱선 = 얼굴 윤곽 중 눈 높이보다 아래에 있는 점 (이마·헤어라인은 건드리지 않음)."""
    eye_y = lm[L_EYE + R_EYE, 1].mean()
    return [i for i in FACE_OVAL if lm[i, 1] > eye_y]


EYES_WITH_BROWS = False  # --eyes-with-brows 로 변경


def part_regions(part, lm):
    """부위 -> 마스크를 만들 랜드마크 그룹 목록 (그룹별 convex hull)."""
    if part == "eyes":
        if EYES_WITH_BROWS:
            return [L_EYE + L_BROW, R_EYE + R_BROW]
        return [L_EYE, R_EYE]
    if part == "nose":
        return [NOSE]
    if part == "mouth":
        return [LIPS]
    if part == "contour":
        return [jaw_indices(lm)]
    raise ValueError(part)


def part_points(part, lm):
    return sorted(set(sum(part_regions(part, lm), [])))


INTERIOR = sorted(set(L_EYE + L_BROW + R_EYE + R_BROW + LIPS + NOSE))
N_LM = 468


def ref_points(part, lm):
    """정렬 기준점: 부위 밖의 랜드마크. contour 는 내부 특징(눈·코·입)으로 정렬."""
    if part == "contour":
        return INTERIOR
    excl = set(part_points(part, lm))
    return [i for i in range(N_LM) if i not in excl]


# ---------------------------------------------------------------- I/O (Windows 한글 경로 대응)
def imread(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    return img


def imwrite(path, img):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", img)
    if not ok:
        raise IOError(f"cannot encode {path}")
    buf.tofile(str(path))


def list_images(root):
    return sorted(p for p in Path(root).rglob("*") if p.suffix.lower() in IMG_EXT)


# ---------------------------------------------------------------- landmarks
class Landmarker:
    def __init__(self, task_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opt = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(task_path)), num_faces=1,
            output_face_blendshapes=True, output_facial_transformation_matrixes=True)
        self.det = vision.FaceLandmarker.create_from_options(opt)

    def __call__(self, bgr):
        """-> {"lm": (468,2) 픽셀좌표, "bs": {블렌드셰이프: 점수}, "yaw"/"pitch"/"roll": 도} 또는 None"""
        h, w = bgr.shape[:2]
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        r = self.det.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        if not r.face_landmarks:
            return None
        pts = r.face_landmarks[0][:N_LM]
        rec = {"lm": np.array([[p.x * w, p.y * h] for p in pts], dtype=np.float64), "bs": {},
               "yaw": 0.0, "pitch": 0.0, "roll": 0.0}
        if r.face_blendshapes:
            rec["bs"] = {c.category_name: float(c.score) for c in r.face_blendshapes[0]}
        if r.facial_transformation_matrixes:
            R = np.array(r.facial_transformation_matrixes[0])[:3, :3]
            rec["pitch"] = float(np.degrees(np.arctan2(R[2, 1], R[2, 2])))
            rec["yaw"] = float(np.degrees(np.arcsin(np.clip(-R[2, 0], -1, 1))))
            rec["roll"] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
        return rec


class LandmarkCache:
    """원본 이미지 랜드마크를 JSON 으로 캐시 (도너 후보를 여러 번 재검출하지 않도록)."""

    def __init__(self, lmk, path):
        self.lmk, self.path = lmk, Path(path)
        self.d = {}
        if self.path.exists():
            self.d = json.loads(self.path.read_text(encoding="utf-8"))
        self.dirty = 0

    def get(self, img_path, img=None):
        k = str(img_path)
        if k not in self.d or isinstance(self.d[k], list):  # list = 구버전 캐시(랜드마크만) -> 재검출
            if img is None:
                img = imread(img_path)
            rec = self.lmk(img)
            if rec is not None:
                rec = dict(rec, lm=np.round(rec["lm"], 2).tolist())
            self.d[k] = rec
            self.dirty += 1
            if self.dirty >= 200:
                self.save()
        v = self.d[k]
        if v is None:
            return None
        return dict(v, lm=np.array(v["lm"], dtype=np.float64))

    def save(self):
        if self.dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.d), encoding="utf-8")
            self.dirty = 0


def iod(lm):
    return float(np.linalg.norm(lm[L_EYE].mean(0) - lm[R_EYE].mean(0)))


# 부위별로 맞출 표정(블렌드셰이프). 도너 표정이 베이스와 다르면 눈 감김·치아 노출 같은 부자연스러운 조각이 생김
EXPR_KEYS = {
    "eyes": ["eyeBlinkLeft", "eyeBlinkRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft",
             "eyeWideRight", "cheekSquintLeft", "cheekSquintRight", "browDownLeft", "browDownRight",
             "browInnerUp"],
    "nose": ["noseSneerLeft", "noseSneerRight", "mouthSmileLeft", "mouthSmileRight", "cheekSquintLeft",
             "cheekSquintRight"],
    "mouth": ["jawOpen", "mouthClose", "mouthSmileLeft", "mouthSmileRight", "mouthFunnel", "mouthPucker",
              "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft", "mouthUpperUpRight",
              "mouthLowerDownLeft", "mouthLowerDownRight", "mouthFrownLeft", "mouthFrownRight"],
    "contour": ["jawOpen", "mouthSmileLeft", "mouthSmileRight"],
}


def expr_gap(rec_a, rec_b, part):
    """부위 관련 블렌드셰이프의 평균 절대 차이 (0 = 같은 표정)."""
    ks = EXPR_KEYS[part]
    a, b = rec_a.get("bs") or {}, rec_b.get("bs") or {}
    if not a or not b:
        return 0.0
    return float(np.mean([abs(a.get(k, 0) - b.get(k, 0)) for k in ks]))


def similarity(src, dst):
    M, _ = cv2.estimateAffinePartial2D(src.astype(np.float32), dst.astype(np.float32),
                                       method=cv2.LMEDS)
    return M


def apply_M(M, pts):
    return pts @ M[:, :2].T + M[:, 2]


# ---------------------------------------------------------------- swap operations
def hull_mask(shape, pts_groups, dilate_px):
    m = np.zeros(shape[:2], np.uint8)
    for pts in pts_groups:
        cv2.fillConvexPoly(m, cv2.convexHull(pts.astype(np.int32)), 255)
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        m = cv2.dilate(m, k)
    return m


def color_transfer(src, dst, mask):
    """LAB 평균/표준편차 맞춤 (alpha 블렌딩용). mask = 통계를 잴 영역 (부위 바깥 피부 띠)."""
    s = cv2.cvtColor(src, cv2.COLOR_BGR2LAB).astype(np.float32)
    d = cv2.cvtColor(dst, cv2.COLOR_BGR2LAB).astype(np.float32)
    sel = mask > 0
    if sel.sum() < 50:
        return src
    for c in range(3):
        ms, ss = s[..., c][sel].mean(), s[..., c][sel].std() + 1e-6
        md, sd = d[..., c][sel].mean(), d[..., c][sel].std() + 1e-6
        s[..., c] = (s[..., c] - ms) * (sd / ss) + md
    return cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


def swap_region(base, lm_b, donor, lm_d, part, blend, dilate_ratio):
    h, w = base.shape[:2]
    ref = ref_points(part, lm_b)
    M = similarity(lm_d[ref], lm_b[ref])
    warped = cv2.warpAffine(donor, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    lm_dw = apply_M(M, lm_d)
    groups_b = [lm_b[g] for g in part_regions(part, lm_b)]
    groups_d = [lm_dw[g] for g in part_regions(part, lm_b)]
    dil = max(2, int(round(dilate_ratio * iod(lm_b))))
    mask = cv2.bitwise_or(hull_mask(base.shape, groups_b, dil), hull_mask(base.shape, groups_d, dil))
    mask[:3, :] = mask[-3:, :] = 0
    mask[:, :3] = mask[:, -3:] = 0
    if blend == "poisson":
        x, y, bw, bh = cv2.boundingRect(mask)
        center = (x + bw // 2, y + bh // 2)
        out = cv2.seamlessClone(warped, base, mask, center, cv2.NORMAL_CLONE)
    else:  # alpha
        # 색 통계는 부위 안쪽(눈동자·입술 등)이 아니라 마스크 바로 바깥의 피부 띠에서 잰다
        k2 = 2 * dil + 1
        ring = cv2.subtract(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))), mask)
        warped = color_transfer(warped, base, ring)
        k = max(3, (dil // 2) * 2 + 1)
        a = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (k, k), 0)[..., None]
        out = (a * warped + (1 - a) * base).astype(np.uint8)
    return out, mask, M


def tps_warp(img, src_pts, dst_pts, step=4, smoothing=1.0):
    """src_pts 위치의 화소가 dst_pts 로 가도록 thin-plate spline 역사상 워핑 (접힘 없이 매끈하게)."""
    from scipy.interpolate import RBFInterpolator
    h, w = img.shape[:2]
    rbf = RBFInterpolator(dst_pts, src_pts - dst_pts, kernel="thin_plate_spline", smoothing=smoothing)
    gy, gx = np.mgrid[0:h:step, 0:w:step]
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float64)
    disp = rbf(grid).reshape(gy.shape + (2,)).astype(np.float32)
    disp = cv2.resize(disp, (w, h), interpolation=cv2.INTER_LINEAR)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, xx + disp[..., 0], yy + disp[..., 1], cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REFLECT)


def swap_contour(base, lm_b, donor, lm_d):
    """베이스의 턱선을 도너 턱선 모양으로 옮긴다. 눈·코·입·이마 윤곽은 고정점."""
    h, w = base.shape[:2]
    jaw = jaw_indices(lm_b)
    M = similarity(lm_d[INTERIOR], lm_b[INTERIOR])
    lm_dw = apply_M(M, lm_d)
    target_jaw = lm_dw[jaw]
    fixed_idx = sorted(set(INTERIOR) | (set(FACE_OVAL) - set(jaw)))
    # 얼굴 바깥 링(윤곽 1.8배) + 이미지 테두리도 고정 -> 변형이 얼굴 주변에만 머물도록
    c = lm_b[FACE_OVAL].mean(0)
    ring = np.clip(c + 1.8 * (lm_b[FACE_OVAL] - c), 0, [w - 1, h - 1])
    border = np.array([[0, 0], [w / 2, 0], [w - 1, 0], [w - 1, h / 2], [w - 1, h - 1],
                       [w / 2, h - 1], [0, h - 1], [0, h / 2]], dtype=np.float64)
    fixed = np.vstack([lm_b[fixed_idx], ring, border])
    src = np.vstack([lm_b[jaw], fixed])
    dst = np.vstack([target_jaw, fixed])
    _, keep = np.unique(np.round(dst, 1), axis=0, return_index=True)
    keep = np.sort(keep)
    out = tps_warp(base, src[keep], dst[keep])
    mask = hull_mask(base.shape, [np.vstack([lm_b[jaw], target_jaw])], 0)
    return out, mask, M


def jaw_shift(lm_b, lm_d):
    """도너 턱선을 베이스에 맞췄을 때의 평균 이동량 / IOD (클수록 워핑이 과격)."""
    jaw = jaw_indices(lm_b)
    M = similarity(lm_d[INTERIOR], lm_b[INTERIOR])
    return float(np.linalg.norm(apply_M(M, lm_d[jaw]) - lm_b[jaw], axis=1).mean() / iod(lm_b))


# ---------------------------------------------------------------- QC
def part_distance(lm_x, lm_y, part, lm_ref_for_jaw, swapped=None):
    """부위 밖 기준점으로 x->y 정렬 후, 부위 랜드마크 RMSE / IOD(y).
    swapped(교체한 부위)의 점은 정렬 기준에서 빼서, 바뀐 부위가 다른 부위 측정을 끌고 가지 않게 한다."""
    idx = part_points(part, lm_ref_for_jaw)
    ref = ref_points(part, lm_ref_for_jaw)
    if swapped and swapped != part:
        bad = set(part_points(swapped, lm_ref_for_jaw))
        ref = [i for i in ref if i not in bad]
    M = similarity(lm_x[ref], lm_y[ref])
    xa = apply_M(M, lm_x[idx])
    return float(np.sqrt(((xa - lm_y[idx]) ** 2).sum(1).mean()) / iod(lm_y))


# ---------------------------------------------------------------- donor selection
def load_donors(csv_path, exclude_path):
    excl_full, excl_base = set(), set()
    if exclude_path:
        for line in Path(exclude_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                excl_full.add(os.path.normcase(os.path.normpath(line)))
                excl_base.add(os.path.basename(line))
    by_pid, n_ex = {}, 0
    with open(csv_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            p = r["path"]
            if os.path.normcase(os.path.normpath(p)) in excl_full or os.path.basename(p) in excl_base:
                n_ex += 1
                continue
            by_pid.setdefault(r["person_id"], []).append(p)
    return by_pid, n_ex


def pick_donor(rng, pool_ids, by_pid, cache, rec_b, part, a):
    """자세(yaw/pitch, 도)와 부위 표정이 베이스와 가장 가까운 도너 이미지를 고른다.
    yaw/pitch 차이가 허용치를 넘거나, contour 에서 턱선 이동이 과격한 후보는 버린다."""
    best = None
    for pid in rng.sample(pool_ids, min(a.max_people, len(pool_ids))):
        imgs = by_pid[pid][:]
        rng.shuffle(imgs)
        for p in imgs[:a.max_imgs]:
            try:
                rec = cache.get(p)
            except IOError:
                continue
            if rec is None:
                continue
            dy, dp = abs(rec["yaw"] - rec_b["yaw"]), abs(rec["pitch"] - rec_b["pitch"])
            if dy > a.yaw_tol or dp > a.pitch_tol:
                continue
            if part == "contour" and jaw_shift(rec_b["lm"], rec["lm"]) > a.max_jaw_shift:
                continue
            # 도너 부위를 베이스 크기로 얼마나 늘려야 하는지. 많이 늘리면 흐려져서 '붙인 흔적'이 됨
            scale = iod(rec_b["lm"]) / max(iod(rec["lm"]), 1e-6)
            if part != "contour" and scale > a.max_donor_scale:
                continue
            eg = expr_gap(rec_b, rec, part)
            cost = (dy + dp) / 10.0 + a.expr_weight * eg
            if part != "contour":
                cost += a.scale_weight * max(0.0, scale - 1.0)
            if best is None or cost < best[0]:
                best = (cost, pid, p, rec)
        if best is not None and expr_gap(rec_b, best[3], part) <= a.expr_tol:
            break
    return (best[1], best[2], best[3]) if best else (None, None, None)


# ---------------------------------------------------------------- contact sheet
def thumb(img, size, label=None):
    h, w = img.shape[:2]
    s = size / max(h, w)
    t = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y0, x0 = (size - t.shape[0]) // 2, (size - t.shape[1]) // 2
    canvas[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    if label:
        cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def face_crop(img, lm, pad=0.45):
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    s = max(x1 - x0, y1 - y0) * (1 + pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    h, w = img.shape[:2]
    a, b = int(max(cx - s / 2, 0)), int(max(cy - s / 2, 0))
    c, d = int(min(cx + s / 2, w)), int(min(cy + s / 2, h))
    return img[b:d, a:c]


def sharpness(img, mask):
    """mask 영역의 Laplacian 분산 (선명도)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(g, cv2.CV_64F)
    sel = mask > 0
    return float(lap[sel].var()) if sel.sum() > 20 else float("nan")


def crop_box(lm, shape, pad):
    """베이스 랜드마크 기준 정사각 얼굴 박스 (같은 베이스의 모든 조건이 같은 박스를 씀)."""
    x0, y0 = lm.min(0)
    x1, y1 = lm.max(0)
    s = max(x1 - x0, y1 - y0) * (1 + pad)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return cx - s / 2, cy - s / 2, s


def apply_crop(img, box, size):
    x, y, s = box
    k = size / s
    A = np.array([[k, 0, -x * k], [0, k, -y * k]], dtype=np.float64)
    interp = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC
    return cv2.warpAffine(img, A, (size, size), flags=interp, borderMode=cv2.BORDER_REPLICATE)


# ---------------------------------------------------------------- commands
def cmd_index(a):
    rows = []
    rx = re.compile(a.id_regex) if a.id_regex else None
    for p in list_images(a.root):
        if rx:
            m = rx.search(p.name)
            if not m:
                continue
            pid = m.group(1)
        else:
            pid = p.parent.name
        rows.append((pid, str(p)))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["person_id", "path"])
        wr.writerows(rows)
    n_p = len({r[0] for r in rows})
    print(f"[index] {len(rows)} images / {n_p} persons -> {a.out}")
    if n_p < 10:
        print("  ! 인물 수가 너무 적음: 폴더 구조가 다르면 --id-regex 로 파일명에서 ID를 뽑으세요")


def cmd_run(a):
    rng = random.Random(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    parts = a.parts.split(",")
    kinds = a.kinds.split(",")
    lmk = Landmarker(a.landmarker)
    cache = LandmarkCache(lmk, a.lm_cache or (out / "landmark_cache.json"))

    # 베이스
    bases = list_images(a.bases)
    if a.base_list:
        keep = {l.strip() for l in Path(a.base_list).read_text(encoding="utf-8").splitlines() if l.strip()}
        bases = [b for b in bases if b.stem in keep or b.name in keep]
    rng.shuffle(bases)
    if a.pitch_center is None:  # 정면 기준 pitch = 베이스(최대 200장) pitch 중앙값
        ps_ = []
        for bp in bases[:200]:
            r = cache.get(bp)
            if r is not None and abs(r["yaw"]) <= a.max_base_yaw:
                ps_.append(r["pitch"])
        a.pitch_center = float(np.median(ps_)) if ps_ else 0.0
        cache.save()
    print(f"[pose] pitch_center={a.pitch_center:+.1f}°  base gate |yaw|<={a.max_base_yaw}°, "
          f"|pitch-center|<={a.max_base_pitch}°")

    # 도너 풀 / 홀드아웃
    by_pid, n_ex = load_donors(a.donors, a.exclude)
    if a.exclude_donor_ids:  # 안경 등으로 쓰지 않을 인물
        bad = {l.strip() for l in Path(a.exclude_donor_ids).read_text(encoding="utf-8").splitlines() if l.strip()}
        by_pid = {k: v for k, v in by_pid.items() if k not in bad}
        print(f"[donors] excluded person ids: {len(bad)}")
    pids = sorted(by_pid)
    if a.holdout_ids:
        hold = [l.strip() for l in Path(a.holdout_ids).read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        hold = sorted(rng.sample(pids, min(a.n_holdout, max(1, len(pids) // 5))))
    hold_set = set(hold)
    gallery_ids = [p for p in pids if p not in hold_set]
    hold_ids = [p for p in pids if p in hold_set]
    (out / "holdout_ids.txt").write_text("\n".join(hold) + "\n", encoding="utf-8")
    print(f"[donors] persons={len(pids)} (gallery {len(gallery_ids)} / holdout {len(hold_ids)}), "
          f"excluded images={n_ex}")

    fields = ["swap_id", "kind", "part", "base_id", "base_path", "donor_id", "donor_path", "blend",
              "yaw_base", "yaw_donor", "pitch_base", "pitch_donor", "expr_gap", "donor_scale", "sharp_ratio", "image_path", "mask_frac",
              "jaw_shift", "qc_detect"]
    for p in PARTS:
        fields += [f"d_donor_{p}", f"d_base_{p}"]
    fields += ["ok_swapped_closer_to_donor", "max_other_shift"]
    man_path = out / "manifest.csv"
    mf = open(man_path, "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(mf, fieldnames=fields)
    wr.writeheader()
    sheet_rows = {p: [] for p in parts}

    n_done = n_base = 0
    t0 = time.time()
    for bp in bases:
        if n_base >= a.n_bases:
            break
        base = imread(bp)
        rec_b = cache.get(bp, base)
        if rec_b is None:
            print(f"  - skip base (no face): {bp.name}")
            continue
        if abs(rec_b["yaw"]) > a.max_base_yaw or abs(rec_b["pitch"] - a.pitch_center) > a.max_base_pitch:
            print(f"  - skip base (yaw {rec_b['yaw']:+.0f}°, pitch {rec_b['pitch']:+.0f}°): {bp.name}")
            continue
        lm_b = rec_b["lm"]
        if a.crop_size > 0:
            # 베이스를 정렬 얼굴 크롭(crop_size)으로 먼저 줄이고 그 위에서 교체 -> 모든 조건이 같은 해상도,
            # 도너 확대 배율도 최종 출력 기준으로 계산됨
            x, y, sz = crop_box(lm_b, base.shape, a.crop_pad)
            base = apply_crop(base, (x, y, sz), a.crop_size)
            lm_b = (lm_b - [x, y]) * (a.crop_size / sz)
            rc = lmk(base)  # 크롭 위에서 다시 검출해야 QC(결과 재검출)와 같은 조건이 됨
            if rc is not None:
                lm_b = rc["lm"]
            rec_b = dict(rec_b, lm=lm_b)
            imwrite(out / "bases" / f"{bp.stem}.png", base)
        n_base += 1
        for part in parts:
            for kind in kinds:
                if kind == "self":
                    did, dpath, rec_d, donor = "SELF", str(bp), rec_b, base
                else:
                    pool = gallery_ids if kind == "leak" else hold_ids
                    did, dpath, rec_d = pick_donor(rng, pool, by_pid, cache, rec_b, part, a)
                    if did is None:
                        print(f"  - no donor for {bp.name}/{part}/{kind}")
                        continue
                    donor = imread(dpath)
                lm_d = rec_d["lm"]
                try:
                    if part == "contour":
                        res, mask, _ = swap_contour(base, lm_b, donor, lm_d)
                    else:
                        res, mask, _ = swap_region(base, lm_b, donor, lm_d, part, a.blend, a.dilate)
                except cv2.error as e:
                    print(f"  - swap failed {bp.name}/{part}/{kind}: {e}")
                    continue
                sid = f"{bp.stem}__{part}__{kind}"
                imwrite(out / "images" / f"{sid}.png", res)
                # 선명도 비율: 교체 영역의 결과 / 같은 영역의 원래 베이스 (1 이면 흔적 없음, <1 이면 흐려짐)
                core = cv2.erode(mask, np.ones((3, 3), np.uint8))
                sb = sharpness(base, core)
                sharp_ratio = sharpness(res, core) / sb if sb and sb == sb and sb > 0 else float("nan")

                row = dict(swap_id=sid, kind=kind, part=part, base_id=bp.stem, base_path=str(bp),
                           donor_id=did, donor_path=dpath, blend=a.blend if part != "contour" else "warp",
                           yaw_base=round(rec_b["yaw"], 1), yaw_donor=round(rec_d["yaw"], 1),
                           pitch_base=round(rec_b["pitch"], 1), pitch_donor=round(rec_d["pitch"], 1),
                           expr_gap=round(expr_gap(rec_b, rec_d, part), 4),
                           donor_scale=round(iod(lm_b) / max(iod(lm_d), 1e-6), 3),
                           sharp_ratio=round(sharp_ratio, 3), image_path=str(out / "images" / f"{sid}.png"),
                           mask_frac=round(float((mask > 0).mean()), 4),
                           jaw_shift=round(jaw_shift(lm_b, lm_d), 4))
                rec_r = lmk(res)
                lm_r = None if rec_r is None else rec_r["lm"]
                row["qc_detect"] = int(lm_r is not None)
                if lm_r is not None:
                    others = []
                    for p in PARTS:
                        dd = part_distance(lm_r, lm_d, p, lm_b, part)
                        db = part_distance(lm_r, lm_b, p, lm_b, part)
                        row[f"d_donor_{p}"], row[f"d_base_{p}"] = round(dd, 4), round(db, 4)
                        if p != part:
                            others.append(db)
                    row["ok_swapped_closer_to_donor"] = int(row[f"d_donor_{part}"] < row[f"d_base_{part}"]) \
                        if kind != "self" else ""
                    row["max_other_shift"] = round(max(others), 4)
                wr.writerow(row)
                n_done += 1
                if len(sheet_rows[part]) < a.sheet_n * len(kinds):
                    lm_show = lm_r if lm_r is not None else lm_b
                    sheet_rows[part].append(np.hstack([
                        thumb(face_crop(base, lm_b), 200, f"base {bp.stem}"[:26]),
                        thumb(face_crop(donor, lm_d), 200, f"donor {did}"[:26]),
                        thumb(face_crop(res, lm_show), 200, f"{kind}:{part}"),
                        thumb(face_crop(cv2.absdiff(res, base) * 3, lm_b), 200, "|diff|x3")]))
        mf.flush()
        print(f"[{n_base}/{a.n_bases}] {bp.name}  rows={n_done}  {time.time() - t0:.0f}s")
    mf.close()
    cache.save()
    for p, rows in sheet_rows.items():
        if rows:
            imwrite(out / "sheets" / f"{p}.jpg", np.vstack(rows))
    summarize(man_path)


def _m(rr, k):
    v = [float(r[k]) for r in rr if r.get(k) not in (None, "", "nan")]
    v = [x for x in v if x == x]
    return float(np.median(v)) if v else float("nan")


def summarize(man_path):
    rows = list(csv.DictReader(open(man_path, encoding="utf-8")))
    if not rows:
        print("no rows")
        return
    print(f"\n[summary] {man_path}  rows={len(rows)}")
    print(f"{'part':8s} {'kind':8s} {'n':>4s} {'det':>5s} {'d_donor':>8s} {'d_base':>8s} "
          f"{'closer2donor':>12s} {'other_shift':>11s} {'expr_gap':>8s} {'scale':>6s} {'sharp':>6s}")
    for part in PARTS:
        for kind in KINDS:
            rr = [r for r in rows if r["part"] == part and r["kind"] == kind]
            if not rr:
                continue
            det = [r for r in rr if r["qc_detect"] == "1"]
            f = lambda k: np.mean([float(r[k]) for r in det]) if det else float("nan")
            closer = [int(r["ok_swapped_closer_to_donor"]) for r in det if r["ok_swapped_closer_to_donor"] != ""]
            print(f"{part:8s} {kind:8s} {len(rr):4d} {len(det) / len(rr):5.2f} "
                  f"{f(f'd_donor_{part}'):8.4f} {f(f'd_base_{part}'):8.4f} "
                  f"{(np.mean(closer) if closer else float('nan')):12.2f} {f('max_other_shift'):11.4f} "
                  f"{np.mean([float(r.get('expr_gap') or 0) for r in rr]):8.3f} "
                  f"{_m(rr, 'donor_scale'):6.2f} {_m(rr, 'sharp_ratio'):6.2f}")
    print("기대: leak/holdout 은 closer2donor ≈ 1, d_base 증가 / self 는 d_base ≈ 0 / other_shift 작게 유지")
    print("      scale = 도너 확대 배율 중앙값, sharp = 교체 영역 선명도 비율 중앙값 (1 근처가 좋음, <1 흐림)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    s = sp.add_parser("index", help="원본 이미지 폴더 -> donors.csv(person_id,path)")
    s.add_argument("--root", required=True)
    s.add_argument("--out", default="donors.csv")
    s.add_argument("--id-regex", default=None, help="파일명에서 인물 ID를 뽑는 정규식 (그룹 1). 없으면 상위 폴더명")
    s.set_defaults(fn=cmd_index)

    s = sp.add_parser("run", help="부위 교체 생성 + QC")
    s.add_argument("--bases", required=True, help="합성 얼굴(베이스) 폴더")
    s.add_argument("--base-list", default=None, help="사용할 베이스 파일명/stem 목록 (예: R(q) 위험이 낮은 것)")
    s.add_argument("--donors", required=True, help="index 로 만든 donors.csv")
    s.add_argument("--exclude", default=None,
                   help="갤러리 템플릿/probe 로 쓴 이미지 경로 목록 (도너 이미지에서 제외; 경로 또는 파일명)")
    s.add_argument("--holdout-ids", default=None, help="홀드아웃 인물 ID 목록 (없으면 무작위로 정해 저장)")
    s.add_argument("--n-holdout", type=int, default=100)
    s.add_argument("--landmarker", required=True, help="MediaPipe face_landmarker.task 경로")
    s.add_argument("--lm-cache", default=None)
    s.add_argument("--out", required=True)
    s.add_argument("--n-bases", type=int, default=50)
    s.add_argument("--parts", default=",".join(PARTS))
    s.add_argument("--kinds", default=",".join(KINDS))
    s.add_argument("--blend", choices=["poisson", "alpha"], default="alpha", help="alpha=LAB 색맞춤+페더링(기본), poisson=seamlessClone")
    s.add_argument("--dilate", type=float, default=0.12, help="마스크 팽창 = IOD x 이 값")
    s.add_argument("--max-base-yaw", type=float, default=15, help="베이스 좌우 회전 상한(도). 넘으면 건너뜀")
    s.add_argument("--max-base-pitch", type=float, default=12, help="베이스 위아래 기울기 상한(도, pitch-center 기준)")
    s.add_argument("--pitch-center", type=float, default=None,
                   help="정면일 때의 pitch 값(도). 생략하면 베이스 pitch 중앙값으로 자동 설정")
    s.add_argument("--yaw-tol", type=float, default=8, help="베이스-도너 yaw 차이 상한(도)")
    s.add_argument("--pitch-tol", type=float, default=8, help="베이스-도너 pitch 차이 상한(도)")
    s.add_argument("--expr-weight", type=float, default=10, help="도너 선택 비용에서 표정 차이 가중치")
    s.add_argument("--expr-tol", type=float, default=0.08,
                   help="부위 표정 차이(블렌드셰이프 평균 절대차)가 이 이하인 후보를 찾으면 탐색 중단")
    s.add_argument("--eyes-with-brows", action="store_true", help="눈 교체에 눈썹 포함 (기본: 눈만)")
    s.add_argument("--max-jaw-shift", type=float, default=0.30,
                   help="contour: 턱선 평균 이동량/IOD 상한 (넘으면 워핑이 과격해 도너 후보에서 제외)")
    s.add_argument("--max-people", type=int, default=25, help="도너 고를 때 시도할 인물 수")
    s.add_argument("--max-imgs", type=int, default=10, help="인물당 랜드마크 검사할 이미지 수")
    s.add_argument("--max-donor-scale", type=float, default=1.3,
                   help="도너 부위 확대 배율 상한(베이스 IOD / 도너 IOD). 넘으면 흐려지므로 제외")
    s.add_argument("--scale-weight", type=float, default=2.0, help="도너 선택 비용에서 확대 배율 가중치")
    s.add_argument("--exclude-donor-ids", default=None, help="도너에서 뺄 인물 ID 목록 (예: 안경 착용자)")
    s.add_argument("--crop-size", type=int, default=512,
                   help="베이스를 이 크기의 정렬 얼굴 크롭으로 줄인 뒤 교체 (0 이면 원본 해상도 그대로)")
    s.add_argument("--crop-pad", type=float, default=0.45, help="크롭 여백 (얼굴 폭 대비)")
    s.add_argument("--sheet-n", type=int, default=6, help="부위별 확인용 시트에 넣을 베이스 수")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_run)

    s = sp.add_parser("summary", help="manifest.csv 요약만 다시 출력")
    s.add_argument("manifest")
    s.set_defaults(fn=lambda a: summarize(a.manifest))

    a = ap.parse_args()
    global EYES_WITH_BROWS
    EYES_WITH_BROWS = getattr(a, "eyes_with_brows", False)
    a.fn(a)


if __name__ == "__main__":
    main()
