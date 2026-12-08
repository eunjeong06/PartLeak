"""
Whole-face ArcFace embeddings (512-D, L2-normalised) with onnxruntime only (no insightface build).

Models (insightface buffalo_l): det_10g.onnx (SCRFD detector + 5 points) and w600k_r50.onnx (ArcFace R50).
Pipeline: largest face by SCRFD -> 5-point alignment to 112x112 -> ArcFace -> L2.
For part-transplant images the 5 points detected on the base are reused, so all conditions share the alignment.
Install onnxruntime-directml / onnxruntime-gpu instead of onnxruntime to use a GPU.

Modes
  manifest : original (gallery) images of manifest.csv           -> <out-dir>/arcface.npz
  partswap : bases and transplant images of the partswap manifest -> <out-dir>/arcface.npz
             keys = synth/bases/<base_id>.png, synth/images/<swap_id>.png
Interrupted runs resume (featcommon.FeatureStore).

Examples:
  python 14_arcface.py partswap --swap-manifest <SWAP_ROOT>/manifest.csv --swap-root <SWAP_ROOT> \
      --model-dir <BUFFALO_L> --out-dir features_partswap_v3
  python 14_arcface.py manifest --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
      --datasets orig synth --max-rank 4 --model-dir <BUFFALO_L> --out-dir features
"""

import argparse
import csv
import os
import sys

import cv2
import numpy as np
import onnxruntime as ort

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from featcommon import FeatureStore, load_manifest, resolve_path, run_batch  # noqa: E402

ARC_DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                    [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


def imread(path):
    """한글 경로에서도 읽히게 (cv2.imread 는 Windows 한글 경로 실패)."""
    buf = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"이미지를 읽을 수 없음: {path}")
    return img


def make_session(path):
    prov = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
            if p in ort.get_available_providers()]
    so = ort.SessionOptions()
    so.intra_op_num_threads = os.cpu_count() or 4
    so.log_severity_level = 3  # 검출기 출력 크기 경고(무해) 숨김
    return ort.InferenceSession(path, sess_options=so, providers=prov)


class SCRFD:
    """insightface SCRFD(det_10g) 후처리를 그대로 옮김. 반환: (박스 N x 5, 5점 N x 5 x 2)"""

    def __init__(self, path, size=640, thresh=0.5):
        self.s = make_session(path)
        self.inp = self.s.get_inputs()[0].name
        self.size, self.thresh = size, thresh
        n_out = len(self.s.get_outputs())
        self.fmc, self.strides, self.na = (3, [8, 16, 32], 2) if n_out in (6, 9) else (5, [8, 16, 32, 64, 128], 1)
        self.kps = n_out in (9, 15)
        self.centers = {}

    def detect(self, img):
        h, w = img.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((self.size, self.size, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (self.size, self.size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.s.run(None, {self.inp: blob})
        outs = [o[0] if o.ndim == 3 else o for o in outs]
        boxes, kpss = [], []
        for i, st in enumerate(self.strides):
            sc = outs[i].reshape(-1)
            bb = outs[i + self.fmc].reshape(-1, 4) * st
            fh, fw = self.size // st, self.size // st
            key = (fh, fw, st)
            if key not in self.centers:
                c = np.stack(np.mgrid[:fh, :fw][::-1], axis=-1).astype(np.float32).reshape(-1, 2) * st
                self.centers[key] = np.repeat(c, self.na, axis=0) if self.na > 1 else c
            c = self.centers[key]
            keep = np.where(sc >= self.thresh)[0]
            if not len(keep):
                continue
            b = np.concatenate([c - bb[:, :2], c + bb[:, 2:]], 1)[keep]
            boxes.append(np.concatenate([b, sc[keep, None]], 1))
            if self.kps:
                kp = outs[i + 2 * self.fmc].reshape(-1, 10) * st
                kp = (np.tile(c, 5) + kp).reshape(-1, 5, 2)[keep]
                kpss.append(kp)
        if not boxes:
            return np.zeros((0, 5)), np.zeros((0, 5, 2))
        boxes = np.concatenate(boxes)
        boxes[:, :4] /= scale
        kp = np.concatenate(kpss) / scale if kpss else np.zeros((len(boxes), 5, 2))
        return boxes, kp


class ArcFace:
    def __init__(self, model_dir, det_size=640, pad_first=False):
        self.pad_first = pad_first
        self.det = SCRFD(os.path.join(model_dir, "det_10g.onnx"), det_size)
        self.rec = make_session(os.path.join(model_dir, "w600k_r50.onnx"))
        self.rin = self.rec.get_inputs()[0].name
        print(f"onnxruntime 장치: {self.rec.get_providers()[0]}, CPU 스레드 {os.cpu_count()}, 검출 크기 {det_size}")

    def _kps(self, img):
        boxes, kps = self.det.detect(img)
        if not len(boxes):
            return None
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return kps[int(np.argmax(area * boxes[:, 4]))]

    def embed(self, img, k):
        M, _ = cv2.estimateAffinePartial2D(k.astype(np.float32), ARC_DST, method=cv2.LMEDS)
        crop = cv2.warpAffine(img, M, (112, 112), borderValue=0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.rec.run(None, {self.rin: blob})[0].ravel()
        return e / (np.linalg.norm(e) + 1e-12)

    def kps_of(self, path):
        """반환: (검출에 쓴 이미지, 5점). 실패 시 RuntimeError"""
        img = imread(path)

        def padded(im):  # 얼굴이 화면을 꽉 채운 크롭은 여백을 주면 검출됨
            p = im.shape[0] // 2
            return cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=0)

        if self.pad_first:  # 512 정렬 크롭: 처음부터 여백을 붙여 검출을 한 번만
            img = padded(img)
        k = self._kps(img)
        if k is None:
            img = padded(img) if not self.pad_first else img
            k = self._kps(img) if not self.pad_first else None
        if k is None:
            raise RuntimeError("얼굴 검출 실패")
        return img, k

    def __call__(self, path):
        return self.embed(*self.kps_of(path))


class SharedAlign:
    """부위 교체 이미지는 베이스와 같은 512 크롭이므로, 베이스에서 검출한 5점으로 정렬한다.
    -> 검출은 베이스 677장만 (빠름), 베이스와 교체 이미지의 정렬이 완전히 같아서 정렬 잡음이 없음."""

    def __init__(self, fx, base_of):
        self.fx, self.base_of, self.cache = fx, base_of, {}

    def __call__(self, path):
        bp = self.base_of.get(path, path)
        if bp not in self.cache:
            self.cache[bp] = self.fx.kps_of(bp)[1]
        k = self.cache[bp]
        img = imread(path)
        if self.fx.pad_first:
            p = img.shape[0] // 2
            img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        return self.fx.embed(img, k)


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="mode", required=True)
    for name in ("manifest", "partswap"):
        s = sp.add_parser(name)
        s.add_argument("--model-dir", required=True, help="det_10g.onnx 와 w600k_r50.onnx 가 있는 폴더")
        s.add_argument("--out-dir", required=True)
        s.add_argument("--limit", type=int, default=0, help="앞에서 N장만 (경로 확인용)")
        s.add_argument("--retry-failed", action="store_true")
        s.add_argument("--det-size", type=int, default=640 if name == "manifest" else 320,
                       help="검출 입력 크기. 원본(작은 얼굴)은 640, 512 크롭은 320 이면 충분")
        if name == "manifest":
            s.add_argument("--manifest", default="manifest.csv")
            s.add_argument("--orig-root", required=True)
            s.add_argument("--synth-root", default="")
            s.add_argument("--datasets", nargs="+", default=["orig"])
            s.add_argument("--max-rank", type=int, default=0,
                           help="인물마다 rank < N 인 이미지만 (0=전부). 처리 순서는 rank 낮은 순이라 모든 인물이 고르게 채워짐")
        else:
            s.add_argument("--swap-manifest", required=True)
            s.add_argument("--swap-root", required=True)
    a = ap.parse_args()

    if a.mode == "manifest":
        rows = load_manifest(a.manifest)
        orig_root, synth_root = a.orig_root, a.synth_root
        datasets = tuple(a.datasets)
    else:
        with open(a.swap_manifest, newline="", encoding="utf-8-sig") as f:
            sw = list(csv.DictReader(f))
        rows, seen, base_of = [], set(), {}
        for r in sw:
            base_of[os.path.join(a.swap_root, "images", f"{r['swap_id']}.png")] = \
                os.path.join(a.swap_root, "bases", f"{r['base_id']}.png")
            for key, rel in ((f"synth/bases/{r['base_id']}.png", f"bases/{r['base_id']}.png"),
                             (f"synth/images/{r['swap_id']}.png", f"images/{r['swap_id']}.png")):
                if key not in seen:
                    seen.add(key)
                    rows.append(dict(key=key, dataset="synth", relpath=rel, rank="0"))
        orig_root, synth_root, datasets = "", a.swap_root, ("synth",)

    # 경로 확인: 첫 대상 이미지가 없으면 바로 멈춤
    first = next((r for r in rows if r["dataset"] in datasets), None)
    if first is None:
        sys.exit("처리할 행이 없음 (--datasets 확인)")
    p0 = resolve_path(first, orig_root, synth_root)
    if not os.path.exists(p0):
        sys.exit(f"[경로 오류] 첫 이미지가 없음: {p0}\n  relpath = {first['relpath']}  -> 루트 인자를 확인하세요")
    print(f"경로 확인 OK: {p0}")

    fx = ArcFace(a.model_dir, a.det_size, pad_first=(a.mode == "partswap"))
    if a.mode == "partswap":
        fx = SharedAlign(fx, base_of)
    store = FeatureStore(a.out_dir, "arcface", retry_failed=a.retry_failed)
    run_batch(rows, store, fx, orig_root, synth_root, datasets=datasets, limit=a.limit, save_every=500,
              max_rank=getattr(a, "max_rank", 0))


if __name__ == "__main__":
    main()
