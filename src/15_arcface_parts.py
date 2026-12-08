"""
Part appearance features: ArcFace embedding of a face in which only one part is visible.

Shape features (MediaPipe landmarks, DECA shape) ignore texture, whereas a leaked part also carries
eyelid creases, nasal shading and lip colour. The face is aligned to the 112x112 ArcFace template
(same 5-point alignment as 14_arcface.py), every pixel outside a fixed part mask (defined in the aligned
coordinates, so no landmarks are needed) is set to mid-grey, and the crop is embedded by ArcFace and L2-normalised.
  eyes = band around both eyes, nose = bridge to alae, mouth = box around the mouth,
  contour = outside an inner ellipse (jaw line and cheek border)
Output: <out-dir>/arcparts.npz (feats = [eyes 512 | nose 512 | mouth 512 | contour 512]);
        `split` writes arcP_eyes.npz ... arcP_contour.npz for 53-58. --mask-preview saves a mask check image.

Examples:
  python 15_arcface_parts.py partswap --swap-manifest <SWAP_ROOT>/manifest.csv --swap-root <SWAP_ROOT> \
      --model-dir <BUFFALO_L> --out-dir features_partswap_v3
  python 15_arcface_parts.py manifest --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
      --datasets orig,synth --model-dir <BUFFALO_L> --out-dir features --max-rank 4
  python 15_arcface_parts.py split --out-dir features
  python 15_arcface_parts.py split --out-dir features_partswap_v3
"""

import argparse
import csv
import importlib.util
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from featcommon import FeatureStore, load_manifest, resolve_path, run_batch  # noqa: E402

_spec = importlib.util.spec_from_file_location("arc14", os.path.join(HERE, "14_arcface.py"))
A = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(A)

PARTS = ["eyes", "nose", "mouth", "contour"]


def make_masks():
    """정렬 112x112 좌표의 부위 마스크 (float, 경계 부드럽게). ARC_DST: 눈 (38,52)(73,52), 코 (56,72), 입꼬리 (41,92)(71,92)"""
    m = {p: np.zeros((112, 112), np.float32) for p in PARTS}
    cv2.ellipse(m["eyes"], (38, 50), (17, 11), 0, 0, 360, 1, -1)
    cv2.ellipse(m["eyes"], (73, 50), (17, 11), 0, 0, 360, 1, -1)
    cv2.fillPoly(m["nose"], [np.array([[48, 50], [64, 50], [72, 80], [40, 80]], np.int32)], 1)
    cv2.ellipse(m["mouth"], (56, 93), (22, 12), 0, 0, 360, 1, -1)
    inner = np.zeros((112, 112), np.float32)
    cv2.ellipse(inner, (56, 62), (34, 38), 0, 0, 360, 1, -1)
    m["contour"] = 1 - inner
    m["contour"][:40] = 0      # 이마·머리카락 위쪽은 제외 (턱선·볼 가장자리만)
    return {p: cv2.GaussianBlur(v, (7, 7), 2)[..., None] for p, v in m.items()}


MASKS = make_masks()


class PartArc:
    """ArcFace 정렬 크롭에 부위 마스크 4개를 씌워 한 번에(배치 4) 임베딩."""

    def __init__(self, fx):
        self.fx = fx

    def crop(self, img, k):
        M, _ = cv2.estimateAffinePartial2D(k.astype(np.float32), A.ARC_DST, method=cv2.LMEDS)
        return cv2.warpAffine(img, M, (112, 112), borderValue=0).astype(np.float32)

    def embed(self, img, k):
        c = self.crop(img, k)
        batch = np.stack([c * MASKS[p] + 127.5 * (1 - MASKS[p]) for p in PARTS])
        blob = cv2.dnn.blobFromImages(batch, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        e = self.fx.rec.run(None, {self.fx.rin: blob})[0]
        e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
        return e.ravel()


class Direct:
    def __init__(self, pa):
        self.pa = pa

    def __call__(self, path):
        return self.pa.embed(*self.pa.fx.kps_of(path))


class Shared:
    """부위 교체 이미지는 베이스에서 검출한 5점을 그대로 씀 (14_arcface.SharedAlign 과 같음)."""

    def __init__(self, pa, base_of):
        self.pa, self.base_of, self.cache = pa, base_of, {}

    def __call__(self, path):
        bp = self.base_of.get(path, path)
        if bp not in self.cache:
            self.cache[bp] = self.pa.fx.kps_of(bp)[1]
        img = A.imread(path)
        p = img.shape[0] // 2
        img = cv2.copyMakeBorder(img, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        return self.pa.embed(img, self.cache[bp])


def split(out_dir):
    d = np.load(os.path.join(out_dir, "arcparts.npz"), allow_pickle=False)
    for i, p in enumerate(PARTS):
        np.savez(os.path.join(out_dir, f"arcP_{p}.npz"), keys=d["keys"], feats=d["feats"][:, i * 512:(i + 1) * 512])
    print(f"나눔: {out_dir}\\arcP_<부위>.npz  ({len(d['keys'])}장)")


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="mode", required=True)
    for name in ("manifest", "partswap"):
        s = sp.add_parser(name)
        s.add_argument("--model-dir", required=True)
        s.add_argument("--out-dir", required=True)
        s.add_argument("--limit", type=int, default=0)
        s.add_argument("--retry-failed", action="store_true")
        s.add_argument("--mask-preview", default="", help="첫 이미지의 마스크 확인 그림 경로 (png)")
        s.add_argument("--det-size", type=int, default=640 if name == "manifest" else 320)
        s.add_argument("--threads", type=int, default=7,
                       help="onnxruntime CPU 스레드 (논리 코어 전부를 쓰면 오히려 2배 이상 느려짐, 6~8 권장)")
        if name == "manifest":
            s.add_argument("--manifest", default="manifest.csv")
            s.add_argument("--orig-root", required=True)
            s.add_argument("--max-rank", type=int, default=4, help="인물마다 rank < N 인 사진만 (ArcFace 갤러리와 같은 4장)")
            s.add_argument("--synth-root", default="", help="실제 합성 이미지 루트 (--datasets 에 synth 를 넣을 때)")
            s.add_argument("--datasets", default="orig", help="orig / synth / orig,synth")
        else:
            s.add_argument("--swap-manifest", required=True)
            s.add_argument("--swap-root", required=True)
    s = sp.add_parser("split")
    s.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    if a.mode == "split":
        return split(a.out_dir)

    import onnxruntime as ort

    def sess(path):
        so = ort.SessionOptions()
        so.intra_op_num_threads = a.threads
        so.log_severity_level = 3
        return ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])

    A.make_session = sess          # 14_arcface 의 기본값(논리 코어 전부) 대신
    fx = A.ArcFace(a.model_dir, a.det_size, pad_first=(a.mode == "partswap"))
    pa = PartArc(fx)
    if a.mode == "manifest":
        rows = load_manifest(a.manifest)
        orig_root, synth_root, datasets = a.orig_root, a.synth_root, tuple(a.datasets.split(","))
        fn = Direct(pa)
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
        fn = Shared(pa, base_of)

    first = next(r for r in rows if r["dataset"] in datasets)
    p0 = resolve_path(first, orig_root, synth_root)
    if not os.path.exists(p0):
        sys.exit(f"[경로 오류] 첫 이미지가 없음: {p0}")
    if a.mask_preview:
        img, k = fx.kps_of(p0)
        c = pa.crop(img, k)
        tiles = [c] + [c * MASKS[p] + 127.5 * (1 - MASKS[p]) for p in PARTS]
        ok, buf = cv2.imencode(".png", cv2.resize(np.hstack(tiles).astype(np.uint8), None, fx=3, fy=3))
        buf.tofile(a.mask_preview)
        print(f"마스크 확인 그림: {a.mask_preview}")
    store = FeatureStore(a.out_dir, "arcparts", retry_failed=a.retry_failed)
    run_batch(rows, store, fn, orig_root, synth_root, datasets=datasets, limit=a.limit, save_every=500,
              max_rank=getattr(a, "max_rank", 0))


if __name__ == "__main__":
    main()
