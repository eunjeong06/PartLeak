"""
Batch MediaPipe FaceMesh landmark extraction (478 points, 3D).

Landmarks are normalised (nose tip at the origin, scaled by the outer-eye-corner distance).
Images are read with PIL so that non-ASCII paths work on Windows.
Output: <out-dir>/mediapipe.npz (keys/feats), consumed by 52_part_features.py.

Example:
  python 11_extract_mediapipe.py --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
      --model face_landmarker.task --out-dir features
  (try --limit 20 first to check the paths)
"""

import argparse

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from featcommon import FeatureStore, load_manifest, run_batch


def build_landmarker(model_path):
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    return mp_vision.FaceLandmarker.create_from_options(options)


def make_extractor(landmarker):
    def extract(path):
        rgb = np.ascontiguousarray(np.array(Image.open(path).convert("RGB")))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = landmarker.detect(image)
        if not result.face_landmarks:
            raise RuntimeError("얼굴 미검출")
        lm = result.face_landmarks[0]
        coords = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
        # 01_mediapipe_landmarks.py 와 동일한 정규화
        nose = coords[1]
        scale = np.linalg.norm(coords[33] - coords[263]) + 1e-8
        return ((coords - nose) / scale).flatten()
    return extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--orig-root", required=True)
    ap.add_argument("--synth-root", required=True)
    ap.add_argument("--model", default="face_landmarker.task")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--datasets", choices=["orig", "synth", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="시험용: 이번 실행에서 처리할 최대 장수")
    ap.add_argument("--max-rank", type=int, default=0,
                    help="원본은 인당 rank < N 인 프레임만 처리 (0=전부). 나중에 값을 키워 다시 실행하면 추가분만 처리")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    ds = ("orig", "synth") if args.datasets == "both" else (args.datasets,)
    rows = load_manifest(args.manifest)
    store = FeatureStore(args.out_dir, "mediapipe", args.retry_failed)
    extract = make_extractor(build_landmarker(args.model))
    run_batch(rows, store, extract, args.orig_root, args.synth_root, ds, args.limit, max_rank=args.max_rank)


if __name__ == "__main__":
    main()
