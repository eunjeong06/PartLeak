"""
Batch DECA FLAME identity-shape extraction (100-D), run in the DECA environment (Linux/WSL).

DECA and the FAN detector are created once and reused for all images. When FAN finds no face, DECA
silently uses the whole image by default; here the failure is detected and recorded instead.
Only the shape code is needed, so encode(use_detail=False) skips the detail encoder.
Output: <out-dir>/deca.npz, consumed by 52_part_features.py (deca mode).

Example:
  python 13_extract_deca.py --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
      --deca-repo <DECA_REPO> --out-dir features
"""

import os

# torch.compile(triton) 이슈 회피: torch import 전에 설정
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from featcommon import FeatureStore, load_manifest, run_batch  # noqa: E402


def make_extractor(deca, datasets_mod, device, det_size=384):
    holder = {"td": None, "found": False}

    def extract(path):
        td = holder["td"]
        if td is None:
            td = datasets_mod.TestData(path, iscrop=True, face_detector="fan", sample_step=10)
            det = getattr(td, "face_detector", None)
            if det is not None:
                orig_run = det.run

                def run(image):
                    # 얼굴 검출(S3FD)은 이미지가 클수록 매우 느리다. 긴 변을 det_size로 줄여서 검출하고
                    # bbox를 원래 좌표로 되돌린다. (DECA 입력 크롭은 원본 해상도에서 그대로 수행)
                    h, w = image.shape[:2]
                    s = det_size / max(h, w) if det_size else 1.0
                    if s < 1:
                        small = np.array(Image.fromarray(image).resize(
                            (max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR))
                        bbox, kind = orig_run(small)
                        if len(bbox) >= 4:
                            bbox = [v / s for v in bbox]
                        out = (bbox, kind)
                    else:
                        out = orig_run(image)
                    holder["found"] = len(out[0]) >= 4  # 실패 시 [0] 이 반환됨
                    return out
                det.run = run
            else:
                print("경고: td.face_detector 를 찾지 못해 얼굴 미검출 감지를 건너뜁니다.")
                holder["found"] = True
            holder["td"] = td
        else:
            td.imagepath_list = [path]

        if getattr(td, "face_detector", None) is not None:
            holder["found"] = False
        item = td[0]
        if not holder["found"]:
            raise RuntimeError("FAN 얼굴 미검출")

        images = item["image"].to(device)[None, ...]
        with torch.no_grad():
            codedict = deca.encode(images, use_detail=False)
        return codedict["shape"].detach().cpu().numpy().flatten()
    return extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--orig-root", required=True)
    ap.add_argument("--synth-root", required=True)
    ap.add_argument("--deca-repo", required=True, help="DECA 저장소 경로 (decalib 폴더가 있는 곳)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--det-size", type=int, default=384,
                    help="얼굴 검출 시 이미지 긴 변을 이 크기로 축소 (0=축소 안 함, 느림)")
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--datasets", choices=["orig", "synth", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-rank", type=int, default=0,
                    help="원본은 인당 rank < N 인 프레임만 처리 (0=전부). 나중에 값을 키워 다시 실행하면 추가분만 처리")
    ap.add_argument("--retry-failed", action="store_true")
    args = ap.parse_args()

    # 상대경로 인자를 DECA 저장소로 chdir 하기 전에 절대경로로 바꿔 둔다
    for a in ("manifest", "orig_root", "synth_root", "out_dir"):
        setattr(args, a, os.path.abspath(getattr(args, a)))
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)  # featcommon

    repo = os.path.abspath(args.deca_repo)
    sys.path.insert(0, repo)
    os.chdir(repo)
    from decalib.datasets import datasets  # noqa: E402
    from decalib.deca import DECA  # noqa: E402
    from decalib.utils.config import cfg as deca_cfg  # noqa: E402

    deca_cfg.rasterizer_type = "pytorch3d"  # CPU 환경에서 CUDA 전용 렌더러 회피
    deca_cfg.model.use_tex = False
    deca = DECA(config=deca_cfg, device=args.device)

    ds = ("orig", "synth") if args.datasets == "both" else (args.datasets,)
    rows = load_manifest(args.manifest)
    store = FeatureStore(args.out_dir, "deca", args.retry_failed)
    run_batch(rows, store, make_extractor(deca, datasets, args.device, args.det_size),
              args.orig_root, args.synth_root, ds, args.limit, max_rank=args.max_rank)


if __name__ == "__main__":
    main()
