"""
Build manifest.csv: the list of gallery (AI-Hub Celeb-K) and synthetic images to process.

- Original images: the subject ID is read from the file name <date>_ID####_<set>_<code>_N<frame>.png.
  --per-id images are taken per subject, spread evenly over expression/angle codes, and frames are
  sampled at even intervals in time (consecutive frames are near duplicates).
- Synthetic images: every image under --synth-root (key = synth/<file name>).

The manifest used in the paper is protocol/gallery_manifest.csv.

Example:
  python 10_make_manifest.py --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> --per-id 12 --out manifest.csv
"""

import argparse
import csv
import math
import os
import re
from collections import defaultdict

PAT = re.compile(r"^(\d{8})_ID(\d{4})_([A-Za-z]+)_(\d+)_N(\d+)\.(png|jpg|jpeg)$", re.I)
IMG_EXT = (".png", ".jpg", ".jpeg")


def scan_orig(root):
    by_id = defaultdict(lambda: defaultdict(list))
    n_files = 0
    for dp, _dn, fns in os.walk(root):
        for f in fns:
            m = PAT.match(f)
            if not m:
                continue
            rel = os.path.relpath(os.path.join(dp, f), root).replace(os.sep, "/")
            code = f"{m.group(3)}_{m.group(4)}"
            by_id[m.group(2)][code].append((int(m.group(5)), rel))
            n_files += 1
    return by_id, n_files


def evenly(items, n):
    if len(items) <= n:
        return list(items)
    if n == 1:
        return [items[len(items) // 2]]
    idx = []
    for j in range(n):
        i = round(j * (len(items) - 1) / (n - 1))
        if i not in idx:
            idx.append(i)
    return [items[i] for i in idx]


def pick_frames(codes, k):
    """코드별로 균등 간격 샘플링한 뒤 코드를 번갈아 가며(round-robin) k장 반환."""
    order = sorted(codes)
    per_code = math.ceil(k / len(order))
    chosen = {c: evenly(sorted(codes[c]), per_code) for c in order}
    out = []
    for i in range(per_code):
        for c in order:
            if i < len(chosen[c]):
                out.append((c, chosen[c][i][1]))
    return out[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-root", required=True, help="압축 푼 원본 폴더들의 상위 폴더")
    ap.add_argument("--synth-root", required=True)
    ap.add_argument("--per-id", type=int, default=12, help="원본 인당 샘플 수")
    ap.add_argument("--out", default="manifest.csv")
    args = ap.parse_args()

    rows = []
    by_id, n_files = scan_orig(args.orig_root)
    print(f"원본: 규칙에 맞는 파일 {n_files}장, ID {len(by_id)}명 발견")
    for id_ in sorted(by_id):
        for rank, (code, rel) in enumerate(pick_frames(by_id[id_], args.per_id)):
            rows.append({"key": f"orig/{rel}", "dataset": "orig", "relpath": rel,
                         "id": id_, "code": code, "rank": rank})
    n_orig = len(rows)

    synth = sorted(f for f in os.listdir(args.synth_root) if f.lower().endswith(IMG_EXT))
    for f in synth:
        rows.append({"key": f"synth/{f}", "dataset": "synth", "relpath": f,
                     "id": "", "code": "", "rank": ""})
    print(f"합성: {len(synth)}장")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "dataset", "relpath", "id", "code", "rank"])
        w.writeheader()
        w.writerows(rows)
    print(f"manifest 저장: {args.out} (원본 샘플 {n_orig}장 + 합성 {len(synth)}장)")


if __name__ == "__main__":
    main()
