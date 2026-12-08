"""
Convert a part_swap.py output folder to the manifest format read by the extractors (11/13).

- transplant images images/<base>__<part>__<kind>.png -> dataset=synth, relpath=images/...
- pre-transplant base crops bases/<base>.png          -> dataset=synth, relpath=bases/...
  (bases are extracted too, so before/after are compared at the same 512x512 crop)
Use the part_swap output folder as --synth-root and a separate --out-dir when extracting.

Example:
  python 50_partswap_manifest.py --swap-root <SWAP_ROOT> --out manifest_partswap.csv
"""

import argparse
import csv
import os

IMG_EXT = (".png", ".jpg", ".jpeg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--swap-root", required=True, help="part_swap.py --out 으로 지정했던 폴더")
    ap.add_argument("--out", default="manifest_partswap.csv")
    args = ap.parse_args()

    rows = []
    for sub in ("bases", "images"):
        d = os.path.join(args.swap_root, sub)
        if not os.path.isdir(d):
            print(f"  ! 폴더 없음: {d}")
            continue
        for f in sorted(os.listdir(d)):
            if f.lower().endswith(IMG_EXT):
                rel = f"{sub}/{f}"
                rows.append({"key": f"synth/{rel}", "dataset": "synth", "relpath": rel,
                             "id": "", "code": "", "rank": ""})
        print(f"{sub}: {sum(r['relpath'].startswith(sub + '/') for r in rows)}장")

    with open(args.out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["key", "dataset", "relpath", "id", "code", "rank"])
        w.writeheader()
        w.writerows(rows)
    print(f"manifest 저장: {args.out} ({len(rows)}장)")


if __name__ == "__main__":
    main()
