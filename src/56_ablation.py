"""
Ablation: change one component of 53_diag_v2.py at a time and collect the results in one table.

Conditions (same data, same 5 folds, leak vs holdout)
  full         shape + appearance (eyes/mouth/contour mpF, nose decaP; appearance for eyes/nose/mouth),
               PCA 64/128 + WCCN (shrink 0.1) + s-norm
  shape_only   no appearance            app_only    no shape (contour keeps its shape feature)
  app_contour  appearance also for the contour
  cos          raw cosine instead of s-norm      znorm  z-norm only
  no_wccn      shrinkage 1.0 (identity within-subject covariance)
  all_mp       MediaPipe shape for all parts     all_deca  DECA shape for all parts
Metrics: pair AUC per part, localisation accuracy (chance 0.25), AUC of R = max_p P_p.
Outputs: <out-dir>/ablation_table.csv and <out-dir>/abl_<condition>_* per condition.

Example (paper, Table 2):
  python 56_ablation.py --swap-manifest <SWAP_ROOT>/manifest.csv --holdout protocol/holdout_ids.txt --out-dir ablation_v2
"""

import argparse
import csv
import os
import subprocess
import sys
import time

PARTS = ["eyes", "nose", "mouth", "contour"]
# 2026-12-07: 전체 방법 = 모양 + 부위 외관(arcP, 눈·코·입), 윤곽은 모양만. 예전 전체 방법은 shape_only.
FULL_BLOCKS = "eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour"
SHAPE_BLOCKS = "eyes=mpF_eyes,nose=decaP_nose,mouth=mpF_mouth,contour=mpF_contour"
CONDITIONS = [
    ("full", "전체 방법 (모양+외관)", []),
    ("cos", "s-norm 없이 (코사인)", ["--main", "cos"]),
    ("znorm", "s-norm 대신 z-norm", ["--main", "znorm"]),
    ("no_wccn", "WCCN 없이", ["--shrink", "1.0"]),
    ("shape_only", "모양만 (외관 없음, 예전 전체 방법)", ["--blocks", SHAPE_BLOCKS]),
    ("app_only", "외관만", ["--blocks", "eyes=arcP_eyes,nose=arcP_nose,mouth=arcP_mouth,contour=arcP_contour"]),
    ("app_contour", "윤곽에도 외관 더함", ["--blocks", FULL_BLOCKS.replace("contour=mpF_contour", "contour=mpF_contour+arcP_contour")]),
    ("all_mp", "모양 식별자 통일: MediaPipe", ["--blocks", "eyes=mpF_eyes+arcP_eyes,nose=mpF_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour"]),
    ("all_deca", "모양 식별자 통일: DECA", ["--blocks", "eyes=decaP_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=decaP_mouth+arcP_mouth,contour=decaP_contour"]),
]


def read_summary(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["section"] == "1_diag":
                out[("auc", r["part"])] = float(r["auc_hold"])
                out[("auc_before", r["part"])] = float(r["auc_before"])
            elif r["section"] == "2_loc":
                out[("loc", r["part"])] = float(r["acc"])
                out[("n", r["part"])] = int(r["n"])
            elif r["section"] == "3_R" and r["part"] == "all":
                out[("R", "all")] = float(r["auc_hold"])
    n = sum(out[("n", p)] for p in PARTS)
    out[("loc", "all")] = sum(out[("loc", p)] * out[("n", p)] for p in PARTS) / n
    out[("auc", "mean")] = sum(out[("auc", p)] for p in PARTS) / 4
    return out


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swap-manifest", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--feat-swap", default="features_partswap_v3")
    ap.add_argument("--feat-gallery", default="features")
    ap.add_argument("--gallery-manifest", default="manifest.csv")
    ap.add_argument("--diag", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "53_diag_v2.py"))
    ap.add_argument("--out-dir", default="ablation")
    ap.add_argument("--only", default="", help="쉼표로 조건 이름 지정 (비우면 전부)")
    ap.add_argument("--skip-existing", action="store_true", help="이미 summary 가 있는 조건은 다시 안 돌림")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    conds = [c for c in CONDITIONS if not only or c[0] in only]
    t0 = time.time()

    results = {}
    for name, label, extra in conds:
        prefix = os.path.join(a.out_dir, f"abl_{name}")
        summ = prefix + "_summary.csv"
        if not (a.skip_existing and os.path.exists(summ)):
            cmd = [sys.executable, a.diag, "--swap-manifest", a.swap_manifest, "--holdout", a.holdout,
                   "--feat-swap", a.feat_swap, "--feat-gallery", a.feat_gallery,
                   "--gallery-manifest", a.gallery_manifest, "--blocks", FULL_BLOCKS,
                   "--out-prefix", prefix] + extra
            print(f"[{name}] {label} 실행 중 ...", flush=True)
            with open(prefix + "_log.txt", "w", encoding="utf-8", errors="replace") as lf:
                env = dict(os.environ, PYTHONIOENCODING="utf-8")
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env).returncode
            if rc != 0 or not os.path.exists(summ):
                print(f"  [오류] {name} 실패 (로그: {prefix}_log.txt)")
                continue
        results[name] = read_summary(summ)
        print(f"  {name} 완료, 경과 {(time.time() - t0) / 60:.1f}분", flush=True)

    # ---- 표
    cols = [("auc", p) for p in PARTS] + [("auc", "mean"), ("loc", "all")] + [("loc", p) for p in PARTS] + [("R", "all")]
    head = ["AUC_" + p for p in PARTS] + ["AUC_mean", "LOC_all"] + ["LOC_" + p for p in PARTS] + ["R_AUC"]
    print("\n" + "=" * 110)
    print("제거 실험: 쌍 AUC (leak vs holdout), 국소화 정확도 (우연 0.25), 종합 R AUC.  괄호 = full 대비 차이")
    print(f"  {'condition':12s}" + "".join(f"{h:>15s}" for h in head))
    full = results.get("full")
    for name, label, _ in conds:
        if name not in results:
            continue
        r = results[name]
        cells = []
        for c in cols:
            v = r[c]
            if full is not None and name != "full":
                cells.append(f"{v:.3f}({v - full[c]:+.3f})".rjust(15))
            else:
                cells.append(f"{v:.3f}".rjust(15))
        print(f"  {name:12s}" + "".join(cells))
    print("  참고: 교체 전 기준선 AUC (full) " +
          ", ".join(f"{p} {full[('auc_before', p)]:.3f}" for p in PARTS) if full else "")

    out = os.path.join(a.out_dir, "ablation_table.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["condition", "label"] + head)
        for name, label, _ in conds:
            if name in results:
                w.writerow([name, label] + [f"{results[name][c]:.4f}" for c in cols])
    print(f"\n저장: {out}  (경과 {(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
