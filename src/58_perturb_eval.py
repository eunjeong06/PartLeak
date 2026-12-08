"""
Robustness check, step 2: evaluate the module with perturbed appearance features.

1) features_pertmix_<level>: copy the clean features (features_partswap_v3) and replace the arcP_* rows of
   the perturbed images (shape features stay clean, so only the effect of exact pixel copies is measured)
2) run 53_diag_v2 on the same 300-base subset for clean / mild / strong and print one table

Example (paper, robustness paragraph):
  python 58_perturb_eval.py --holdout protocol/holdout_ids.txt \
      --sub-manifest <OUT>/partswap_pert_mild/manifest.csv > perturb_eval_log.txt
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ["eyes", "nose", "mouth", "contour"]
SHAPE = ["mpF_eyes", "decaP_nose", "mpF_mouth", "mpF_contour"]
BLOCKS = ("eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour,"
          "eyes_app=arcP_eyes,nose_app=arcP_nose,mouth_app=arcP_mouth")


def merge(clean_dir, pert_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for f in SHAPE:
        shutil.copy(os.path.join(clean_dir, f + ".npz"), os.path.join(out_dir, f + ".npz"))
    for p in PARTS:
        c = np.load(os.path.join(clean_dir, f"arcP_{p}.npz"))
        q = np.load(os.path.join(pert_dir, f"arcP_{p}.npz"))
        keys = [str(k) for k in c["keys"]]
        F = np.array(c["feats"])
        idx = {k: i for i, k in enumerate(keys)}
        n = 0
        for k, v in zip(q["keys"], q["feats"]):
            k = str(k)
            if k.startswith("synth/images/") and k in idx:
                F[idx[k]] = v
                n += 1
        np.savez(os.path.join(out_dir, f"arcP_{p}.npz"), keys=np.array(keys), feats=F)
        print(f"  {out_dir} arcP_{p}: 변형 특징으로 바꾼 키 {n}개")


def read_summary(path):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["section"], []).append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--sub-manifest", required=True, help="300개 베이스 부분집합 manifest (57 출력)")
    ap.add_argument("--levels", default="mild,strong")
    ap.add_argument("--out-dir", default="perturb")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    conds = [("clean", "features_partswap_v3")]
    for L in a.levels.split(","):
        mdir = f"features_pertmix_{L}"
        merge("features_partswap_v3", f"features_pert_{L}", mdir)
        conds.append((L, mdir))
    res = {}
    for name, fdir in conds:
        prefix = os.path.join(a.out_dir, f"pert_{name}")
        cmd = [sys.executable, os.path.join(HERE, "53_diag_v2.py"), "--swap-manifest", a.sub_manifest,
               "--holdout", a.holdout, "--feat-swap", fdir, "--blocks", BLOCKS, "--out-prefix", prefix]
        print(f"[{name}] 실행 중 ...", flush=True)
        with open(prefix + "_log.txt", "w", encoding="utf-8", errors="replace") as lf:
            rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                env=dict(os.environ, PYTHONIOENCODING="utf-8")).returncode
        if rc:
            sys.exit(f"[오류] {name} 실패: {prefix}_log.txt")
        res[name] = read_summary(prefix + "_summary.csv")

    # 표: 쌍 AUC (결합 / 외관만), TPR@1%, 국소화
    print("\n" + "=" * 90)
    print("강건성 점검 (300 베이스 부분집합). 변형 = 교체 부위 영역 흐림+색 변화 (leak/holdout/self 같은 분포)")
    print(f"  {'cond':8s}" + "".join(f"{'AUC_' + p:>12s}" for p in PARTS) + f"{'AUCmean':>9s}"
          + "".join(f"{'app_' + p:>11s}" for p in PARTS[:3]) + f"{'LOC':>7s}" + "".join(f"{'TPR1_' + p:>11s}" for p in PARTS))
    for name, _ in conds:
        S = res[name]
        auc = {r["part"]: float(r["auc_hold"]) for r in S["1_auc"] if r["variant"] == "snorm" and r["block"] == r["part"]}
        app = {r["part"]: float(r["auc_hold"]) for r in S["1_auc"] if r["variant"] == "snorm" and r["block"] == r["part"] + "_app"}
        tpr = {r["part"]: float(r["tpr1"]) for r in S["1_diag"]}
        locp = {r["part"]: float(r["acc"]) for r in S["2_loc"]}
        locv = float(np.mean([locp[p] for p in PARTS]))   # 부위별 n 이 같음
        print(f"  {name:8s}" + "".join(f"{auc[p]:12.3f}" for p in PARTS) + f"{np.mean([auc[p] for p in PARTS]):9.3f}"
              + "".join(f"{app[p]:11.3f}" for p in PARTS[:3]) + f"{locv:7.3f}" + "".join(f"{tpr[p]:11.3f}" for p in PARTS)
              + "  loc " + " ".join(f"{locp[p]:.3f}" for p in PARTS))


if __name__ == "__main__":
    main()
