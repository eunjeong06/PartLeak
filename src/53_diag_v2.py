"""
Pair-diagnosis module and its evaluation on the part-transplant benchmark.

Question: does synthetic image q contain part p of gallery subject j?  -> pair score R_p(q, j)
Subject view: how much of subject j's part p remains in a dataset?       -> R_p(j) = max_q S_p(q, j)

Scoring (per part block)
  PartSpace: standardise -> PCA (64 for shape, 128 for appearance; appearance is L2-normalised first)
             -> WCCN (shrinkage 0.1) -> centring -> L2; fitted on the gallery minus the 100 held-out subjects
  cos   : cosine between q and the template of subject j
  znorm : template-side normalisation by the scores of j's template against the cohort of transplant bases
          (base-level K-fold: bases of the own fold are excluded)
  snorm : (znorm + image-side normalisation) / 2
  A block "a+b" sums the null-standardised z scores of its components (shape + appearance).
  Calibration: percentile P_p(q, j) against the null pairs (holdout and self images x all subjects,
  other folds only).

Evaluation (all positives are leak pairs, all negatives involve holdout images)
  [1] pair AUC per part (rows = scored part, columns = transplanted part), pre-transplant baseline,
      TPR at FPR 1% / 0.1%
  [2] localisation: argmax_p P_p == transplanted part on positive pairs (chance 0.25)
  [3] overall pair score R(q, j) = max_p P_p
  [4] subject-level scores R_p(j)
  [5] subject scores on the untouched bases (preview for the real 1,000 images)
Outputs: <prefix>_pairs.csv, <prefix>_subjects.csv, <prefix>_summary.csv

Example (paper, Fig. 3-4 / Table 1):
  python 53_diag_v2.py --swap-manifest <SWAP_ROOT>/manifest.csv --holdout protocol/holdout_ids.txt \
      --blocks "eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour" \
      --out-prefix diag_v3
"""

import argparse
import csv
import os
import sys
import time
import zlib
from collections import defaultdict

import numpy as np

PARTS = ["eyes", "nose", "mouth", "contour"]
DEFAULT_BLOCKS = "eyes=mpF_eyes,nose=decaP_nose,mouth=mpF_mouth,contour=mpF_contour,nose_mp=mpF_nose"
VARIANTS = ["cos", "znorm", "snorm"]


# ------------------------------------------------------------------ 입출력 (v1 과 같음)
def norm_id(s):
    s = str(s).strip()
    return s[2:] if s.upper().startswith("ID") else s


def read_ids(path):
    if not path:
        return set()
    with open(path, encoding="utf-8-sig") as f:
        return {norm_id(x) for x in f.read().split() if x.strip()}


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return {str(k): i for i, k in enumerate(d["keys"])}, np.asarray(d["feats"], dtype=np.float64)


def parse_blocks(spec):
    return [tuple(x.strip() for x in tok.split("=")) for tok in spec.split(",")]


class PartSpace:
    """표준화 -> PCA -> 인물 내 공분산 백색화(WCCN) -> L2."""

    def __init__(self, X, y, pca=64, shrink=0.1, seed=0):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        rng = np.random.default_rng(seed)
        sub = Z[rng.choice(len(Z), min(len(Z), 20000), replace=False)]
        self.c = sub.mean(0)
        _, S, Vt = np.linalg.svd(sub - self.c, full_matrices=False)
        k = int(min(pca, (S > S[0] * 1e-4).sum()))
        self.P = Vt[:k].T
        Y = (Z - self.c) @ self.P
        _, yi = np.unique(y, return_inverse=True)
        cnt = np.bincount(yi)
        means = np.zeros((cnt.size, k))
        np.add.at(means, yi, Y)
        means /= cnt[:, None]
        R = Y - means[yi]
        Sw = R.T @ R / len(R)
        Sw = (1 - shrink) * Sw + shrink * np.trace(Sw) / k * np.eye(k)
        ev, U = np.linalg.eigh(Sw)
        self.W = U / np.sqrt(ev)
        self.m = (Y @ self.W).mean(0)
        self.k = k

    def emb(self, X):
        E = ((X - self.mu) / self.sd - self.c) @ self.P @ self.W - self.m
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)


def templates(E, y, ids):
    idx = {p: i for i, p in enumerate(ids)}
    yi = np.array([idx[v] for v in y])
    T = np.zeros((len(ids), E.shape[1]))
    np.add.at(T, yi, E)
    return T / (np.linalg.norm(T, axis=1, keepdims=True) + 1e-12)


# ------------------------------------------------------------------ 통계
def auc(pos, neg):
    pos = np.asarray(pos, np.float64)
    neg = np.asarray(neg, np.float64)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    x = np.concatenate([pos, neg])
    order = x.argsort(kind="mergesort")
    _, inv, cnt = np.unique(x[order], return_inverse=True, return_counts=True)
    avg = np.cumsum(cnt) - (cnt - 1) / 2.0
    ranks = np.empty(len(x))
    ranks[order] = avg[inv]
    return (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def tpr_at(pos, neg, fpr):
    thr = np.quantile(neg, 1 - fpr)
    return float((pos > thr).mean())


def sub(x, n, rng):
    x = np.asarray(x).ravel()
    return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]


def fmt(v, w=8, nd=3):
    return (f"{v:.{nd}f}" if np.isfinite(v) else "-").rjust(w)


# ------------------------------------------------------------------ 점수 행렬
def score_mats(CQ, CB, foldQ, foldB, K):
    """코사인 행렬 -> {변형: (질의 행렬, 베이스 행렬)}. float32."""
    ZQ, ZB = np.empty_like(CQ), np.empty_like(CB)
    for f in range(K):
        ref = CB[foldB != f]
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        ZQ[foldQ == f] = (CQ[foldQ == f] - mu) / sd
        ZB[foldB == f] = (CB[foldB == f] - mu) / sd

    def tnorm(C):
        return (C - C.mean(1, keepdims=True)) / (C.std(1, keepdims=True) + 1e-6)

    return {"cos": (CQ, CB), "znorm": (ZQ, ZB),
            "snorm": (0.5 * (ZQ + tnorm(CQ)), 0.5 * (ZB + tnorm(CB)))}


def calibrate(MQ, MB, null_rows, foldQ, foldB, K, n_null, rng):
    """귀무 쌍 분포 기준 백분위 (다른 fold 의 귀무만). 반환 float32 행렬 2개."""
    PQ, PB = np.empty_like(MQ), np.empty_like(MB)
    for f in range(K):
        nv = np.sort(sub(MQ[null_rows & (foldQ != f)], n_null, rng))
        for M, P, fd in ((MQ, PQ, foldQ), (MB, PB, foldB)):
            r = fd == f
            P[r] = np.searchsorted(nv, M[r], "right") / len(nv)
    return PQ, PB


# ------------------------------------------------------------------ 블록 (2026-12: 모양+외관 결합)
APP_PREFIX = "arcP_"   # 부위 가림 ArcFace 외관 특징 (15_arcface_parts.py). 입력 L2 정규화 후 부위 공간, PCA = app_pca


def l2(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def zstd(MQ, MB, null_rows, foldQ, foldB, K, n_null, rng):
    """귀무 쌍(다른 fold 의 null_rows x 모든 인물) 평균·표준편차로 표준화."""
    ZQ, ZB = np.empty_like(MQ), np.empty_like(MB)
    for f in range(K):
        nv = sub(MQ[null_rows & (foldQ != f)], n_null, rng)
        nv = nv[np.isfinite(nv)]
        mu, sd = float(nv.mean()), float(nv.std()) + 1e-6
        ZQ[foldQ == f] = (MQ[foldQ == f] - mu) / sd
        ZB[foldB == f] = (MB[foldB == f] - mu) / sd
    return ZQ, ZB


def block_mats(fname, feat_gallery, feat_swap, key2id, qkeys, bkeys, foldQ, foldB, K, pca, shrink,
               null_rows, n_null, rng, app_pca=128, ids=None):
    """블록 하나의 점수 행렬 {변형: (질의, 베이스)}, 인물 목록, 질의/베이스 특징 유무.
    fname 에 '+' 가 있으면 (예: mpF_eyes+arcP_eyes) 성분마다 같은 계산을 한 뒤 귀무 표준화 z 를 더함."""
    comps = fname.split("+")
    acc, okQ_all, okB_all = None, None, None
    for c in comps:
        gi, GX = load_npz(os.path.join(feat_gallery, c + ".npz"))
        si, SX = load_npz(os.path.join(feat_swap, c + ".npz"))
        gk = [k for k in gi if k in key2id]
        X = GX[[gi[k] for k in gk]]
        y = np.array([key2id[k] for k in gk])
        ids_c = sorted(set(y))
        if ids is None:
            ids = ids_c
        elif ids_c != ids:
            sys.exit(f"[오류] {c} 의 갤러리 인물 목록이 첫 블록과 다름 ({len(ids_c)} vs {len(ids)})")
        if c.startswith(APP_PREFIX):
            sp = PartSpace(l2(X), y, app_pca, shrink)
            emb = lambda Z, sp=sp: sp.emb(l2(Z))  # noqa: E731
        else:
            sp = PartSpace(X, y, pca, shrink)
            emb = sp.emb
        T = templates(emb(X), y, ids)

        def emb_of(keys):
            ok = np.array([k in si for k in keys])
            E = np.full((len(keys), sp.k), np.nan)
            if ok.any():
                E[ok] = emb(SX[[si[k] for k, o in zip(keys, ok) if o]])
            return E, ok

        EQ, okQ = emb_of(qkeys)
        EB, okB = emb_of(bkeys)
        CQ = (EQ @ T.T).astype(np.float32)
        CB = (EB @ T.T).astype(np.float32)
        mats = score_mats(np.nan_to_num(CQ, nan=0), np.where(okB[:, None], CB, np.nanmean(CB, 0)), foldQ, foldB, K)
        for v in VARIANTS:
            mats[v][0][~okQ] = np.nan
            mats[v][1][~okB] = np.nan
        if len(comps) == 1:
            return mats, ids, okQ, okB
        if acc is None:
            acc = {v: [np.zeros_like(mats[v][0]), np.zeros_like(mats[v][1])] for v in VARIANTS}
            okQ_all, okB_all = okQ.copy(), okB.copy()
        for v in VARIANTS:
            zq, zb = zstd(*mats[v], null_rows, foldQ, foldB, K, n_null, rng)
            acc[v][0] += zq
            acc[v][1] += zb
        okQ_all &= okQ
        okB_all &= okB
        del mats
    return {v: tuple(acc[v]) for v in VARIANTS}, ids, okQ_all, okB_all


# ------------------------------------------------------------------ 메인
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
    ap.add_argument("--blocks", default=DEFAULT_BLOCKS)
    ap.add_argument("--main", default="snorm", choices=VARIANTS)
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--app-pca", type=int, default=128, help="외관 특징(arcP_*) 부위 공간 PCA 차원")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-neg", type=int, default=400000, help="AUC 음성 쌍 표본 수")
    ap.add_argument("--n-null", type=int, default=500000, help="보정 귀무 쌍 표본 수")
    ap.add_argument("--exclude-donors", default="")
    ap.add_argument("--out-prefix", default="diag_v2")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)

    holdout = read_ids(a.holdout)
    key2id = {}
    with open(a.gallery_manifest, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "orig" and norm_id(r["id"]) not in holdout:
                key2id[r["key"]] = norm_id(r["id"])
    with open(a.swap_manifest, newline="", encoding="utf-8-sig") as f:
        swaps = list(csv.DictReader(f))
    excl = read_ids(a.exclude_donors)
    if excl:
        swaps = [r for r in swaps if norm_id(r["donor_id"]) not in excl]
    n = len(swaps)
    sid = np.array([r["swap_id"] for r in swaps])
    base = np.array([r["base_id"] for r in swaps])
    part = np.array([r["part"] for r in swaps])
    kind = np.array([r["kind"] for r in swaps])
    donor = np.array([norm_id(r["donor_id"]) if r["kind"] != "self" else "" for r in swaps])
    ubases = sorted(set(base))
    bidx = {b: i for i, b in enumerate(ubases)}
    qbase = np.array([bidx[b] for b in base])
    foldQ = np.array([zlib.crc32(b.encode()) % a.folds for b in base])
    foldB = np.array([zlib.crc32(b.encode()) % a.folds for b in ubases])
    blocks = parse_blocks(a.blocks)
    print(f"교체 {n}장, 베이스 {len(ubases)}개, holdout {len(holdout)}명 제외, 블록 {[b for b, _ in blocks]}")

    # ---- 블록별 점수 행렬
    ids = None
    MAIN = {}       # 부위 블록: (질의 행렬, 베이스 행렬)  main 변형
    AUCM = defaultdict(dict)   # (variant) -> {(p, b): auc}
    summary = []
    is_hold = kind == "holdout"
    is_null = is_hold | (kind == "self")
    for bname, fname in blocks:
        mats, ids, okQ, okB = block_mats(fname, a.feat_gallery, a.feat_swap, key2id,
                                         [f"synth/images/{s}.png" for s in sid], [f"synth/bases/{b}.png" for b in ubases],
                                         foldQ, foldB, a.folds, a.pca, a.shrink, is_null, a.n_null, rng,
                                         app_pca=a.app_pca, ids=ids)
        if (~okQ).sum() or (~okB).sum():
            print(f"  [누락] {bname}: 교체 {(~okQ).sum()}, 베이스 {(~okB).sum()} (점수 nan)")

        if bname == blocks[0][0]:
            col = {p: i for i, p in enumerate(ids)}
            jd = np.array([col.get(d, -1) for d in donor])
            is_leak = (kind == "leak") & (jd >= 0)
            print(f"갤러리 {len(ids)}명, leak {is_leak.sum()} (도너 템플릿 없음 {((kind == 'leak') & (jd < 0)).sum()}), "
                  f"holdout {is_hold.sum()}, self {(kind == 'self').sum()}")
        for v in VARIANTS:
            MQ, MB = mats[v]
            for p in PARTS:
                q = np.where(is_leak & (part == p))[0]
                neg = sub(MQ[is_hold & (part == p)], a.n_neg, rng)
                AUCM[v][(p, bname)] = auc(MQ[q, jd[q]], neg)
        if bname in PARTS:
            MAIN[bname] = mats[a.main]
            # 대각선 상세
            MQ, MB = mats[a.main]
            q = np.where(is_leak & (part == bname))[0]
            pos, before = MQ[q, jd[q]], MB[qbase[q], jd[q]]
            negH = sub(MQ[is_hold & (part == bname)], a.n_neg, rng)
            negB = sub(MB, a.n_neg, rng)
            nd = MQ[q].copy()
            nd[np.arange(len(q)), jd[q]] = np.nan
            negN = sub(nd[np.isfinite(nd)], a.n_neg, rng)
            within = np.nanmean([(MQ[i] > MQ[i, jd[i]]).sum() for i in q])
            d = dict(section="1_diag", part=bname, variant=a.main, n=len(q),
                     auc_hold=auc(pos, negH), auc_before=auc(before, negB), auc_nondonor=auc(pos, negN),
                     auc_within=1 - within / (len(ids) - 1),
                     tpr1=tpr_at(pos[np.isfinite(pos)], negH, 0.01), tpr01=tpr_at(pos[np.isfinite(pos)], negH, 0.001),
                     tpr1_before=tpr_at(before[np.isfinite(before)], negB, 0.01),
                     up=float(np.nanmean(pos > before)))
            summary.append(d)
        del mats
        print(f"  {bname:9s} ({fname}) 처리 완료, 경과 {(time.time() - t0) / 60:.1f}분")

    # ---- [1] 쌍 AUC 행렬
    print("\n" + "=" * 78)
    print("[1] 쌍 AUC: 양성 (leak 이미지, 실제 도너) vs 음성 (같은 부위 holdout 이미지, 모든 인물)")
    bl = [b for b, _ in blocks]
    for v in VARIANTS:
        print(f"\n  변형: {v}" + ("  <- 주 변형" if v == a.main else ""))
        print(f"  {'part':9s}" + "".join(f"{b:>10s}" for b in bl))
        for p in PARTS:
            print(f"  {p:9s}" + "".join(fmt(AUCM[v][(p, b)], 10) for b in bl))
            for b in bl:
                summary.append(dict(section="1_auc", part=p, block=b, variant=v, auc_hold=AUCM[v][(p, b)]))
    print(f"\n  대각선 상세 ({a.main})")
    print(f"  {'part':9s}{'AUC':>8s}{'교체전':>8s}{'비도너':>8s}{'질의내':>8s}{'TPR@1%':>9s}{'@0.1%':>8s}{'교체전@1%':>11s}{'상승비율':>9s}")
    for d in [x for x in summary if x["section"] == "1_diag"]:
        print(f"  {d['part']:9s}" + fmt(d["auc_hold"]) + fmt(d["auc_before"]) + fmt(d["auc_nondonor"]) +
              fmt(d["auc_within"]) + fmt(d["tpr1"], 9) + fmt(d["tpr01"]) + fmt(d["tpr1_before"], 11) + fmt(d["up"], 9))
    print("  (교체전 = 같은 (베이스, 도너) 쌍을 교체 전 이미지로 잰 값. 상승비율 = 교체 후 점수 > 교체 전 점수인 비율)")

    # ---- 인물 단위 점수 (보정 전 점수로: 백분위는 max 에서 1.0 으로 포화됨)
    # 감사 데이터셋 = leak + holdout 이미지, 귀무 데이터셋 = holdout + self 이미지 (장 수 같음)
    audit = (kind == "leak") | is_hold
    RS, RSarg, RN, RB = {}, {}, {}, {}
    for b in PARTS:
        MQ, MB = MAIN[b]
        A = np.where(audit[:, None], MQ, -np.inf)
        RSarg[b] = np.argmax(np.nan_to_num(A, nan=-np.inf), 0)
        RS[b] = np.nanmax(MQ[audit], 0)
        RN[b] = np.nanmax(MQ[is_null], 0)
        RB[b] = np.nanmax(MB, 0)
        del A

    # ---- 보정
    PQ, PB = {}, {}
    for b in PARTS:
        PQ[b], PB[b] = calibrate(*MAIN[b], is_null, foldQ, foldB, a.folds, a.n_null, rng)
    del MAIN

    # ---- [2] 쌍 국소화, [3] 쌍 종합 점수
    print("\n" + "=" * 78)
    print(f"[2] 쌍 국소화: 양성 쌍에서 P 최고 부위 == 교체 부위 (우연 0.25)")
    q = np.where(is_leak)[0]
    Pa = np.stack([PQ[b][q, jd[q]] for b in PARTS], 1)
    Pb = np.stack([PB[b][qbase[q], jd[q]] for b in PARTS], 1)
    ok = np.isfinite(Pa).all(1) & np.isfinite(Pb).all(1)
    best_a = np.array(PARTS)[np.argmax(np.nan_to_num(Pa, nan=-1), 1)]
    best_b = np.array(PARTS)[np.argmax(np.nan_to_num(Pb, nan=-1), 1)]
    print(f"  {'part':9s}{'교체 후':>9s}{'교체 전':>9s}   평균 P (교체 후: " + " ".join(PARTS) + ")")
    for p in PARTS:
        m = ok & (part[q] == p)
        acc_a, acc_b = (best_a[m] == p).mean(), (best_b[m] == p).mean()
        print(f"  {p:9s}{acc_a:9.3f}{acc_b:9.3f}   " + " ".join(f"{x:.3f}" for x in Pa[m].mean(0)))
        summary.append(dict(section="2_loc", part=p, variant=a.main, n=int(m.sum()), acc=acc_a, acc_before=acc_b))
    print(f"  {'전체':9s}{(best_a[ok] == part[q][ok]).mean():9.3f}{(best_b[ok] == part[q][ok]).mean():9.3f}")

    print(f"\n[3] 쌍 종합 점수 R(q, j) = max_p P_p  AUC (음성 = holdout 이미지 x 모든 인물)")
    Ra = np.nanmax(Pa, 1)
    Rneg = np.max(np.stack([PQ[b][is_hold] for b in PARTS], 0), 0)
    Rneg = sub(Rneg, a.n_neg, rng)
    for p in PARTS + ["all"]:
        m = ok & ((part[q] == p) if p != "all" else True)
        val = auc(Ra[m], Rneg)
        print(f"  {p:9s} AUC {val:.3f}   TPR@1% {tpr_at(Ra[m], Rneg, 0.01):.3f}")
        summary.append(dict(section="3_R", part=p, variant=a.main, auc_hold=val, tpr1=tpr_at(Ra[m], Rneg, 0.01)))

    # ---- [4] 인물 단위
    print("\n" + "=" * 78)
    print(f"[4] 인물 단위 R_p(j) = max_q S_p(q, j), 감사 데이터셋 = leak+holdout {audit.sum()}장")
    print(f"    인물 백분위 = 귀무 데이터셋(holdout+self {is_null.sum()}장)에서 같은 방식으로 구한 max 분포 기준")
    J = len(ids)
    PS = {b: np.searchsorted(np.sort(RN[b]), RS[b], "right") / J for b in PARTS}
    donated = defaultdict(set)
    for i in np.where(is_leak)[0]:
        donated[jd[i]].add(part[i])
    never = np.array([j not in donated for j in range(J)])
    print(f"  기증 인물 {len(donated)}명, 미기증 인물 {never.sum()}명. 행 = 기증 부위, 열 = 점수 부위 (AUC 기증 vs 미기증)")
    print(f"  {'part':9s}{'n양성':>7s}" + "".join(f"{b:>9s}" for b in PARTS) + f"{'TPR@5%':>9s}")
    for p in PARTS:
        posj = np.array([p in donated[j] for j in range(J)])
        cells = [auc(RS[b][posj], RS[b][never]) for b in PARTS]
        t5 = tpr_at(RS[p][posj], RS[p][never], 0.05)
        print(f"  {p:9s}{posj.sum():7d}" + "".join(fmt(c, 9) for c in cells) + fmt(t5, 9))
        summary.append(dict(section="4_subject", part=p, variant=a.main, n=int(posj.sum()),
                            auc_hold=cells[PARTS.index(p)], tpr1=t5))
    print("  귀무 대비 백분위 > 0.95 인 비율: 기증 인물 " +
          ", ".join(f"{p} {np.mean([PS[p][j] > 0.95 for j in donated if p in donated[j]]):.3f}" for p in PARTS) +
          f" / 미기증 인물 " + ", ".join(f"{p} {np.mean(PS[p][never] > 0.95):.3f}" for p in PARTS))
    one = [j for j in donated if len(donated[j]) == 1]
    Rj = np.stack([PS[b] for b in PARTS], 1)
    bestj = np.array(PARTS)[Rj.argmax(1)]
    accs = {p: np.mean([bestj[j] == p for j in one if p in donated[j]]) for p in PARTS}
    allacc = np.mean([bestj[j] in donated[j] for j in one])
    print(f"  국소화 (한 부위만 기증한 {len(one)}명, 백분위 최고 부위): " +
          ", ".join(f"{p} {accs[p]:.3f}" for p in PARTS) + f", 전체 {allacc:.3f} (우연 0.25)")
    summary.append(dict(section="4_loc", variant=a.main, n=len(one), acc=allacc))

    # ---- [5] 베이스만
    print("\n" + "=" * 78)
    print(f"[5] 교체 전 베이스 {len(ubases)}장만으로 본 인물 위험 (실제 합성 데이터셋 진단 미리보기)")
    print(f"    R_p(j) = max_베이스 S_p. 참고: 귀무 데이터셋은 {is_null.sum()}장이라 max 가 더 큼")
    print(f"  {'part':9s}{'중앙':>8s}{'90%':>8s}{'99%':>8s}{'최대':>8s}   상위 3명 (id:점수)")
    for b in PARTS:
        qv = np.nanpercentile(RB[b], [50, 90, 99, 100])
        top = np.argsort(-np.nan_to_num(RB[b], nan=-np.inf))[:3]
        print(f"  {b:9s}" + "".join(fmt(x) for x in qv) + "   " + " ".join(f"{ids[j]}:{RB[b][j]:.2f}" for j in top))

    # ---- 저장
    with open(a.out_prefix + "_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["swap_id", "base_id", "part", "donor_id", "fold"] + [f"P_{b}" for b in PARTS] +
                   [f"P0_{b}" for b in PARTS] + ["best", "best_before"])
        for k, i in enumerate(q):
            w.writerow([sid[i], base[i], part[i], donor[i], foldQ[i]] + [f"{x:.5f}" for x in Pa[k]] +
                       [f"{x:.5f}" for x in Pb[k]] + [best_a[k], best_b[k]])
    with open(a.out_prefix + "_subjects.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "donated"] + [f"R_{b}" for b in PARTS] + [f"Pct_{b}" for b in PARTS] +
                   [f"argmax_swap_{b}" for b in PARTS] + [f"Rbase_{b}" for b in PARTS])
        for j in range(J):
            w.writerow([ids[j], "|".join(sorted(donated.get(j, [])))] + [f"{RS[b][j]:.4f}" for b in PARTS] +
                       [f"{PS[b][j]:.4f}" for b in PARTS] + [sid[RSarg[b][j]] for b in PARTS] +
                       [f"{RB[b][j]:.4f}" for b in PARTS])
    keys = ["section", "part", "block", "variant", "n", "auc_hold", "auc_before", "auc_nondonor", "auc_within",
            "tpr1", "tpr01", "tpr1_before", "up", "acc", "acc_before"]
    with open(a.out_prefix + "_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for d in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    print(f"\n저장: {a.out_prefix}_pairs.csv, {a.out_prefix}_subjects.csv, {a.out_prefix}_summary.csv"
          f"  (경과 {(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
