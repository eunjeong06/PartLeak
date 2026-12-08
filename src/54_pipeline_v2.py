"""
Two-stage pipeline on the part-transplant benchmark: candidate retrieval (1:N) -> pair diagnosis (1:1).

Stage 1 candidates per image
  arc   : ArcFace top-K
  union : ArcFace top-K  U  per-part top-K (eyes, nose, mouth, contour)
  fused : top-N subjects of the whole gallery by z_fused = z_arc(snorm) + standardised max_p z_p   [paper]
Stage 2: for each candidate pair, part z scores (null-standardised s-norm, other folds only),
  percentiles P_p, ArcFace z_arc and the fused score; leaked part = part with the highest P (ties by z).
Confidence intervals: bootstrap over bases.

Outputs
  [0] ArcFace alone, [1] stage-1 recall (ArcFace / own part / union / fused, equal candidate budgets),
  [1c] fused vs union at the same budget, [2] retrieved-pair localisation and end-to-end rate,
  <prefix>_candidates.csv, <prefix>_summary.csv

Example (paper, Fig. 5):
  python 54_pipeline_v2.py --swap-manifest <SWAP_ROOT>/manifest.csv --holdout protocol/holdout_ids.txt \
      --blocks "eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour" \
      --out-prefix pipeline5
"""

import argparse
import csv
import importlib.util
import os
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("diag2", os.path.join(HERE, "53_diag_v2.py"))
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

PARTS = D.PARTS
DEFAULT_BLOCKS = "eyes=mpF_eyes,nose=decaP_nose,mouth=mpF_mouth,contour=mpF_contour"
SRC_NAMES = ["arc"] + PARTS          # src 비트: arc=1, eyes=2, nose=4, mouth=8, contour=16


# ------------------------------------------------------------------ 점수 행렬
def mats_for(T, EQ, EB, okQ, okB, foldQ, foldB, K, variant):
    CQ = (np.nan_to_num(EQ) @ T.T).astype(np.float32)
    CB = (np.nan_to_num(EB) @ T.T).astype(np.float32)
    CBs = np.where(okB[:, None], CB, np.nanmean(np.where(okB[:, None], CB, np.nan), 0))
    m = D.score_mats(CQ, CBs, foldQ, foldB, K)
    MQ, MB = m[variant]
    MQ[~okQ] = np.nan
    MB[~okB] = np.nan
    CQ[~okQ] = np.nan
    CB[~okB] = np.nan
    return MQ, MB, CQ, CB


def zcal(MQ, MB, null_rows, foldQ, foldB, K, n_null, rng):
    """귀무 쌍(다른 fold 의 holdout·self 이미지 x 모든 인물) 평균·표준편차로 표준화. 백분위와 달리 포화되지 않음."""
    ZQ, ZB = np.empty_like(MQ), np.empty_like(MB)
    for f in range(K):
        nv = D.sub(MQ[null_rows & (foldQ != f)], n_null, rng)
        nv = nv[np.isfinite(nv)]
        mu, sd = float(nv.mean()), float(nv.std()) + 1e-6
        ZQ[foldQ == f] = (MQ[foldQ == f] - mu) / sd
        ZB[foldB == f] = (MB[foldB == f] - mu) / sd
    return ZQ, ZB


def ranks_of(S, j):
    out = np.full(len(S), np.nan)
    ok = (j >= 0) & np.isfinite(S[np.arange(len(S)), np.maximum(j, 0)])
    out[ok] = (S[ok] > S[ok, j[ok]][:, None]).sum(1) + 1
    return out


def topk_idx(S, k):
    S = np.nan_to_num(S, nan=-np.inf)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, idx, 1), axis=1, kind="stable")
    return np.take_along_axis(idx, o, 1)


def set_size(mats):
    C = np.sort(np.concatenate(mats, 1), 1)
    return 1 + (np.diff(C, axis=1) != 0).sum(1)


def rank01(x):
    """0~1 순위 (nan 은 nan). 결합 순위용."""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    o = np.argsort(x[ok], kind="mergesort")
    r = np.empty(ok.sum())
    r[o] = np.arange(ok.sum())
    out[ok] = r / max(ok.sum() - 1, 1)
    return out


# ------------------------------------------------------------------ 부트스트랩 (베이스 단위)
class WAuc:
    """가중 AUC. 한 번 정렬해 두고 부트스트랩 가중치(베이스 뽑힌 횟수)만 바꿔 O(n) 으로 다시 계산."""

    def __init__(self, s, pos, grp):
        ok = np.isfinite(s)
        s, self.pos, self.grp = s[ok], pos[ok].astype(np.float64), grp[ok]
        self.o = np.argsort(s, kind="mergesort")
        ss = s[self.o]
        self.g = np.concatenate([[0], np.cumsum(ss[1:] != ss[:-1])]) if len(ss) else np.zeros(0, int)
        self.ng = int(self.g[-1]) + 1 if len(ss) else 0
        self.po = self.pos[self.o]
        self.go = self.grp[self.o]

    def __call__(self, cnt=None):
        if self.ng == 0:
            return np.nan
        w = np.ones(len(self.o)) if cnt is None else cnt[self.go].astype(np.float64)
        Np = np.bincount(self.g, w * self.po, self.ng)
        Nn = np.bincount(self.g, w * (1 - self.po), self.ng)
        den = Np.sum() * Nn.sum()
        return float((Np * (np.cumsum(Nn) - Nn + 0.5 * Nn)).sum() / den) if den > 0 else np.nan


def ci_vals(vals):
    vals = np.asarray([v for v in vals if np.isfinite(v)])
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) else (np.nan, np.nan)


def mean_ci(x, grp, boots):
    x = np.asarray(x, np.float64)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    vals = []
    for c in boots:
        w = c[grp]
        vals.append((w * x).sum() / w.sum() if w.sum() > 0 else np.nan)
    return (float(x.mean()),) + ci_vals(vals)


def auc_ci(s, pos, grp, boots):
    W = WAuc(s, pos, grp)
    return (W(),) + ci_vals([W(c) for c in boots])


def f3(v):
    return "  -  " if not np.isfinite(v) else f"{v:.3f}"


def fci(t):
    return f"{f3(t[0])} [{f3(t[1])},{f3(t[2])}]"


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
    ap.add_argument("--arc", default="arcface", help="ArcFace npz 이름 (확장자 제외)")
    ap.add_argument("--variant", default="snorm", choices=D.VARIANTS)
    ap.add_argument("--arc-rank", default="cos", choices=["cos", "snorm"], help="ArcFace 1단계 순위 점수")
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--app-pca", type=int, default=128, help="외관 특징(arcP_*) 부위 공간 PCA 차원")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--ks", default="1,5,10,20,50", help="1단계 재현율 표의 K 목록 (ArcFace·부위 각각 K명)")
    ap.add_argument("--k-arc", type=int, default=10, help="2단계에 넘길 ArcFace 후보 수")
    ap.add_argument("--k-part", type=int, default=10, help="2단계에 넘길 부위별 후보 수")
    ap.add_argument("--k-fused", type=int, default=48,
                    help="[1c]/[2] 결합 z 전체 정렬로 뽑는 후보 수 (합집합 10:10 의 평균 후보 수와 비슷하게)")
    ap.add_argument("--grid", default="10:10,20:8,25:6,30:5,40:3,48:0,0:12",
                    help="[1b] 후보 배분 격자 k_arc:k_part 목록 (총 후보 약 48 근처)")
    ap.add_argument("--boot", type=int, default=300, help="베이스 단위 부트스트랩 횟수 (0 = CI 없음)")
    ap.add_argument("--n-neg", type=int, default=400000)
    ap.add_argument("--n-null", type=int, default=500000)
    ap.add_argument("--n-mx", type=int, default=300000, help="부위 max z 의 귀무 분포 표본 수")
    ap.add_argument("--no-cand-csv", action="store_true", help="후보 쌍 csv 를 저장하지 않음")
    ap.add_argument("--out-prefix", default="pipeline2")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    ks = [int(x) for x in a.ks.split(",")]

    holdout = D.read_ids(a.holdout)
    key2id = {}
    with open(a.gallery_manifest, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "orig" and D.norm_id(r["id"]) not in holdout:
                key2id[r["key"]] = D.norm_id(r["id"])
    with open(a.swap_manifest, newline="", encoding="utf-8-sig") as f:
        swaps = list(csv.DictReader(f))
    sid = np.array([r["swap_id"] for r in swaps])
    base = np.array([r["base_id"] for r in swaps])
    part = np.array([r["part"] for r in swaps])
    kind = np.array([r["kind"] for r in swaps])
    donor = np.array([D.norm_id(r["donor_id"]) if r["kind"] != "self" else "" for r in swaps])
    ubases = sorted(set(base))
    nb = len(ubases)
    bidx = {b: i for i, b in enumerate(ubases)}
    qbase = np.array([bidx[b] for b in base])
    foldQ = np.array([zlib.crc32(b.encode()) % a.folds for b in base])
    foldB = np.array([zlib.crc32(b.encode()) % a.folds for b in ubases])
    is_hold = kind == "holdout"
    is_null = is_hold | (kind == "self")

    # ---- 점수 행렬: 부위 4개 + ArcFace  (부위는 snorm 원점수 대신 z, P 만 보관해서 메모리 절약)
    ids = None
    PQ, PB, ZQ, ZB = {}, {}, {}, {}
    for bname, fname in D.parse_blocks(a.blocks) + [("arc", a.arc)]:
        if bname != "arc":     # 부위 블록: 53 의 block_mats (모양+외관 결합 'a+b' 지원)
            mats, ids, okQ, okB = D.block_mats(fname, a.feat_gallery, a.feat_swap, key2id,
                                               [f"synth/images/{s}.png" for s in sid],
                                               [f"synth/bases/{b}.png" for b in ubases],
                                               foldQ, foldB, a.folds, a.pca, a.shrink, is_null, a.n_null, rng,
                                               app_pca=a.app_pca, ids=ids)
            if (~okQ).sum() or (~okB).sum():
                print(f"  [누락] {bname}: 교체 {(~okQ).sum()}, 베이스 {(~okB).sum()}")
            MQ, MB = mats[a.variant]
            del mats
            PQ[bname], PB[bname] = D.calibrate(MQ, MB, is_null, foldQ, foldB, a.folds, a.n_null, rng)
            ZQ[bname], ZB[bname] = zcal(MQ, MB, is_null, foldQ, foldB, a.folds, a.n_null, rng)
            del MQ, MB
            print(f"  {bname:8s} ({fname}) 완료, 경과 {(time.time() - t0) / 60:.1f}분")
            continue
        gi, GX = D.load_npz(os.path.join(a.feat_gallery, fname + ".npz"))
        si, SX = D.load_npz(os.path.join(a.feat_swap, fname + ".npz"))
        gk = [k for k in gi if k in key2id]
        X = GX[[gi[k] for k in gk]]
        y = np.array([key2id[k] for k in gk])
        ids_b = sorted(set(y))
        if ids is None:
            ids = ids_b
        if bname == "arc":
            keep = np.isin(y, ids)
            X, y = X[keep], y[keep]
            missing = sorted(set(ids) - set(y))
            if missing:
                print(f"  [주의] ArcFace 템플릿이 없는 인물 {len(missing)}명 (점수 nan)")
            E = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
            T = np.zeros((len(ids), E.shape[1]))
            col = {p: i for i, p in enumerate(ids)}
            np.add.at(T, np.array([col[v] for v in y]), E)
            T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
            if missing:
                T[[col[p] for p in missing]] = np.nan
            emb = lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)  # noqa: E731
            dim = E.shape[1]
        else:
            if ids_b != ids:
                sys.exit(f"[오류] {bname} 갤러리 인물 목록이 다름")
            sp = D.PartSpace(X, y, a.pca, a.shrink)
            T = D.templates(sp.emb(X), y, ids)
            emb, dim = sp.emb, sp.k

        def emb_of(keys):
            ok = np.array([k in si for k in keys])
            E_ = np.full((len(keys), dim), np.nan)
            if ok.any():
                E_[ok] = emb(SX[[si[k] for k, o in zip(keys, ok) if o]])
            return E_, ok

        EQ, okQ = emb_of([f"synth/images/{s}.png" for s in sid])
        EB, okB = emb_of([f"synth/bases/{b}.png" for b in ubases])
        if (~okQ).sum() or (~okB).sum():
            print(f"  [누락] {bname}: 교체 {(~okQ).sum()}, 베이스 {(~okB).sum()}")
        MQ, MB, CQ, CB = mats_for(np.nan_to_num(T), EQ, EB, okQ, okB, foldQ, foldB, a.folds, a.variant)
        if bname == "arc" and np.isnan(T).any():
            bad = np.isnan(T).any(1)
            for M in (MQ, MB, CQ, CB):
                M[:, bad] = np.nan
        PQ[bname], PB[bname] = D.calibrate(MQ, MB, is_null, foldQ, foldB, a.folds, a.n_null, rng)
        ZQ[bname], ZB[bname] = zcal(MQ, MB, is_null, foldQ, foldB, a.folds, a.n_null, rng)
        if bname == "arc":
            COS = (CQ, CB)
            MQa, MBa = MQ, MB
        else:
            del MQ, MB, CQ, CB
        print(f"  {bname:8s} ({fname}) 완료, 경과 {(time.time() - t0) / 60:.1f}분")

    J = len(ids)
    col = {p: i for i, p in enumerate(ids)}
    jd = np.array([col.get(d, -1) for d in donor])
    is_leak = (kind == "leak") & (jd >= 0)
    print(f"갤러리 {J}명, leak {is_leak.sum()}, holdout {is_hold.sum()}, self {(kind == 'self').sum()}, 베이스 {nb}")
    rb = np.random.default_rng(1)
    boots = [np.bincount(rb.integers(0, nb, nb), minlength=nb) for _ in range(a.boot)]
    summary = []

    # ---- [0] ArcFace 단독 (54 와 같음)
    print("\n" + "=" * 78)
    print("[0] ArcFace 단독 (54 와 같음)")
    CQ, CB = COS
    rk_a = ranks_of(CQ, jd)
    rk_b = ranks_of(CB[qbase], jd)
    print(f"  {'part':9s}{'1:N AUC':>9s}{'R1 후':>8s}{'R10 후':>8s}{'R1 전':>8s}{'R10 전':>8s}{'순위중앙 후/전':>16s}"
          f"{'1:1 AUC':>9s}{'1:1 전':>8s}")
    for p in PARTS:
        m = part == p
        auc1n = D.auc(np.nanmax(MQa[m & is_leak], 1), np.nanmax(MQa[m & is_hold], 1))
        q = np.where(m & is_leak)[0]
        ra, rbf = rk_a[q], rk_b[q]
        a11 = D.auc(MQa[q, jd[q]], D.sub(MQa[m & is_hold], a.n_neg, rng))
        b11 = D.auc(MBa[qbase[q], jd[q]], D.sub(MBa, a.n_neg, rng))
        print(f"  {p:9s}{auc1n:9.3f}{np.nanmean(ra <= 1):8.3f}{np.nanmean(ra <= 10):8.3f}{np.nanmean(rbf <= 1):8.3f}"
              f"{np.nanmean(rbf <= 10):8.3f}{f'{np.nanmedian(ra):.0f}/{np.nanmedian(rbf):.0f}':>16s}{a11:9.3f}{b11:8.3f}")
        summary.append(dict(section="0_arc", part=p, auc_1n=auc1n, r1=np.nanmean(ra <= 1), r10=np.nanmean(ra <= 10),
                            med_rank=np.nanmedian(ra), med_rank_before=np.nanmedian(rbf), auc=a11, auc_before=b11))
    del MQa, MBa

    # ---- 1단계 순위
    RA_Q = CQ if a.arc_rank == "cos" else ZQ["arc"]
    RA_B = CB if a.arc_rank == "cos" else ZB["arc"]
    if a.arc_rank != "cos":
        rk_a, rk_b = ranks_of(RA_Q, jd), ranks_of(RA_B[qbase], jd)
    rk_p = {p: ranks_of(ZQ[p], jd) for p in PARTS}
    rk_p0 = {p: ranks_of(ZB[p][qbase], jd) for p in PARTS}
    pidx_all = np.array([PARTS.index(p) for p in part])
    rk_own = np.stack([rk_p[p] for p in PARTS], 1)[np.arange(len(part)), pidx_all]

    audit = np.where((kind == "leak") | is_hold)[0]
    na = len(audit)
    grid = [tuple(int(v) for v in t.split(":")) for t in a.grid.split(",")] if a.grid else []
    kmax = max(ks + [a.k_arc, a.k_part] + [max(x) for x in grid])
    topA = topk_idx(RA_Q[audit], kmax)
    topP = {p: topk_idx(ZQ[p][audit], kmax) for p in PARTS}

    def hit(r, K):
        return np.where(np.isfinite(r), r <= K, False)

    # ---- [1] 1단계 재현율
    print("\n" + "=" * 78)
    print(f"[1] 1단계 재현율: 도너가 후보 안에 드는 leak 이미지 비율 (ArcFace 순위 = {a.arc_rank}, 부위 순위 = {a.variant})")
    print("    해당부위 = 교체된 부위 블록 하나만 (정답 부위를 안다고 가정, 참고용)")
    print("    부위합 = 4부위 각각 상위 K 합집합, 전체 = ArcFace ∪ 부위합, Arc@같은수 = ArcFace 만으로 전체와 같은 수를 뽑은 경우")
    gq_all = qbase
    union_rows = {}     # K -> (union 적중 여부, 평균 후보 수)  [1c] 비교용
    for K in ks:
        sz_p = set_size([topP[p][:, :K] for p in PARTS]).mean()
        sz_u = set_size([topA[:, :K]] + [topP[p][:, :K] for p in PARTS]).mean()
        Keq = int(round(sz_u))
        print(f"\n  K={K}  평균 후보 수: ArcFace {K}, 부위합 {sz_p:.1f}, 전체 {sz_u:.1f}")
        print(f"  {'part':9s}{'ArcFace':>23s}{'해당부위':>9s}{'부위합':>9s}{'전체':>23s}{'전체(교체 전)':>14s}{f'Arc@{Keq}':>9s}")
        for p in PARTS + ["all"]:
            q = np.where(is_leak & ((part == p) if p != "all" else True))[0]
            g = gq_all[q]
            hA = hit(rk_a[q], K)
            hO = hit(rk_own[q], K)
            hP = np.any([hit(rk_p[b][q], K) for b in PARTS], 0)
            hU = hA | hP
            hU0 = hit(rk_b[q], K) | np.any([hit(rk_p0[b][q], K) for b in PARTS], 0)
            hEq = hit(rk_a[q], Keq)
            if p == "all":
                union_rows[K] = (hU, sz_u)
            cA, cU = mean_ci(hA, g, boots), mean_ci(hU, g, boots)
            print(f"  {p:9s}{fci(cA):>23s}{f3(hO.mean()):>9s}{f3(hP.mean()):>9s}{fci(cU):>23s}"
                  f"{f3(hU0.mean()):>14s}{f3(hEq.mean()):>9s}")
            summary.append(dict(section="1_recall", part=p, k=K, n=len(q), size_parts=sz_p, size_union=sz_u,
                                recall_arc=cA[0], recall_arc_lo=cA[1], recall_arc_hi=cA[2], recall_own=hO.mean(),
                                recall_parts=hP.mean(), recall_union=cU[0], recall_union_lo=cU[1],
                                recall_union_hi=cU[2], recall_union_before=hU0.mean(),
                                k_eq=Keq, recall_arc_eq=hEq.mean()))

    # ---- 부위 max z 의 귀무 분포 (결합 점수용)
    nr = np.where(is_null)[0]
    rs, cs = rng.choice(nr, a.n_mx), rng.integers(0, J, a.n_mx)
    zmx = np.nanmax(np.stack([ZQ[p][rs, cs] for p in PARTS], 1), 1)
    mu_mx, sd_mx = float(np.nanmean(zmx)), float(np.nanstd(zmx)) + 1e-6

    # ---- [1c] 결합 z 전체 정렬: 갤러리 전원을 z_arc + 표준화 부위max z 로 정렬해 상위 N 명을 후보로
    #      (합집합처럼 출처별 상위 K 를 따로 뽑지 않음. 쌍 점수는 행렬 곱이라 전원 계산 비용이 작음)
    FZ = (ZQ["arc"].astype(np.float64)
          + (np.nanmax(np.stack([ZQ[p] for p in PARTS], 0), 0) - mu_mx) / sd_mx).astype(np.float32)
    rk_f = ranks_of(np.nan_to_num(FZ, nan=-np.inf), jd)
    rk_f0 = ranks_of(np.nan_to_num((ZB["arc"].astype(np.float64) + (np.nanmax(np.stack(
        [ZB[p] for p in PARTS], 0), 0) - mu_mx) / sd_mx)[qbase], nan=-np.inf), jd)
    rk_as = ranks_of(np.nan_to_num(ZQ["arc"], nan=-np.inf), jd)      # ArcFace snorm z 단독
    budgets = sorted({int(round(s)) for _, s in union_rows.values()} | {a.k_fused})
    print("\n" + "=" * 78)
    print("[1c] 결합 z 전체 정렬 재현율 [95% CI]. 후보 수 = 합집합(K)의 평균 후보 수에 맞춤")
    print("     결합 = z_arc(snorm) + (max_p z_p - 귀무 평균) / 귀무 표준편차, 갤러리 전원 정렬")
    print(f"  {'후보수':>6s} {'part':9s}{'ArcFace cos':>23s}{'ArcFace snorm':>23s}{'합집합':>23s}{'결합 전체정렬':>23s}"
          f"{'결합(교체 전)':>14s}{'결합-합집합 [CI]':>26s}")
    size2u = {int(round(s)): (h, K) for K, (h, s) in union_rows.items()}
    for N in budgets:
        for p in PARTS + ["all"]:
            q = np.where(is_leak & ((part == p) if p != "all" else True))[0]
            g = gq_all[q]
            hC, hS, hF = hit(rk_a[q], N), hit(rk_as[q], N), hit(rk_f[q], N)
            h0 = hit(rk_f0[q], N)
            cC, cS, cF = mean_ci(hC, g, boots), mean_ci(hS, g, boots), mean_ci(hF, g, boots)
            if N in size2u and p == "all":
                hU = size2u[N][0]
                cU, cD = mean_ci(hU, g, boots), mean_ci(hF.astype(float) - hU, g, boots)
                su, sd_ = fci(cU), f"{cD[0]:+.3f} [{cD[1]:+.3f},{cD[2]:+.3f}]"
            else:
                cU, cD, su, sd_ = (np.nan,) * 3, (np.nan,) * 3, "-", "-"
            print(f"  {N:6d} {p:9s}{fci(cC):>23s}{fci(cS):>23s}{su:>23s}{fci(cF):>23s}{f3(h0.mean()):>14s}{sd_:>26s}")
            summary.append(dict(section="1c_fused_recall", part=p, size=N, n=len(q),
                                recall_arc=cC[0], recall_arc_snorm=cS[0], recall_arc_snorm_lo=cS[1],
                                recall_arc_snorm_hi=cS[2], recall_union=cU[0],
                                recall_fused=cF[0], recall_fused_lo=cF[1], recall_fused_hi=cF[2],
                                recall_fused_before=h0.mean(), diff_union=cD[0], diff_union_lo=cD[1],
                                diff_union_hi=cD[2]))
    q = np.where(is_leak)[0]
    print(f"  전체 갤러리에서 진짜 도너 1위 비율: 결합 {np.nanmean(rk_f[q] <= 1):.3f}, ArcFace cos "
          f"{np.nanmean(rk_a[q] <= 1):.3f}, 순위 중앙값 결합 {np.nanmedian(rk_f[q]):.0f} / ArcFace {np.nanmedian(rk_a[q]):.0f}")

    # ArcFace 순위 (후보 쌍에 붙임)
    order = np.argsort(-np.nan_to_num(RA_Q[audit], nan=-np.inf), axis=1, kind="stable")
    arank = np.empty_like(order)
    np.put_along_axis(arank, order, np.broadcast_to(np.arange(1, J + 1), order.shape), 1)

    # ---- [2] 2단계
    def make_set(use_parts, ka=None, kp=None):
        ka = a.k_arc if ka is None else ka
        kp = (a.k_part if kp is None else kp) if use_parts else 0
        rr, jj, bb = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0, int)]
        if ka > 0:
            rr.append(np.repeat(np.arange(na), ka))
            jj.append(topA[:, :ka].ravel())
            bb.append(np.full(na * ka, 1))
        if kp > 0:
            for i, p in enumerate(PARTS):
                rr.append(np.repeat(np.arange(na), kp))
                jj.append(topP[p][:, :kp].ravel())
                bb.append(np.full(na * kp, 2 ** (i + 1)))
        rr, jj, bb = np.concatenate(rr), np.concatenate(jj), np.concatenate(bb)
        key = rr.astype(np.int64) * J + jj
        u, inv = np.unique(key, return_inverse=True)
        bits = np.zeros(len(u), np.int64)
        np.bitwise_or.at(bits, inv, bb)
        return (u // J).astype(np.int64), (u % J).astype(np.int64), bits

    def eval_set(name, r, jj, bits):
        qq = audit[r]
        is_true = is_leak[qq] & (jd[qq] == jj)
        g = qbase[qq]
        Zp = np.stack([ZQ[p][qq, jj] for p in PARTS], 1).astype(np.float64)
        Pp = np.stack([PQ[p][qq, jj] for p in PARTS], 1).astype(np.float64)
        Z0 = np.stack([ZB[p][g, jj] for p in PARTS], 1).astype(np.float64)
        P0 = np.stack([PB[p][g, jj] for p in PARTS], 1).astype(np.float64)
        zA = ZQ["arc"][qq, jj].astype(np.float64)
        pA = PQ["arc"][qq, jj].astype(np.float64)
        zPs = (np.nanmax(Zp, 1) - mu_mx) / sd_mx
        fz = zA + zPs
        frk = rank01(zA) + rank01(zPs)
        ar = arank[r, jj]
        loc = lambda P, Z: np.argmax(np.nan_to_num(P, nan=-1) + 1e-8 * np.nan_to_num(Z, nan=0), 1)  # noqa: E731
        best, best0 = loc(Pp, Zp), loc(P0, Z0)
        bestz = np.argmax(np.nan_to_num(Zp, nan=-np.inf), 1)
        pi = pidx_all[qq]
        Pmax = np.nanmax(Pp, 1)
        ties = (np.nan_to_num(Pp, nan=-1) == Pmax[:, None]).sum(1) > 1
        nimg = np.bincount(r, minlength=na)

        print("\n" + "-" * 78)
        print(f"  후보 집합 [{name}]  후보 쌍 {len(qq)}개 (이미지당 평균 {nimg.mean():.1f}), "
              f"진짜 도너 쌍 {is_true.sum()}개 (leak 이미지 {is_leak[audit].sum()}장 중)")
        if name == "union":
            src_true = [int(((bits[is_true] & (2 ** i)) > 0).sum()) for i in range(5)]
            only_parts = int((is_true & ((bits & 1) == 0)).sum())
            print("  진짜 도너 쌍을 찾은 쪽: " + ", ".join(f"{s} {c}" for s, c in zip(SRC_NAMES, src_true)) +
                  f"  (ArcFace 밖에서 부위만으로 찾은 쌍 {only_parts}개)")
        print(f"  후보 쌍에서 P_arc >= 0.999 비율 {np.nanmean(pA >= 0.999):.3f} (백분위 포화 확인), "
              f"진짜 쌍에서 P 최고 부위가 동점인 비율 {ties[is_true].mean() if is_true.any() else np.nan:.3f}")

        # 국소화
        print(f"\n  찾은 도너 쌍의 국소화 (P 최고 부위, 동점은 z 로; 우연 0.25)  /  끝까지 = 찾고 부위도 맞춘 leak 이미지 비율")
        print(f"  {'part':9s}{'n':>5s}{'교체 후 [95% CI]':>24s}{'교체 전':>9s}{'z기준':>8s}{'끝까지':>9s}")
        for p in PARTS + ["all"]:
            m = is_true & ((part[qq] == p) if p != "all" else True)
            nleak = int((is_leak[audit] & ((part[audit] == p) if p != "all" else True)).sum())
            if not m.any():
                print(f"  {p:9s}{0:5d}")
                continue
            c = mean_ci(best[m] == pi[m], g[m], boots)
            a0, az = (best0[m] == pi[m]).mean(), (bestz[m] == pi[m]).mean()
            e2e = (best[m] == pi[m]).sum() / max(nleak, 1)
            print(f"  {p:9s}{m.sum():5d}{fci(c):>24s}{f3(a0):>9s}{f3(az):>8s}{f3(e2e):>9s}")
            summary.append(dict(section="2_loc", set=name, part=p, n=int(m.sum()), acc=c[0], acc_lo=c[1],
                                acc_hi=c[2], acc_before=a0, acc_z=az, e2e=e2e))

        # 이미지별 1위
        def top1(s):
            s = np.nan_to_num(s, nan=-np.inf)
            mx = np.full(na, -np.inf)
            np.maximum.at(mx, r, s)
            return s >= mx[r]
        t_arc, t_pm, t_fz = top1(-ar.astype(np.float64)), top1(zPs), top1(fz)
        print(f"\n  이미지별 후보 안에서 진짜 도너가 1위인 비율 (진짜 도너가 후보에 있는 leak 이미지 기준)")
        print(f"  {'part':9s}{'n':>5s}{'ArcFace 순위':>14s}{'부위max z':>11s}{'결합 z':>9s}")
        for p in PARTS + ["all"]:
            m = is_true & ((part[qq] == p) if p != "all" else True)
            if not m.any():
                continue
            vals = [t_arc[m].mean(), t_pm[m].mean(), t_fz[m].mean()]
            print(f"  {p:9s}{m.sum():5d}{f3(vals[0]):>14s}{f3(vals[1]):>11s}{f3(vals[2]):>9s}")
            summary.append(dict(section="2_top1", set=name, part=p, n=int(m.sum()), top1_arc=vals[0],
                                top1_part=vals[1], top1_fused=vals[2]))

        # AUC
        print(f"\n  후보 쌍 중 진짜 도너 쌍 구분 AUC (음성 = 나머지 후보 쌍) [95% CI]")
        print(f"  {'part':9s}{'ArcFace z':>22s}{'부위max z':>22s}{'결합 z':>22s}{'해당부위':>9s}{'결합순위':>9s}{'P_arc':>8s}")
        for p in PARTS + ["all"]:
            mp = (part[qq] == p) if p != "all" else np.ones(len(qq), bool)
            if not (mp & is_true).any():
                continue
            pos = is_true[mp]
            cA = auc_ci(zA[mp], pos, g[mp], boots)
            cP = auc_ci(zPs[mp], pos, g[mp], boots)
            cF = auc_ci(fz[mp], pos, g[mp], boots)
            own = WAuc(Zp[mp, PARTS.index(p)], pos, g[mp])() if p != "all" else np.nan
            rk_ = WAuc(frk[mp], pos, g[mp])()
            pa_ = WAuc(pA[mp], pos, g[mp])()
            print(f"  {p:9s}{fci(cA):>22s}{fci(cP):>22s}{fci(cF):>22s}{f3(own):>9s}{f3(rk_):>9s}{f3(pa_):>8s}")
            summary.append(dict(section="2_auc", set=name, part=p, n=int(pos.sum()),
                                auc_arc=cA[0], auc_arc_lo=cA[1], auc_arc_hi=cA[2],
                                auc_part=cP[0], auc_part_lo=cP[1], auc_part_hi=cP[2],
                                auc_fused=cF[0], auc_fused_lo=cF[1], auc_fused_hi=cF[2],
                                auc_part_p=own, auc_fused_rank=rk_, auc_arc_p=pa_))
        return dict(qq=qq, jj=jj, bits=bits, is_true=is_true, ar=ar, zA=zA, pA=pA, Zp=Zp, Pp=Pp, Z0=Z0,
                    zPs=zPs, fz=fz, best=best)

    print("\n" + "=" * 78)
    print(f"[2] 2단계: 감사 이미지(leak+holdout {na}장)의 후보 쌍에서 부위 진단")
    print(f"    arc = ArcFace 상위 {a.k_arc}명 (54 와 같음), union = ArcFace 상위 {a.k_arc} ∪ 부위별 상위 {a.k_part}")
    print(f"    결합 z = z_arc + (max_p z_p 를 귀무 max 분포로 표준화), 귀무 max 평균 {mu_mx:.3f}, 표준편차 {sd_mx:.3f}")
    # ---- [1b] 후보 배분 격자: 총 후보 수를 비슷하게 두고 ArcFace : 부위 비율만 바꿈
    if grid:
        print("\n" + "=" * 78)
        print("[1b] 후보 배분 격자 (k_arc:k_part). 재현율 = 도너가 후보에 든 leak 이미지 비율, "
              "끝까지 = 찾고 부위도 맞춘 비율")
        print(f"  {'k_arc:k_part':>13s}{'후보수':>8s}{'재현율':>8s}{'끝까지':>8s}   "
              + " ".join(f"{p[:4]:>11s}" for p in PARTS) + "   (부위별 재현율/끝까지)")
        nleak_p = {p: int((is_leak[audit] & (part[audit] == p)).sum()) for p in PARTS}
        nleak = int(is_leak[audit].sum())
        for ka, kp in grid:
            r_, j_, _ = make_set(kp > 0, ka, kp)
            qq_ = audit[r_]
            tr = is_leak[qq_] & (jd[qq_] == j_)
            q_t, j_t = qq_[tr], j_[tr]
            Pt = np.stack([PQ[p][q_t, j_t] for p in PARTS], 1).astype(np.float64)
            Zt = np.stack([ZQ[p][q_t, j_t] for p in PARTS], 1).astype(np.float64)
            ok_loc = np.argmax(np.nan_to_num(Pt, nan=-1) + 1e-8 * np.nan_to_num(Zt, nan=0), 1) == pidx_all[q_t]
            size = len(r_) / na
            cells = []
            for p in PARTS:
                mp = part[q_t] == p
                cells.append(f"{mp.sum() / max(nleak_p[p], 1):.3f}/{(ok_loc & mp).sum() / max(nleak_p[p], 1):.3f}")
            rec, e2e = tr.sum() / max(nleak, 1), ok_loc.sum() / max(nleak, 1)
            print(f"  {f'{ka}:{kp}':>13s}{size:8.1f}{rec:8.3f}{e2e:8.3f}   " + " ".join(f"{c:>11s}" for c in cells))
            summary.append(dict(section="1b_grid", k_arc=ka, k_part=kp, size=size, recall=rec, e2e=e2e,
                                **{f"recall_{p}": float(c.split("/")[0]) for p, c in zip(PARTS, cells)},
                                **{f"e2e_{p}": float(c.split("/")[1]) for p, c in zip(PARTS, cells)}))

    eval_set("arc", *make_set(False))
    U = eval_set("union", *make_set(True))
    topF = topk_idx(FZ[audit], a.k_fused)
    rF = np.repeat(np.arange(na), a.k_fused)
    print(f"\n  (fused = 결합 z 전체 정렬 상위 {a.k_fused}명, [1c] 참고)")
    eval_set("fused", rF, topF.ravel(), np.zeros(len(rF), np.int64))

    # ---- 저장
    if not a.no_cand_csv:
        with open(a.out_prefix + "_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["swap_id", "part", "kind", "donor_id", "cand_id", "src", "arc_rank", "is_true",
                        "z_arc", "P_arc"] + [f"z_{b}" for b in PARTS] + [f"P_{b}" for b in PARTS] +
                       [f"z0_{b}" for b in PARTS] + ["z_partmax", "z_fused", "best"])
            for i in range(len(U["qq"])):
                q, j = U["qq"][i], U["jj"][i]
                src = "+".join(s for k, s in enumerate(SRC_NAMES) if U["bits"][i] & (2 ** k))
                w.writerow([sid[q], part[q], kind[q], donor[q], ids[j], src, int(U["ar"][i]), int(U["is_true"][i]),
                            f"{U['zA'][i]:.3f}", f"{U['pA'][i]:.4f}"] + [f"{x:.3f}" for x in U["Zp"][i]] +
                           [f"{x:.4f}" for x in U["Pp"][i]] + [f"{x:.3f}" for x in U["Z0"][i]] +
                           [f"{U['zPs'][i]:.3f}", f"{U['fz'][i]:.3f}", PARTS[U["best"][i]]])
    keys = []
    for d in summary:
        keys += [k for k in d if k not in keys]
    with open(a.out_prefix + "_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for d in summary:
            w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()})
    print(f"\n저장: " + ("" if a.no_cand_csv else f"{a.out_prefix}_candidates.csv, ") +
          f"{a.out_prefix}_summary.csv  (경과 {(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
