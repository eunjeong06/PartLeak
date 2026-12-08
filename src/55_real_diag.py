"""
Audit of the 1,000 real synthetic images (no ground truth) with the two-stage pipeline of 54_pipeline_v2.

  Stage 1: ArcFace top-k_arc U per-part top-k_part, or (--stage1 fused) top-k_fused by the fused score
  Stage 2: part z_p, percentiles P_p, ArcFace z_arc, fused z; risky part = highest P (ties by z)
  Normalisation cohort: the 1,000 synthetic images themselves (own fold excluded, fold = crc32(name))
  Null: holdout + self transplant images of the benchmark
        image-level risk: the null images get the same candidate search, and the maximum fused z per image
        is compared with the null maxima (P_img), which corrects for searching many candidates per image
  [7] extra null from photographs of held-out subjects (--n-hphoto), stratified by approximate yaw

Console: domain check, image-level exceedance at 95%/99%, risky pairs, hub subjects (recurring in the
null), part distribution, pose analysis, probes of original photographs.
Outputs: <prefix>_pairs.csv, <prefix>_images.csv, <prefix>_summary.csv, optional case sheets
(<prefix>_sheets/, they show real people: do not publish).

Example (paper, real-data audit):
  python 55_real_diag.py --swap-manifest <SWAP_ROOT>/manifest.csv --holdout protocol/holdout_ids.txt \
      --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> --k-arc 20 --k-part 8 --sheets 0 --stage1 fused \
      --blocks "eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour" \
      --out-prefix real6
"""

import argparse
import csv
import importlib.util
import os
import sys
import time
import zlib
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("diag2", os.path.join(HERE, "53_diag_v2.py"))
D = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D)

PARTS = D.PARTS
DEFAULT_BLOCKS = "eyes=mpF_eyes,nose=decaP_nose,mouth=mpF_mouth,contour=mpF_contour"
SRC_NAMES = ["arc"] + PARTS


def zcal(MQ, MB, null_rows, foldQ, foldB, K, n_null, rng):
    ZQ, ZB = np.empty_like(MQ), np.empty_like(MB)
    for f in range(K):
        nv = D.sub(MQ[null_rows & (foldQ != f)], n_null, rng)
        nv = nv[np.isfinite(nv)]
        mu, sd = float(nv.mean()), float(nv.std()) + 1e-6
        ZQ[foldQ == f] = (MQ[foldQ == f] - mu) / sd
        ZB[foldB == f] = (MB[foldB == f] - mu) / sd
    return ZQ, ZB


def topk_idx(S, k):
    S = np.nan_to_num(S, nan=-np.inf)
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    o = np.argsort(-np.take_along_axis(S, idx, 1), axis=1, kind="stable")
    return np.take_along_axis(idx, o, 1)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def pct_vs(x, fold_x, null_v, fold_n, K):
    """x 의 각 값이 다른 fold 귀무 값 분포에서 몇 % 인지."""
    out = np.full(len(x), np.nan)
    for f in range(K):
        nv = np.sort(null_v[(fold_n != f) & np.isfinite(null_v)])
        m = (fold_x == f) & np.isfinite(x)
        if len(nv):
            out[m] = np.searchsorted(nv, x[m], "right") / len(nv)
    return out


def imread(path):
    import cv2
    try:
        buf = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf.size else None
    except Exception:
        return None


def crop_face(img, lm):
    """MediaPipe 랜드마크(478x3)로 얼굴 영역 자르기. 좌표가 0~1 이면 정규화 좌표로 봄. 실패하면 원본 그대로."""
    if img is None or lm is None or not np.isfinite(lm).all():
        return img
    h, w = img.shape[:2]
    P = lm.reshape(-1, 3)[:, :2].astype(np.float64)
    if P.min() < -0.05:      # 중심 정렬·정규화된 좌표 (이미지 좌표가 아님) -> 자르지 않음
        return img
    if P.max() <= 1.5:
        P = P * [w, h]
    x0, y0 = P.min(0)
    x1, y1 = P.max(0)
    if x1 - x0 < 8 or y1 - y0 < 8 or x1 < 0 or y1 < 0 or x0 > w or y0 > h:
        return img
    cx, cy, s = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 0.75
    a, b = int(max(cx - s, 0)), int(max(cy - s, 0))
    c, d = int(min(cx + s, w)), int(min(cy + s, h))
    return img[b:d, a:c] if d > b and c > a else img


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
    ap.add_argument("--arc", default="arcface")
    ap.add_argument("--variant", default="snorm", choices=D.VARIANTS)
    ap.add_argument("--arc-rank", default="cos", choices=["cos", "snorm"])
    ap.add_argument("--pca", type=int, default=64)
    ap.add_argument("--app-pca", type=int, default=128, help="외관 특징(arcP_*) 부위 공간 PCA 차원")
    ap.add_argument("--shrink", type=float, default=0.1)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--k-arc", type=int, default=10)
    ap.add_argument("--k-part", type=int, default=10)
    ap.add_argument("--stage1", default="union", choices=["union", "fused"],
                    help="1단계 후보: union = ArcFace 상위 k_arc ∪ 부위별 상위 k_part, "
                         "fused = 갤러리 전원을 결합 z 로 정렬한 상위 k_fused (54_pipeline_v2 [1c])")
    ap.add_argument("--k-fused", type=int, default=48)
    ap.add_argument("--img-null", default="self", choices=["self", "both"], help="이미지 단위 위험의 주 귀무")
    ap.add_argument("--flag", type=float, default=0.95, help="위험 쌍 기준: 이미지 단위 P_img 이 값 초과")
    ap.add_argument("--n-null", type=int, default=500000)
    ap.add_argument("--n-mx", type=int, default=300000)
    ap.add_argument("--n-probe", type=int, default=1000,
                    help="[6] 얼굴 전체 재현 검출력: 원본 사진을 합성 이미지 자리에 넣어 볼 인물 수 (0 = 하지 않음)")
    ap.add_argument("--n-hphoto", type=int, default=2000,
                    help="[7] holdout 인물 원본 사진 귀무: 쓸 최대 장수 (ArcFace 특징이 있는 사진, 0 = 하지 않음)")
    ap.add_argument("--pose-q", type=float, default=0.95,
                    help="[7] 정면 기준: 정면 합성(partswap 베이스) |yaw 근사값| 의 이 분위수 이하 = 정면")
    ap.add_argument("--hub", type=int, default=4, help="귀무 위험 쌍에 이 횟수 이상 나온 인물 = 허브 의심")
    ap.add_argument("--top", type=int, default=30, help="콘솔에 출력할 위험 상위 쌍 수")
    ap.add_argument("--sheets", type=int, default=40, help="사례 시트에 넣을 위험 상위 쌍 수 (0 = 만들지 않음)")
    ap.add_argument("--orig-root", default="", help="원본 이미지 루트 (사례 시트용)")
    ap.add_argument("--synth-root", default="", help="합성 이미지 루트 (사례 시트용, manifest synth relpath 기준)")
    ap.add_argument("--lm", default="mediapipe", help="사례 시트 얼굴 자르기에 쓸 랜드마크 npz 이름")
    ap.add_argument("--out-prefix", default="real")
    a = ap.parse_args()
    t0 = time.time()
    rng = np.random.default_rng(0)
    K = a.folds

    # ---- 데이터
    holdout = D.read_ids(a.holdout)
    key2id, id2key, id2rank = {}, {}, {}
    hold_key2id = {}
    skeys, srel = [], []
    with open(a.gallery_manifest, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == "orig" and D.norm_id(r["id"]) not in holdout:
                pid = D.norm_id(r["id"])
                key2id[r["key"]] = pid
                rk = int(r["rank"] or 0)
                if pid not in id2rank or rk < id2rank[pid]:
                    id2rank[pid], id2key[pid] = rk, (r["key"], r["relpath"])
            elif r["dataset"] == "orig":
                hold_key2id[r["key"]] = D.norm_id(r["id"])
            elif r["dataset"] == "synth":
                skeys.append(r["key"])
                srel.append(r["relpath"])
    stem = np.array([os.path.splitext(os.path.basename(p))[0] for p in srel])
    ns = len(skeys)
    with open(a.swap_manifest, newline="", encoding="utf-8-sig") as f:
        swaps = list(csv.DictReader(f))   # leak 도 읽음: 귀무에는 쓰지 않고 [5] 검출력 점검에만 씀
    nkeys = [f"synth/images/{r['swap_id']}.png" for r in swaps]
    nkind = np.array([r["kind"] for r in swaps])
    npart = np.array([r["part"] for r in swaps])
    ndonor = np.array([D.norm_id(r["donor_id"]) if r["kind"] != "self" else "" for r in swaps])
    is_nl = nkind != "leak"
    nbase = np.array([r["base_id"] for r in swaps])
    ubases = sorted(set(nbase))
    # [6] 원본 사진 probe: 인물당 1장 (ArcFace 원본 사진이 2장 이상인 인물). 템플릿은 그 사진을 뺀 나머지로 (leave-one-out)
    pkeys, pids = [], []
    if a.n_probe > 0:
        ga, _ = D.load_npz(os.path.join(a.feat_gallery, a.arc + ".npz"))
        byp = {}
        for k in ga:
            if k in key2id:
                byp.setdefault(key2id[k], []).append(k)
        cand = sorted(p for p, v in byp.items() if len(v) >= 2)
        prng = np.random.default_rng(7)
        for p in prng.permutation(cand)[:a.n_probe]:
            pkeys.append(byp[p][prng.integers(len(byp[p]))])
            pids.append(p)
    npb = len(pkeys)
    # [7] holdout 인물 원본 사진 (갤러리에 없음 = 신원 유출 없음). ArcFace 특징이 있는 사진만
    hkeys, hids = [], []
    if a.n_hphoto > 0:
        ga, _ = D.load_npz(os.path.join(a.feat_gallery, a.arc + ".npz"))
        hk = sorted(k for k in ga if k in hold_key2id)
        if len(hk) > a.n_hphoto:
            hk = sorted(np.random.default_rng(11).choice(hk, a.n_hphoto, replace=False).tolist())
        hkeys, hids = hk, [hold_key2id[k] for k in hk]
    nh = len(hkeys)
    nkind = np.concatenate([nkind, np.full(npb, "probe")])
    npart = np.concatenate([npart, np.full(npb, "")])
    ndonor = np.concatenate([ndonor, np.array(pids, dtype=ndonor.dtype if npb else str)]) if npb else ndonor
    is_nl = np.concatenate([is_nl, np.zeros(npb, bool)])
    if nh:   # 귀무 쌍 z/P 보정(is_nl)에는 넣지 않음 -> [0]~[6] 결과는 그대로
        nkind = np.concatenate([nkind, np.full(nh, "hphoto")])
        npart = np.concatenate([npart, np.full(nh, "")])
        ndonor = np.concatenate([ndonor, np.full(nh, "", dtype=ndonor.dtype)])
        is_nl = np.concatenate([is_nl, np.zeros(nh, bool)])
    nn = len(nkeys) + npb + nh
    foldS = np.array([zlib.crc32(s.encode()) % K for s in stem])
    # fold: partswap = 베이스, probe = 사진 key, holdout 사진 = 인물 (같은 사람 사진은 같은 fold)
    foldN = np.array([zlib.crc32(b.encode()) % K for b in list(nbase) + pkeys + ["HOLD" + h for h in hids]])
    frontal = np.isin(stem, ubases)
    print(f"합성 {ns}장 (partswap 베이스로 쓴 정면 {frontal.sum()}장), 귀무 {is_nl.sum()}장 "
          f"(holdout {(nkind == 'holdout').sum()}, self {(nkind == 'self').sum()}), 검출력 점검용 leak "
          f"{(nkind == 'leak').sum()}장, 원본 사진 probe {npb}장, holdout 인물 {len(holdout)}명 제외")
    if nh:
        print(f"[7] holdout 인물 원본 사진 귀무 {nh}장 (인물 {len(set(hids))}명)")

    # ---- 블록별 점수
    ids = None
    ZS, PS, ZN, PN = {}, {}, {}, {}
    COS = {}
    dom = {}
    def one(bname, fname):
        nonlocal ids
        app = bname != "arc" and fname.startswith(D.APP_PREFIX)
        gi, GX = D.load_npz(os.path.join(a.feat_gallery, fname + ".npz"))
        si, SX = D.load_npz(os.path.join(a.feat_swap, fname + ".npz"))
        gk = [k for k in gi if k in key2id]
        X = GX[[gi[k] for k in gk]]
        y = np.array([key2id[k] for k in gk])
        if ids is None:
            ids = sorted(set(y))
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
            Tsum = T.copy()
            T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
            bad = np.isin(np.array(ids), missing)
            emb = lambda Z: Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-12)  # noqa: E731
            dim = E.shape[1]
        else:
            if sorted(set(y)) != ids:
                sys.exit(f"[오류] {bname} 갤러리 인물 목록이 다름")
            if app:
                X = D.l2(X)
            sp = D.PartSpace(X, y, a.app_pca if app else a.pca, a.shrink)
            Eg = sp.emb(X)
            T = D.templates(Eg, y, ids)
            col = {p: i for i, p in enumerate(ids)}
            Tsum = np.zeros_like(T)
            np.add.at(Tsum, np.array([col[v] for v in y]), Eg)
            bad = np.zeros(len(ids), bool)
            emb, dim = ((lambda Z: sp.emb(D.l2(Z))) if app else sp.emb), sp.k

        def emb_of(keys, idx, M):
            ok = np.array([k in idx for k in keys])
            E_ = np.full((len(keys), dim), np.nan)
            if ok.any():
                E_[ok] = emb(M[[idx[k] for k, o in zip(keys, ok) if o]])
            return E_, ok

        ES, okS = emb_of(skeys, gi, GX)
        EN, okN = emb_of(nkeys, si, SX)
        if (~okS).sum() or (~okN).sum():
            print(f"  [누락] {bname}: 합성 {(~okS).sum()}장, 귀무 {(~okN).sum()}장 (점수 nan)")
        # 도메인 점검: 같은 얼굴 batch 특징 vs partswap 베이스(512 크롭) 특징
        EBs, okBs = emb_of([f"synth/bases/{s}.png" for s in stem], si, SX)
        m = okS & okBs
        if m.sum() > 10:
            same = np.sum(ES[m] * EBs[m], 1)
            perm = rng.permutation(np.where(m)[0])
            diff = np.sum(ES[m] * EBs[perm], 1)
            dom[bname] = (int(m.sum()), float(np.median(same)), float(np.median(diff)))

        CS = (np.nan_to_num(ES) @ T.T).astype(np.float32)
        CN = (np.nan_to_num(EN) @ T.T).astype(np.float32)
        if npb:
            EP, okP = emb_of(pkeys, gi, GX)
            CP = (np.nan_to_num(EP) @ T.T).astype(np.float32)
            for i in np.where(okP)[0]:      # 자기 인물 템플릿은 이 사진을 뺀 나머지로
                j = col[pids[i]]
                v = Tsum[j] - EP[i]
                nv = np.linalg.norm(v)
                CP[i, j] = EP[i] @ v / nv if nv > 1e-6 else np.nan
            CN = np.vstack([CN, CP])
            okN = np.concatenate([okN, okP])
        if nh:
            EH, okH = emb_of(hkeys, gi, GX)
            CN = np.vstack([CN, (np.nan_to_num(EH) @ T.T).astype(np.float32)])
            okN = np.concatenate([okN, okH])
        CSs = np.where(okS[:, None], CS, np.nanmean(np.where(okS[:, None], CS, np.nan), 0))
        MN, MS = D.score_mats(CN, CSs, foldN, foldS, K)[a.variant]
        for M_, ok_ in ((MN, okN), (MS, okS), (CN, okN), (CS, okS)):
            M_[~ok_] = np.nan
            M_[:, bad] = np.nan
        return MN, MS, CS, CN

    for bname, fname in D.parse_blocks(a.blocks) + [("arc", a.arc)]:
        comps = fname.split("+") if bname != "arc" else [fname]
        if len(comps) == 1:
            MN, MS, CS, CN = one(bname, fname)
        else:   # 모양+외관 결합: 성분마다 귀무 표준화 z 를 구해 더함 (53 block_mats 와 같은 방식)
            MN = MS = None
            for c in comps:
                mn, ms, _, _ = one(f"{bname}:{c}", c)
                zn, zs = zcal(mn, ms, is_nl, foldN, foldS, K, a.n_null, rng)
                MN = zn if MN is None else MN + zn
                MS = zs if MS is None else MS + zs
                del mn, ms

        allnull = is_nl
        PN[bname], PS[bname] = D.calibrate(MN, MS, allnull, foldN, foldS, K, a.n_null, rng)
        ZN[bname], ZS[bname] = zcal(MN, MS, allnull, foldN, foldS, K, a.n_null, rng)
        if bname == "arc":
            COS = dict(S=CS, N=CN)
        del MN, MS
        print(f"  {bname:8s} ({fname}) 완료, 경과 {(time.time() - t0) / 60:.1f}분")

    J = len(ids)
    summary = []
    print("\n" + "=" * 78)
    print("[0] 도메인 점검: 같은 얼굴의 batch 특징(원본 크기) vs partswap 베이스 특징(512 크롭) 코사인 중앙값")
    print("    (같은 얼굴이 다른 얼굴보다 확실히 높아야 귀무(partswap)와 실제 합성 이미지를 같은 척도로 볼 수 있음)")
    for b, (n_, s_, d_) in dom.items():
        print(f"  {b:8s} n={n_:4d}  같은 얼굴 {s_:.3f}  다른 얼굴 {d_:.3f}")
        summary.append(dict(section="0_domain", part=b, n=n_, cos_same=s_, cos_diff=d_))

    # ---- 후보 + 쌍 점수 (합성, 귀무 똑같이)
    nr = np.where(np.isfinite(ZN[PARTS[0]][:, 0]) & is_nl)[0]
    rs, cs = rng.choice(nr, a.n_mx), rng.integers(0, J, a.n_mx)
    zmx = np.nanmax(np.stack([ZN[p][rs, cs] for p in PARTS], 1), 1)
    mu_mx, sd_mx = float(np.nanmean(zmx)), float(np.nanstd(zmx)) + 1e-6

    def candidates(which):
        Z, P = (ZS, PS) if which == "S" else (ZN, PN)
        RA = COS[which] if a.arc_rank == "cos" else Z["arc"]
        n_ = RA.shape[0]
        order = np.argsort(-np.nan_to_num(RA, nan=-np.inf), axis=1, kind="stable")
        arank = np.empty_like(order)
        np.put_along_axis(arank, order, np.broadcast_to(np.arange(1, J + 1), order.shape), 1)
        rr, jj, bb = [np.zeros(0, int)], [np.zeros(0, int)], [np.zeros(0, int)]
        if a.stage1 == "fused":
            FZ = Z["arc"].astype(np.float64) + (np.nanmax(np.stack([Z[p] for p in PARTS], 0), 0) - mu_mx) / sd_mx
            rr.append(np.repeat(np.arange(n_), a.k_fused))
            jj.append(topk_idx(FZ, a.k_fused).ravel())
            bb.append(np.zeros(n_ * a.k_fused, int))
            del FZ
        elif a.k_arc > 0:
            rr.append(np.repeat(np.arange(n_), a.k_arc))
            jj.append(order[:, :a.k_arc].ravel())
            bb.append(np.full(n_ * a.k_arc, 1))
        if a.k_part > 0 and a.stage1 == "union":
            for i, p in enumerate(PARTS):
                rr.append(np.repeat(np.arange(n_), a.k_part))
                jj.append(topk_idx(Z[p], a.k_part).ravel())
                bb.append(np.full(n_ * a.k_part, 2 ** (i + 1)))
        rr, jj, bb = np.concatenate(rr), np.concatenate(jj), np.concatenate(bb)
        u, inv = np.unique(rr.astype(np.int64) * J + jj, return_inverse=True)
        bits = np.zeros(len(u), np.int64)
        np.bitwise_or.at(bits, inv, bb)
        r, j = (u // J).astype(np.int64), (u % J).astype(np.int64)
        Zp = np.stack([Z[p][r, j] for p in PARTS], 1).astype(np.float64)
        Pp = np.stack([P[p][r, j] for p in PARTS], 1).astype(np.float64)
        zA = Z["arc"][r, j].astype(np.float64)
        zPs = (np.nanmax(Zp, 1) - mu_mx) / sd_mx
        fz = zA + zPs
        best = np.argmax(np.nan_to_num(Pp, nan=-1) + 1e-8 * np.nan_to_num(Zp, nan=0), 1)
        # 이미지 안 최대값 (결합, 부위별)
        imax = {}
        for name, s in [("fused", fz)] + [(p, Zp[:, i]) for i, p in enumerate(PARTS)] + [("arc", zA)]:
            mx = np.full(n_, -np.inf)
            np.maximum.at(mx, r, np.nan_to_num(s, nan=-np.inf))
            mx[~np.isfinite(mx)] = np.nan
            imax[name] = mx
        return dict(r=r, j=j, bits=bits, Zp=Zp, Pp=Pp, zA=zA, pA=P["arc"][r, j].astype(np.float64),
                    zPs=zPs, fz=fz, best=best, ar=arank[r, j], imax=imax)

    CSd, CNd = candidates("S"), candidates("N")
    print(f"\n  후보 쌍: 합성 {len(CSd['r'])}개 (이미지당 {len(CSd['r']) / ns:.1f}), "
          f"partswap {len(CNd['r'])}개 (이미지당 {len(CNd['r']) / nn:.1f})")

    nulls = {"self": nkind == "self", "both": is_nl}
    if nh:
        nulls["hphoto"] = nkind == "hphoto"
    PIMG = {}
    for nm, msk in nulls.items():
        PIMG[nm] = {k: pct_vs(CSd["imax"][k], foldS, np.where(msk, CNd["imax"][k], np.nan), foldN, K)
                    for k in ["fused", "arc"] + PARTS}

    # ---- [1] 이미지 단위 위험
    print("\n" + "=" * 78)
    print("[1] 이미지 단위 위험: 귀무 이미지의 '이미지 안 최대 점수' 분포에서 95%/99% 를 넘는 합성 이미지 비율")
    print("    유출이 없으면 기대값 0.05 / 0.01. 괄호 = 95% Wilson CI")
    groups = [("전체", np.ones(ns, bool)), ("정면", frontal), ("비정면", ~frontal)]
    for nm in ["self", "both"]:
        tag = "주 귀무" if nm == a.img_null else "참고"
        print(f"\n  귀무 = {'self' if nm == 'self' else 'holdout+self'} ({tag})")
        print(f"  {'점수':9s}" + "".join(f"{g + ' >95%':>26s}{'>99%':>8s}" for g, _ in groups))
        for k in ["fused", "arc"] + PARTS:
            cells = ""
            for gname, gm in groups:
                v = PIMG[nm][k][gm]
                v = v[np.isfinite(v)]
                k95, k99 = int((v > 0.95).sum()), int((v > 0.99).sum())
                lo, hi = wilson(k95, len(v))
                cells += f"{f'{k95 / max(len(v), 1):.3f} [{lo:.3f},{hi:.3f}] n={len(v)}':>26s}{k99 / max(len(v), 1):8.3f}"
                summary.append(dict(section="1_image", null=nm, score=k, group=gname, n=len(v),
                                    over95=k95 / max(len(v), 1), over95_lo=lo, over95_hi=hi, over99=k99 / max(len(v), 1)))
            print(f"  {k:9s}" + cells)
    print("  (fused = 결합 z, arc = ArcFace 단독, 부위 = 그 부위 z 하나만)")

    # ---- 쌍 위험: 쌍의 결합 z 를 귀무 이미지 최대값 분포와 비교
    main_null = nulls[a.img_null]
    pair_p = pct_vs(CSd["fz"], foldS[CSd["r"]], np.where(main_null, CNd["imax"]["fused"], np.nan), foldN, K)
    flag = pair_p > a.flag
    # 귀무 쪽도 같은 기준 (귀무 이미지끼리 다른 fold 기준) -> 허브 비교용
    pair_pN = pct_vs(CNd["fz"], foldN[CNd["r"]], np.where(main_null, CNd["imax"]["fused"], np.nan), foldN, K)
    flagN = (pair_pN > a.flag) & main_null[CNd["r"]]
    cntN = Counter(CNd["j"][flagN].tolist())
    nrep = np.array([cntN.get(j, 0) for j in CSd["j"]])
    is_hub = nrep >= a.hub

    # ---- [2] 위험 상위 쌍
    print("\n" + "=" * 78)
    print(f"[2] 위험 쌍: 쌍의 결합 z 가 귀무({a.img_null}) 이미지 최대값 분포의 {a.flag:.0%} 초과 -> {flag.sum()}쌍, "
          f"이미지 {len(set(CSd['r'][flag]))}장")
    order = np.lexsort((-np.nan_to_num(CSd["fz"], nan=-np.inf), -np.nan_to_num(pair_p, nan=-1)))
    print(f"  {'image':12s}{'person':>8s}{'P_img':>8s}{'결합z':>8s}{'z_arc':>8s}{'Arc순위':>8s}{'위험부위':>9s}"
          f"{'z_eyes':>8s}{'z_nose':>8s}{'z_mouth':>8s}{'z_cont':>8s}{'귀무반복':>9s}  출처")
    for i in order[:a.top]:
        src = "+".join(s for k, s in enumerate(SRC_NAMES) if CSd["bits"][i] & (2 ** k))
        print(f"  {stem[CSd['r'][i]]:12s}{ids[CSd['j'][i]]:>8s}{pair_p[i]:8.3f}{CSd['fz'][i]:8.2f}{CSd['zA'][i]:8.2f}"
              f"{int(CSd['ar'][i]):8d}{PARTS[CSd['best'][i]]:>9s}" + "".join(f"{x:8.2f}" for x in CSd["Zp"][i]) + f"{nrep[i]:9d}"
              + ("*" if is_hub[i] else " ") + f" {src}")
    print(f"  (귀무반복 = 같은 인물이 귀무 위험 쌍에 나온 횟수, * = {a.hub}회 이상 = 허브 의심)")

    # ---- [3] 허브 점검
    print("\n" + "=" * 78)
    print("[3] 허브 점검: 위험 쌍에 여러 번 나오는 원본 인물 (여러 합성 이미지와 닮음 = 유출보다 '평균 얼굴' 가능성)")
    cntS = Counter(CSd["j"][flag].tolist())
    nflagN_img = len(set(CNd["r"][flagN]))
    scale = (len(set(CSd["r"][flag])) / max(nflagN_img, 1))
    print(f"  합성: 위험 쌍 {flag.sum()}, 인물 {len(cntS)}명, 최다 반복 {max(cntS.values()) if cntS else 0}회")
    print(f"  귀무: 위험 쌍 {flagN.sum()} (이미지 {nflagN_img}장), 인물 {len(cntN)}명, "
          f"최다 반복 {max(cntN.values()) if cntN else 0}회  (귀무 이미지 수 {main_null.sum()} vs 합성 {ns})")
    print(f"  {'person':>8s}{'합성 반복':>10s}{'귀무 반복':>10s}   위험 부위 분포")
    for j, c in cntS.most_common(10):
        m = flag & (CSd["j"] == j)
        bp = Counter(PARTS[b] for b in CSd["best"][m])
        print(f"  {ids[j]:>8s}{c:10d}{cntN.get(j, 0):10d}   " + ", ".join(f"{k} {v}" for k, v in bp.most_common()))
    print(f"  위험 쌍 중 허브 의심 인물(귀무 반복 {a.hub}회 이상) 쌍 {int((flag & is_hub).sum())}개 -> "
          f"제외하면 위험 쌍 {int((flag & ~is_hub).sum())}개, 이미지 {len(set(CSd['r'][flag & ~is_hub]))}장")
    summary.append(dict(section="3_hub", n=int(flag.sum()), persons=len(cntS), hub_pairs=int((flag & is_hub).sum()),
                        max_rep=max(cntS.values()) if cntS else 0,
                        null_n=int(flagN.sum()), null_max_rep=max(cntN.values()) if cntN else 0))

    # ---- [4] 위험 부위 분포
    print("\n" + "=" * 78)
    print("[4] 위험 쌍의 위험 부위 분포 (P 최고 부위) - 합성 vs 귀무 위험 쌍")
    bs = Counter(PARTS[b] for b in CSd["best"][flag])
    bn = Counter(PARTS[b] for b in CNd["best"][flagN])
    for p in PARTS:
        fs, fn_ = bs.get(p, 0) / max(flag.sum(), 1), bn.get(p, 0) / max(flagN.sum(), 1)
        print(f"  {p:9s} 합성 {bs.get(p, 0):5d} ({fs:.3f})   귀무 {bn.get(p, 0):5d} ({fn_:.3f})")
        summary.append(dict(section="4_part", part=p, n=bs.get(p, 0), share=fs, null_n=bn.get(p, 0), null_share=fn_))

    # ---- [5] 검출력: partswap leak 이미지를 실제 합성처럼 진단했을 때 위험으로 잡히는 비율
    print("\n" + "=" * 78)
    print(f"[5] 검출력 점검: partswap leak 이미지(정답 있음)를 같은 절차로 진단 (귀무 = {a.img_null}, 기준 {a.flag:.0%})")
    colid = {p: i for i, p in enumerate(ids)}
    jdN = np.array([colid.get(d, -1) for d in ndonor])
    rN = CNd["r"]
    top_fz = np.full(nn, -np.inf)
    np.maximum.at(top_fz, rN, np.nan_to_num(CNd["fz"], nan=-np.inf))
    is_top = np.nan_to_num(CNd["fz"], nan=-np.inf) >= top_fz[rN]
    hit_top = np.zeros(nn, bool)   # 이미지 1위 쌍이 진짜 도너(인물)
    loc_top = np.zeros(nn, bool)   # + 위험 부위도 맞음
    tt = is_top & (CNd["j"] == jdN[rN])
    hit_top[rN[tt]] = True
    loc_top[rN[tt & (np.array(PARTS)[CNd["best"]] == npart[rN])]] = True
    flag_true = np.zeros(nn, bool)  # 진짜 도너 쌍이 위험 쌍으로 잡힘
    flag_true[rN[(CNd["j"] == jdN[rN]) & (pair_pN > a.flag)]] = True
    nullv = {k: np.where(main_null, CNd["imax"][k], np.nan) for k in ["fused", "arc"] + PARTS}

    def img_rate(m, k="fused"):
        if not m.any():
            return np.nan
        return float(np.nanmean(pct_vs(CNd["imax"][k][m], foldN[m], nullv[k], foldN, K) > a.flag))

    isL = (nkind == "leak") & (jdN >= 0)
    isH = nkind == "holdout"
    pw = {}
    print(f"  {'part':9s}{'n':>6s}{'이미지위험 leak':>15s}{'holdout 대조':>13s}{'차이(흔적보정)':>15s}"
          f"{'진짜쌍 위험':>12s}{'1위=도너':>10s}{'+부위':>8s}")
    for p in PARTS + ["all"]:
        m = isL & ((npart == p) if p != "all" else True)
        mh = isH & ((npart == p) if p != "all" else True)
        rl, rh = img_rate(m), img_rate(mh)
        pw[p] = (rl, rh)
        vals = [rl, rh, rl - rh, flag_true[m].mean(), hit_top[m].mean(), loc_top[m].mean()]
        print(f"  {p:9s}{m.sum():6d}" + "".join(f"{v:>{w}.3f}" for v, w in zip(vals, [15, 13, 15, 12, 10, 8])))
        summary.append(dict(section="5_power", part=p, n=int(m.sum()), power_img=rl, holdout_img=rh, power_eff=rl - rh,
                            power_pair=vals[3], top1=vals[4], top1_loc=vals[5]))
    print("  (이미지위험 = 그 이미지의 최대 결합 z 가 귀무 기준 초과 (어느 인물 때문인지 무관)")
    print("   holdout 대조 = 갤러리에 없는 사람 부위를 붙인 이미지의 같은 비율 = '실제 부위를 붙인 흔적' 효과")
    print("   차이 = 흔적을 뺀, 도너 신원 때문에 늘어난 몫 / 진짜쌍 위험 = 진짜 도너 쌍 자체가 초과)")

    def bound(tag, k, eff, groups_):
        base_rate = 1 - a.flag
        for gname, gm in groups_:
            v = PIMG[a.img_null][k][gm]
            v = v[np.isfinite(v)]
            k95 = int((v > a.flag).sum())
            lo, hi = wilson(k95, len(v))
            if np.isfinite(eff) and eff > 0.01:
                ub = min(max(hi - base_rate, 0) / eff, 1.0)
                print(f"  {tag} / {k} / {gname} {len(v)}장: 관측 {k95 / len(v):.3f} [{lo:.3f}, {hi:.3f}], 기대 {base_rate:.3f},"
                      f" 검출력(기대 초과분) {eff:.3f} -> 유출 이미지 비율 상한(95%) {ub:.3f}")
            else:
                ub = np.nan
                print(f"  {tag} / {k} / {gname} {len(v)}장: 관측 {k95 / len(v):.3f} [{lo:.3f}, {hi:.3f}] "
                      f"-> 검출력(기대 초과분 {eff:.3f})이 너무 낮아 상한 계산 불가")
            summary.append(dict(section="bound", tag=tag, score=k, group=gname, n=len(v), over95=k95 / max(len(v), 1),
                                over95_hi=hi, power_eff=eff, bound=ub))

    print("\n  유출 이미지 비율 상한: 관측 초과율 = 기대(1-기준) + 검출력(기대 초과분) x 유출 비율 로 보고 계산")
    bound("부위 교체 수준", "fused", pw["all"][0] - pw["all"][1], [("정면", frontal)])

    # ---- [6] 얼굴 전체 재현 검출력: 원본 사진(템플릿에서 뺀 사진)을 합성 이미지 자리에 넣음
    if npb:
        print("\n" + "=" * 78)
        print(f"[6] 얼굴 전체 재현 검출력: 갤러리 인물의 원본 사진 {npb}장을 합성 이미지처럼 진단 (그 사진은 템플릿에서 뺌)")
        print("    = 생성 모델이 학습 인물 얼굴을 통째로 재현한 경우의 대리 실험 (원본은 영상 프레임이라 자세·표정 다양)")
        m = nkind == "probe"
        arc1 = np.zeros(nn, bool)
        arc1[rN[(CNd["j"] == jdN[rN]) & (CNd["ar"] == 1)]] = True
        rows = []
        for k in ["fused", "arc"] + PARTS:
            r_ = img_rate(m, k)
            rows.append(r_)
        print(f"  이미지 위험 비율 (기대 {1 - a.flag:.2f}): " + ", ".join(f"{k} {r_:.3f}" for k, r_ in
                                                                 zip(["fused", "arc"] + PARTS, rows)))
        print(f"  진짜 인물 쌍이 위험 {flag_true[m].mean():.3f}, 이미지 1위 = 진짜 인물 {hit_top[m].mean():.3f}, "
              f"ArcFace 1위 = 진짜 인물 {arc1[m].mean():.3f}")
        summary.append(dict(section="6_probe", n=npb, **{f"img_{k}": r_ for k, r_ in zip(["fused", "arc"] + PARTS, rows)},
                            power_pair=flag_true[m].mean(), top1=hit_top[m].mean()))
        print()
        for k, r_ in zip(["fused", "arc"], rows[:2]):
            bound("얼굴 전체 재현", k, r_ - (1 - a.flag), [("정면", frontal), ("전체", np.ones(ns, bool))])

    # ---- [7] holdout 인물 원본 사진 귀무 (외부 귀무)
    if nh:
        print("\n" + "=" * 78)
        print(f"[7] holdout 인물 원본 사진 귀무 ({nh}장): 갤러리에 없는 사람의 실제 얼굴 = 신원 유출이 확실히 없는 귀무")
        print("    self 귀무는 실제 합성 이미지를 다시 합성한 것이라 검사 대상과 같은 분포 -> 초과율이 구조적으로 약 5%")
        print("    (순환). 이 절은 순환이 없는 대신 실사 도메인이라는 한계가 있음. 자세는 yaw 근사값으로 층화")
        # yaw 근사값: 정규화 랜드마크(코 끝 원점)에서 양쪽 볼(234, 454)까지 x 거리 비대칭
        try:
            li, LX = D.load_npz(os.path.join(a.feat_gallery, a.lm + ".npz"))
        except Exception:
            li, LX = {}, None
            print(f"  [주의] {a.lm}.npz 를 읽지 못해 자세 층화를 하지 않음")

        def yaw_proxy(keys):
            out = np.full(len(keys), np.nan)
            if LX is None:
                return out
            for i, k in enumerate(keys):
                if k in li:
                    P = LX[li[k]].reshape(-1, 3)
                    if len(P) > 454:
                        xl, xr = abs(P[234, 0]), abs(P[454, 0])
                        out[i] = (xr - xl) / (xr + xl + 1e-9)
            return out

        yS = np.abs(yaw_proxy(skeys))
        yN = np.full(nn, np.nan)
        yN[len(nkeys):] = np.abs(yaw_proxy(pkeys + hkeys))
        mH, mP = nkind == "hphoto", nkind == "probe"
        if np.isfinite(yS[frontal]).sum() > 10:
            thr = float(np.nanquantile(yS[frontal], a.pose_q))
            gS = np.where(np.isfinite(yS), (yS > thr).astype(int), -1)
            gN = np.where(np.isfinite(yN), (yN > thr).astype(int), -1)
            print(f"\n  자세 기준: |yaw 근사| <= {thr:.3f} = 정면 (정면 합성 {a.pose_q:.0%} 분위수)")
            print(f"  합성: 정면 게이트(partswap) 정면 {frontal.sum()} 중 근사 정면 {int((gS[frontal] == 0).sum())}, "
                  f"비정면 {(~frontal).sum()} 중 근사 비정면 {int((gS[~frontal] == 1).sum())}")
            print(f"  holdout 사진: 근사 정면 {int((gN[mH] == 0).sum())}, 비정면 {int((gN[mH] == 1).sum())}, "
                  f"랜드마크 없음 {int((gN[mH] < 0).sum())}  /  probe: 정면 {int((gN[mP] == 0).sum())}, "
                  f"비정면 {int((gN[mP] == 1).sum())}")
        else:
            gS, gN = np.zeros(ns, int), np.zeros(nn, int)
            print("  [주의] yaw 근사값이 없어 자세 층화 없이 비교")

        def pct_strat(x, fx, gx, nullv, fn, gn, strat=True):
            if not strat:
                return pct_vs(x, fx, nullv, fn, K)
            out = np.full(len(x), np.nan)
            for g in (0, 1):
                m = gx == g
                nv = np.where(gn == g, nullv, np.nan)
                if m.any() and np.isfinite(nv).sum() > 20:
                    out[m] = pct_vs(x[m], fx[m], nv, fn, K)
            return out

        keys7 = ["fused", "arc"] + PARTS
        PH, PHu = {}, {}
        for k in keys7:
            nv = np.where(mH, CNd["imax"][k], np.nan)
            PH[k] = pct_strat(CSd["imax"][k], foldS, gS, nv, foldN, gN)
            PHu[k] = pct_strat(CSd["imax"][k], foldS, gS, nv, foldN, gN, strat=False)

        print("\n  (a) 이미지 안 최대 점수 중앙값: 합성 vs holdout 사진 vs self 귀무 (도메인 차이 점검)")
        print(f"  {'점수':9s}{'합성 정면':>10s}{'사진 정면':>10s}{'self 정면':>10s}{'합성 비정면':>12s}{'사진 비정면':>12s}")
        mS = nkind == "self"
        for k in keys7:
            v = CNd["imax"][k]
            row = [np.nanmedian(CSd["imax"][k][gS == 0]), np.nanmedian(v[mH & (gN == 0)]),
                   np.nanmedian(v[mS]), np.nanmedian(CSd["imax"][k][gS == 1]), np.nanmedian(v[mH & (gN == 1)])]
            print(f"  {k:9s}" + "".join(D.fmt(x, w) for x, w in zip(row, [10, 10, 10, 12, 12])))
            summary.append(dict(section="7_domain", score=k, synth_front=row[0], hphoto_front=row[1], self_null=row[2],
                                synth_nonfront=row[3], hphoto_nonfront=row[4]))
        print("  (사진 > 합성이면 기준선이 높아져 아래 초과율·상한이 낙관적, 사진 < 합성이면 보수적)")

        print("\n  (b) 합성 이미지가 holdout 사진 귀무 95%/99% 를 넘는 비율 (자세 층화; 괄호 = 층화 없이 >95%)")
        g7 = [("전체", np.ones(ns, bool)), ("정면", gS == 0), ("비정면", gS == 1)]
        print(f"  {'점수':9s}" + "".join(f"{g + ' >95%':>26s}{'>99%':>8s}{'(무층화)':>10s}" for g, _ in g7))
        for k in keys7:
            cells = ""
            for gname, gm in g7:
                v = PH[k][gm]
                v = v[np.isfinite(v)]
                u = PHu[k][gm]
                u = u[np.isfinite(u)]
                k95 = int((v > 0.95).sum())
                lo, hi = wilson(k95, len(v))
                r95, r99 = k95 / max(len(v), 1), float((v > 0.99).mean()) if len(v) else np.nan
                cells += f"{f'{r95:.3f} [{lo:.3f},{hi:.3f}] n={len(v)}':>26s}{r99:8.3f}{float((u > 0.95).mean()) if len(u) else np.nan:10.3f}"
                summary.append(dict(section="7_image", null="hphoto", score=k, group=gname, n=len(v), over95=r95,
                                    over95_lo=lo, over95_hi=hi, over99=r99))
            print(f"  {k:9s}" + cells)

        # (c) 검출력: probe(학습·갤러리 인물의 다른 사진) vs holdout 사진 귀무 = 같은 실사 도메인
        print("\n  (c) 얼굴 전체 재현 검출력: 원본 사진 probe 가 holdout 사진 귀무 95% 를 넘는 비율 (같은 실사 도메인)")
        powH = {}
        for k in keys7:
            nv = np.where(mH, CNd["imax"][k], np.nan)
            pp = pct_strat(CNd["imax"][k][mP], foldN[mP], gN[mP], nv, foldN, gN)
            pp = pp[np.isfinite(pp)]
            powH[k] = float((pp > a.flag).mean()) if len(pp) else np.nan
        print("  " + ", ".join(f"{k} {powH[k]:.3f}" for k in keys7))
        print("  (holdout 사진끼리의 초과율은 fold 교차라 약 0.05 가 정상)")
        hh = pct_strat(CNd["imax"]["fused"][mH], foldN[mH], gN[mH], np.where(mH, CNd["imax"]["fused"], np.nan), foldN, gN)
        hh = hh[np.isfinite(hh)]
        print(f"  holdout 사진 자체의 초과율 (fused, 점검용): {(hh > a.flag).mean() if len(hh) else np.nan:.3f}")
        summary.append(dict(section="7_power", **{f"power_{k}": powH[k] for k in keys7}))

        print("\n  (d) 얼굴 전체 재현 비율 상한 (95%): (관측 초과율 CI 상한 - 기대) / 검출력(기대 초과분)")
        for k in ["fused", "arc"]:
            eff = powH[k] - (1 - a.flag)
            for gname, gm in g7:
                v = PH[k][gm]
                v = v[np.isfinite(v)]
                k95 = int((v > a.flag).sum())
                lo, hi = wilson(k95, len(v))
                obs = k95 / max(len(v), 1)
                if np.isfinite(eff) and eff > 0.01 and len(v):
                    ub = min(max(hi - (1 - a.flag), 0) / eff, 1.0)
                    note = "  (관측이 기대보다 큼: 도메인 차이 또는 유출)" if lo > 1 - a.flag else ""
                    print(f"  {k:6s} {gname:4s} {len(v):4d}장: 관측 {obs:.3f} [{lo:.3f}, {hi:.3f}], 검출력 {eff:.3f}"
                          f" -> 상한 {ub:.3f}{note}")
                else:
                    ub = np.nan
                    print(f"  {k:6s} {gname:4s} {len(v):4d}장: 관측 {obs:.3f} -> 검출력이 낮아 상한 계산 불가")
                summary.append(dict(section="7_bound", score=k, group=gname, n=len(v), over95=obs, over95_hi=hi,
                                    power_eff=eff, bound=ub))
        print("  주의: 사진 귀무와 합성의 도메인이 다르므로 (a) 의 중앙값 차이와 함께 해석")

    # ---- 저장
    with open(a.out_prefix + "_pairs.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "frontal", "person", "src", "arc_rank", "z_arc", "P_arc"] + [f"z_{p}" for p in PARTS] +
                   [f"P_{p}" for p in PARTS] + ["z_partmax", "z_fused", "P_img_pair", "flag", "best", "null_rep"])
        for i in np.argsort(-np.nan_to_num(CSd["fz"], nan=-np.inf)):
            q = CSd["r"][i]
            src = "+".join(s for k, s in enumerate(SRC_NAMES) if CSd["bits"][i] & (2 ** k))
            w.writerow([stem[q], int(frontal[q]), ids[CSd["j"][i]], src, int(CSd["ar"][i]), f"{CSd['zA'][i]:.3f}",
                        f"{CSd['pA'][i]:.4f}"] + [f"{x:.3f}" for x in CSd["Zp"][i]] + [f"{x:.4f}" for x in CSd["Pp"][i]] +
                       [f"{CSd['zPs'][i]:.3f}", f"{CSd['fz'][i]:.3f}", f"{pair_p[i]:.4f}", int(flag[i]),
                        PARTS[CSd["best"][i]], int(nrep[i])])
    with open(a.out_prefix + "_images.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["image", "frontal", "top_person", "top_part", "top_z_fused"] +
                   [f"Pimg_{k}" for k in ["fused", "arc"] + PARTS] + [f"Pimg_both_{k}" for k in ["fused", "arc"] + PARTS] +
                   ([f"Pimg_hphoto_{k}" for k in ["fused", "arc"] + PARTS] if nh else []))
        top_i = {}
        for i in range(len(CSd["r"])):
            q = CSd["r"][i]
            if np.isfinite(CSd["fz"][i]) and (q not in top_i or CSd["fz"][i] > CSd["fz"][top_i[q]]):
                top_i[q] = i
        for q in range(ns):
            i = top_i.get(q)
            w.writerow([stem[q], int(frontal[q]), ids[CSd["j"][i]] if i is not None else "",
                        PARTS[CSd["best"][i]] if i is not None else "", f"{CSd['fz'][i]:.3f}" if i is not None else ""] +
                       [f"{PIMG[a.img_null][k][q]:.4f}" for k in ["fused", "arc"] + PARTS] +
                       [f"{PIMG['both'][k][q]:.4f}" for k in ["fused", "arc"] + PARTS] +
                       ([f"{PH[k][q]:.4f}" for k in ["fused", "arc"] + PARTS] if nh else []))
    keys = []
    for d in summary:
        keys += [k for k in d if k not in keys]
    with open(a.out_prefix + "_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for d in summary:
            w.writerow({k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in d.items()})

    # ---- 사례 시트
    if a.sheets > 0 and a.orig_root and a.synth_root:
        try:
            import cv2
        except ImportError:
            print("[주의] cv2 가 없어 사례 시트를 건너뜀")
            cv2 = None
        if cv2 is not None:
            try:
                li, LX = D.load_npz(os.path.join(a.feat_gallery, a.lm + ".npz"))
            except Exception:
                li, LX = {}, None
                print(f"[주의] {a.lm}.npz 를 읽지 못해 원본 얼굴을 자르지 않음")
            odir = a.out_prefix + "_sheets"
            os.makedirs(odir, exist_ok=True)
            pick = [i for i in order if flag[i]][:a.sheets] or list(order[:a.sheets])
            S_, rows, nsheet, miss = 220, [], 0, 0

            def tile(img):
                if img is None:
                    return np.full((S_, S_, 3), 200, np.uint8)
                h, w_ = img.shape[:2]
                s = S_ / max(h, w_)
                im = cv2.resize(img, (max(int(w_ * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_AREA)
                out = np.full((S_, S_, 3), 255, np.uint8)
                y0, x0 = (S_ - im.shape[0]) // 2, (S_ - im.shape[1]) // 2
                out[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
                return out

            def flush():
                nonlocal rows, nsheet
                if rows:
                    sheet = np.vstack(rows)
                    ok, buf = cv2.imencode(".png", sheet)
                    if ok:
                        buf.tofile(os.path.join(odir, f"sheet_{nsheet:02d}.png"))
                    nsheet += 1
                    rows = []

            for rank_, i in enumerate(pick):
                q, j = CSd["r"][i], CSd["j"][i]
                s_img = imread(os.path.join(a.synth_root, srel[q]))
                okey, orel = id2key[ids[j]]
                o_img = imread(os.path.join(a.orig_root, orel))
                miss += (s_img is None) + (o_img is None)
                lm = LX[li[okey]] if (LX is not None and okey in li) else None
                o_img = crop_face(o_img, lm)
                txt = np.full((S_, 300, 3), 255, np.uint8)
                lines = [f"#{rank_ + 1}  {stem[q]}  vs  ID{ids[j]}",
                         f"risk part: {PARTS[CSd['best'][i]]}",
                         f"P_img {pair_p[i]:.3f}  fused z {CSd['fz'][i]:.2f}",
                         f"z_arc {CSd['zA'][i]:.2f}  arc rank {int(CSd['ar'][i])}",
                         "z " + " ".join(f"{p[0]}{x:.1f}" for p, x in zip(PARTS, CSd["Zp"][i])),
                         f"frontal {int(frontal[q])}"]
                for li_, t in enumerate(lines):
                    cv2.putText(txt, t, (8, 30 + 30 * li_), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
                row = np.hstack([tile(s_img), tile(o_img), txt])
                cv2.line(row, (0, S_ - 1), (row.shape[1], S_ - 1), (180, 180, 180), 1)
                rows.append(row)
                if len(rows) == 5:
                    flush()
            flush()
            print(f"\n사례 시트: {odir}\\sheet_00.png ~ ({nsheet}장, 쌍 {len(pick)}개, 이미지 읽기 실패 {miss})")
    elif a.sheets > 0:
        print("\n[참고] --orig-root, --synth-root 를 주면 사례 시트를 만듦")

    print(f"\n저장: {a.out_prefix}_pairs.csv, {a.out_prefix}_images.csv, {a.out_prefix}_summary.csv"
          f"  (경과 {(time.time() - t0) / 60:.1f}분)")


if __name__ == "__main__":
    main()
