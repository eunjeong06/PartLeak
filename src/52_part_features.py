"""
Part shape features aligned so that other parts do not affect them.

Problem: MediaPipe landmarks are normalised by the outer-eye distance, so changing the eyes moves every
landmark; FLAME shape coefficients are global and do not separate parts.
Solution: per part, the 3D points are aligned to a template (mean gallery shape) by a similarity transform
(Umeyama) fitted on anchor points, and only the part's points are kept as the feature.

Anchors (--anchor)
  exclude : all points outside part p                         -> mpP_* / decaP_*
  fixed   : points that belong to no part and lie --anchor-margin away from every part
            (forehead, cheeks, temples, ...), shared by all parts -> mpF_* / decaF_*
The paper uses mpF_eyes, mpF_mouth, mpF_contour (MediaPipe, fixed anchors) and decaP_nose (DECA vertices).
The template is always built from the --gallery features and used for every folder.

Examples:
  python 52_part_features.py mp --anchor fixed --gallery features --dirs features features_partswap_v3
  python 52_part_features.py deca --gallery features --dirs features features_partswap_v3 --deca-repo <DECA_REPO>
"""

import argparse
import os
import sys

import numpy as np

# ---- MediaPipe 부위 (part_swap.py 와 동일)
L_EYE = [263, 249, 390, 373, 374, 380, 381, 382, 362, 466, 388, 387, 386, 385, 384, 398]
R_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 246, 161, 160, 159, 158, 157, 173]
L_BROW = [276, 283, 282, 295, 285, 300, 293, 334, 296, 336]
R_BROW = [46, 53, 52, 65, 55, 70, 63, 105, 66, 107]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409,
        415, 310, 311, 312, 13, 82, 81, 42, 183, 78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
NOSE = [168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98, 327, 64, 294, 48, 278, 129, 358, 49, 279,
        219, 439, 115, 344, 220, 440, 45, 275, 240, 460, 75, 305, 97, 326, 99, 328]
JAW = [361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 454, 323]
INTERIOR = sorted(set(L_EYE + R_EYE + L_BROW + R_BROW + LIPS + NOSE))
N_MP = 468
MP_PARTS = {"eyes": L_EYE + R_EYE, "nose": NOSE, "mouth": LIPS, "contour": JAW}

# ---- DECA/FLAME: 68 랜드마크(3D) 그룹 -> 그 주변 정점을 부위 영역으로
LMK_GROUPS = {"eyes": list(range(36, 48)), "nose": list(range(27, 36)),
              "mouth": list(range(48, 68)), "contour": list(range(0, 17))}
REGION_RADIUS = {"eyes": 0.14, "nose": 0.16, "mouth": 0.14, "contour": 0.10}  # x 양 눈 바깥 끝 거리


def load_npz(path):
    d = np.load(path, allow_pickle=False)
    return [str(k) for k in d["keys"]], d["feats"]


def save_npz(path, keys, feats):
    np.savez(path, keys=np.array(keys), feats=np.asarray(feats, dtype=np.float32))


def umeyama(src, dst):
    """src -> dst 3D similarity (s, R, t). 행 = 점."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, S, Vt = np.linalg.svd(cov)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1
    R = U @ D @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = np.trace(np.diag(S) @ D) / var_s
    t = mu_d - s * R @ mu_s
    return s, R, t


def part_features(shapes, template, parts, refs):
    """shapes (N,V,3) 를 부위별로 '부위 밖 기준점'에 맞춰 템플릿에 정렬, 부위 점 좌표를 반환."""
    out = {p: np.zeros((len(shapes), len(idx) * 3), np.float32) for p, idx in parts.items()}
    for n, X in enumerate(shapes):
        for p, idx in parts.items():
            s, R, t = umeyama(X[refs[p]], template[refs[p]])
            out[p][n] = ((s * (R @ X[idx].T)).T + t).ravel()
    return out


def fixed_anchors(template, part_idx_list, scale, margin):
    """모든 부위 점에서 margin*scale 이상 떨어진 점 인덱스 (공통 기준점)."""
    used = np.unique(np.concatenate([np.asarray(i) for i in part_idx_list]))
    d = np.min(np.linalg.norm(template[:, None, :] - template[used][None, :, :], axis=2), axis=1)
    keep = np.where(d > margin * scale)[0]
    return keep


# --------------------------------------------------------------------- MediaPipe
def mp_shapes(feats):
    return feats.reshape(len(feats), -1, 3)[:, :N_MP, :].astype(np.float64)


def cmd_mp(a):
    _, gf = load_npz(os.path.join(a.gallery, "mediapipe.npz"))
    G = mp_shapes(gf)
    # 템플릿: 원본 평균 모양 (먼저 전체 점으로 한 번 맞춰서 평균을 낸 뒤 사용)
    ref0 = G[0]
    aligned = []
    for X in G[:: max(1, len(G) // 3000)]:
        s, R, t = umeyama(X, ref0)
        aligned.append((s * (R @ X.T)).T + t)
    template = np.mean(aligned, 0)
    if a.anchor == "fixed":
        scale = np.linalg.norm(template[33] - template[263])
        anc = fixed_anchors(template, list(MP_PARTS.values()), scale, a.anchor_margin)
        if len(anc) < 30:
            sys.exit(f"고정 기준점이 {len(anc)}개뿐이라 정렬이 불안정함 -> --anchor-margin 을 줄이세요")
        refs = {p: anc for p in MP_PARTS}
        prefix = "mpF"
        print(f"[mp] 고정 기준점 {len(anc)}개 (margin {a.anchor_margin} x 눈 바깥 끝 거리)")
        np.save(os.path.join(a.gallery, "mpF_anchor_idx.npy"), anc)
    else:
        excl = {p: set(idx) for p, idx in MP_PARTS.items()}
        refs = {p: ([i for i in range(N_MP) if i not in excl[p]] if p != "contour" else INTERIOR)
                for p in MP_PARTS}
        prefix = "mpP"
    for d in a.dirs:
        path = os.path.join(d, "mediapipe.npz")
        if not os.path.exists(path):
            print(f"  ! 없음: {path}")
            continue
        keys, f = load_npz(path)
        out = part_features(mp_shapes(f), template, MP_PARTS, refs)
        for p, v in out.items():
            save_npz(os.path.join(d, f"{prefix}_{p}.npz"), keys, v)
        print(f"[mp] {d}: {len(keys)}장 -> {prefix}_{{eyes,nose,mouth,contour}}.npz")


# --------------------------------------------------------------------- DECA
def cmd_deca(a):
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    import torch
    for k in ("gallery",):
        setattr(a, k, os.path.abspath(getattr(a, k)))
    a.dirs = [os.path.abspath(d) for d in a.dirs]
    repo = os.path.abspath(a.deca_repo)
    sys.path.insert(0, repo)
    os.chdir(repo)  # DECA 설정의 data/ 상대경로 때문에
    from decalib.models.FLAME import FLAME
    from decalib.utils.config import cfg as deca_cfg

    flame = FLAME(deca_cfg.model).eval()
    n_shape, n_exp = deca_cfg.model.n_shape, deca_cfg.model.n_exp

    def verts_of(shape):  # (B,100) -> (B,5023,3) 무표정·정면 메쉬, (B,68,3) 랜드마크
        out = []
        lmks = []
        with torch.no_grad():
            for i in range(0, len(shape), 256):
                b = torch.tensor(shape[i:i + 256, :n_shape], dtype=torch.float32)
                B = len(b)
                v, _, l3 = flame(shape_params=b, expression_params=torch.zeros(B, n_exp),
                                 pose_params=torch.zeros(B, 6))
                out.append(v.numpy())
                lmks.append(l3.numpy())
        return np.concatenate(out).astype(np.float64), np.concatenate(lmks).astype(np.float64)

    # 템플릿 = shape 0 (FLAME 평균 얼굴) 이 아니라 원본 특징 평균 shape 의 메쉬
    _, gf = load_npz(os.path.join(a.gallery, "deca.npz"))
    tv, tl = verts_of(gf.mean(0, keepdims=True))
    template, tlmk = tv[0], tl[0]
    scale = np.linalg.norm(tlmk[36] - tlmk[45])
    parts, refs = {}, {}
    for p, g in LMK_GROUPS.items():
        dist = np.min(np.linalg.norm(template[:, None, :] - tlmk[g][None, :, :], axis=2), axis=1)
        idx = np.where(dist < REGION_RADIUS[p] * scale)[0]
        if len(idx) > a.max_verts:  # 너무 많으면 고르게 줄임
            idx = idx[np.linspace(0, len(idx) - 1, a.max_verts).astype(int)]
        parts[p] = idx
    if a.anchor == "fixed":
        anc = fixed_anchors(template, list(parts.values()), scale, a.anchor_margin)[:: 4]
        refs = {p: anc for p in LMK_GROUPS}
        prefix = "decaF"
        print(f"[deca] 고정 기준점 {len(anc)}개")
    else:
        prefix = "decaP"
        inner = np.unique(np.concatenate([parts[p] for p in ("eyes", "nose", "mouth")]))
        for p in LMK_GROUPS:
            if p == "contour":
                refs[p] = inner
            else:
                mask = np.ones(len(template), bool)
                mask[parts[p]] = False
                refs[p] = np.where(mask)[0][:: 4]  # 정렬 기준점은 1/4 로 줄여도 충분
    print("[deca] 부위별 정점 수: " + ", ".join(f"{p}={len(v)}" for p, v in parts.items()))
    np.savez(os.path.join(a.gallery, "deca_regions.npz"), **{p: v for p, v in parts.items()})

    for d in a.dirs:
        path = os.path.join(d, "deca.npz")
        if not os.path.exists(path):
            print(f"  ! 없음: {path}")
            continue
        keys, f = load_npz(path)
        V, _ = verts_of(f)
        out = part_features(V, template, parts, refs)
        for p, v in out.items():
            save_npz(os.path.join(d, f"{prefix}_{p}.npz"), keys, v)
        print(f"[deca] {d}: {len(keys)}장 -> {prefix}_{{eyes,nose,mouth,contour}}.npz")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("mp", help="MediaPipe 부위별 정렬 특징 (Windows)")
    s.add_argument("--gallery", default="features", help="템플릿을 만들 원본 특징 폴더")
    s.add_argument("--dirs", nargs="+", required=True, help="부위 특징을 추가할 특징 폴더들")
    s.add_argument("--anchor", choices=["exclude", "fixed"], default="exclude",
                   help="exclude=부위 밖 모든 점(mpP_/decaP_), fixed=공통 고정 기준점(mpF_/decaF_)")
    s.add_argument("--anchor-margin", type=float, default=0.05,
                   help="fixed: 부위 점에서 이 거리(x 눈 바깥 끝 거리) 이내의 점은 기준에서 뺌")
    s.set_defaults(fn=cmd_mp)
    s = sp.add_parser("deca", help="DECA 메쉬 부위별 정렬 특징 (WSL, deca_env)")
    s.add_argument("--gallery", default="features")
    s.add_argument("--dirs", nargs="+", required=True)
    s.add_argument("--deca-repo", required=True)
    s.add_argument("--max-verts", type=int, default=400, help="부위당 최대 정점 수")
    s.add_argument("--anchor", choices=["exclude", "fixed"], default="exclude",
                   help="exclude=부위 밖 모든 점(mpP_/decaP_), fixed=공통 고정 기준점(mpF_/decaF_)")
    s.add_argument("--anchor-margin", type=float, default=0.05,
                   help="fixed: 부위 점에서 이 거리(x 눈 바깥 끝 거리) 이내의 점은 기준에서 뺌")
    s.set_defaults(fn=cmd_deca)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
