#!/usr/bin/env bash
# Full PartLeak pipeline in paper order. Edit the paths, then run from the repository root:
#   bash scripts/run_all.sh
# DECA steps (13, 52 deca) must run in the DECA environment; set RUN_DECA=0 to skip them here.
set -euo pipefail
CELEBK_ROOT=${CELEBK_ROOT:?set CELEBK_ROOT}      # Celeb-K (AI-Hub) root
SYNTH_ROOT=${SYNTH_ROOT:?set SYNTH_ROOT}        # 1,000 synthetic images
SWAP_ROOT=${SWAP_ROOT:?set SWAP_ROOT}          # benchmark output folder
BUFFALO_L=${BUFFALO_L:?set BUFFALO_L}          # insightface buffalo_l folder
DECA_REPO=${DECA_REPO:-}
RUN_DECA=${RUN_DECA:-1}
PROTO=$(cd "$(dirname "$0")/../protocol" && pwd)
cd "$(dirname "$0")/../src"

BLOCKS="eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour"
HO="$PROTO/holdout_ids.txt"

# 1. image lists
python 10_make_manifest.py --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" --per-id 12 --out manifest.csv

# 2. benchmark
python part_swap.py index --root "$CELEBK_ROOT" --id-regex "_(ID\d+)_" --out donors.csv
python part_swap.py run --bases "$SYNTH_ROOT" --donors donors.csv --exclude "$PROTO/gallery_used.txt" \
  --holdout-ids "$HO" --exclude-donor-ids "$PROTO/no_donor_ids.txt" \
  --landmarker face_landmarker.task --n-bases 1000 --crop-size 512 --out "$SWAP_ROOT"
python 50_partswap_manifest.py --swap-root "$SWAP_ROOT" --out manifest_partswap.csv
M="$SWAP_ROOT/manifest.csv"

# 3. features
python 11_extract_mediapipe.py --manifest manifest.csv --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" --out-dir features
python 11_extract_mediapipe.py --manifest manifest_partswap.csv --orig-root "$SWAP_ROOT" --synth-root "$SWAP_ROOT" \
  --datasets synth --out-dir features_partswap_v3
python 14_arcface.py manifest --manifest manifest.csv --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" \
  --datasets orig synth --max-rank 4 --model-dir "$BUFFALO_L" --out-dir features
python 14_arcface.py partswap --swap-manifest "$M" --swap-root "$SWAP_ROOT" --model-dir "$BUFFALO_L" --out-dir features_partswap_v3
python 15_arcface_parts.py manifest --manifest manifest.csv --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" \
  --datasets orig,synth --max-rank 4 --model-dir "$BUFFALO_L" --out-dir features
python 15_arcface_parts.py partswap --swap-manifest "$M" --swap-root "$SWAP_ROOT" --model-dir "$BUFFALO_L" --out-dir features_partswap_v3
python 15_arcface_parts.py split --out-dir features
python 15_arcface_parts.py split --out-dir features_partswap_v3
if [ "$RUN_DECA" = 1 ]; then
  python 13_extract_deca.py --manifest manifest.csv --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" \
    --deca-repo "$DECA_REPO" --out-dir features
  python 13_extract_deca.py --manifest manifest_partswap.csv --orig-root "$SWAP_ROOT" --synth-root "$SWAP_ROOT" \
    --datasets synth --deca-repo "$DECA_REPO" --out-dir features_partswap_v3
  python 52_part_features.py deca --gallery features --dirs features features_partswap_v3 --deca-repo "$DECA_REPO"
fi
python 52_part_features.py mp --anchor fixed --gallery features --dirs features features_partswap_v3

# 4. experiments
python 53_diag_v2.py --swap-manifest "$M" --holdout "$HO" --blocks "$BLOCKS" --out-prefix diag_v3 > diag_v3_log.txt
python 54_pipeline_v2.py --swap-manifest "$M" --holdout "$HO" --blocks "$BLOCKS" --out-prefix pipeline5 > pipeline5_log.txt
python 55_real_diag.py --swap-manifest "$M" --holdout "$HO" --orig-root "$CELEBK_ROOT" --synth-root "$SYNTH_ROOT" \
  --k-arc 20 --k-part 8 --sheets 0 --stage1 fused --blocks "$BLOCKS" --out-prefix real6 > real6_log.txt
python 56_ablation.py --swap-manifest "$M" --holdout "$HO" --out-dir ablation_v2 > ablation_log.txt
for L in mild strong; do
  python 57_perturb_parts.py --swap-root "$SWAP_ROOT" --out-root "${SWAP_ROOT}_pert" --level $L --n-bases 300
  python 15_arcface_parts.py partswap --swap-manifest "${SWAP_ROOT}_pert_$L/manifest.csv" \
    --swap-root "${SWAP_ROOT}_pert_$L" --model-dir "$BUFFALO_L" --out-dir features_pert_$L
  python 15_arcface_parts.py split --out-dir features_pert_$L
done
python 58_perturb_eval.py --holdout "$HO" --sub-manifest "${SWAP_ROOT}_pert_mild/manifest.csv" > perturb_eval_log.txt

# 5. figures
python ../figures/make_fig_pair.py diag_v3_pairs.csv pair_auc.png confusion.png
python ../figures/make_fig_recall.py recall.png
