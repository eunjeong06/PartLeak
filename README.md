# PartLeak: part-level leakage diagnosis for synthetic face images

Code for the paper

> **Part-level attribution of identity leakage in synthetic faces**
> Eun-Jung Jang and Jun-Hyoung Oh. *Manuscript under review.*

PartLeak asks whether a given synthetic face image contains a given facial part (eyes, nose, mouth or contour) of a given training subject. It scores each part by its **shape** (MediaPipe / DECA) and its **appearance** (ArcFace on a part-masked face), normalises the scores per pair (PartSpace + WCCN + s-norm), and calibrates them against a null of gallery-absent donors. A fused face-recognition + part score retrieves candidate subjects for review.

![Overview](docs/overview.png)

The repository contains
- the **part-transplant benchmark** generator (`src/part_swap.py`) and the exact protocol of the paper (`protocol/`),
- feature extraction (MediaPipe, DECA, ArcFace, part-masked ArcFace),
- the pair-diagnosis module, the two-stage pipeline, the real-data audit, the ablation and the robustness check,
- the aggregate result tables of the paper (`results/`) and the scripts for the figures.

No face images are included (see [Data](#data)).

## Results

Benchmark of 8,124 part-transplant images (677 synthetic bases × 4 parts × leak / holdout / self). All metrics compare **leak** pairs with **holdout** pairs (donor absent from the gallery), so transplant traces alone cannot produce a positive result.

| Part | Pair AUC | TPR @ 1% FPR | Localisation | Stage-1 recall (48 candidates) |
|---|---|---|---|---|
| Eyes | 0.921 | 0.387 | 0.846 | 0.403 |
| Nose | 0.987 | 0.823 | 0.981 | 0.826 |
| Mouth | 0.934 | 0.467 | 0.876 | 0.408 |
| Contour | 0.758 | 0.081 | 0.536 | 0.068 |
| **Mean / all** | **0.900** | | **0.810** (chance 0.25) | **0.426** (ArcFace 0.163) |

Localisation among retrieved true pairs: 0.942. The full numbers are in `results/` (`pair_diagnosis_summary.csv`, `two_stage_pipeline_summary.csv`, `ablation_table.csv`, `real_synthetic_summary.csv`, `robustness_*_summary.csv`).

## Repository layout

```
src/
  featcommon.py            shared I/O (manifest, resumable feature store)
  10_make_manifest.py      gallery + synthetic image list
  11_extract_mediapipe.py  MediaPipe landmarks
  13_extract_deca.py       DECA FLAME shape (DECA environment)
  14_arcface.py            whole-face ArcFace (onnxruntime)
  15_arcface_parts.py      part appearance: ArcFace on part-masked faces
  part_swap.py             part-transplant benchmark generator
  50_partswap_manifest.py  benchmark folder -> extractor manifest
  52_part_features.py      part-aligned shape features (mpF_*, decaP_*)
  53_diag_v2.py            pair-diagnosis module + evaluation (pair AUC, localisation)
  54_pipeline_v2.py        two-stage pipeline (fused retrieval -> pair diagnosis)
  55_real_diag.py          audit of the real synthetic images (no ground truth)
  56_ablation.py           ablation table
  57_perturb_parts.py      robustness: blur / colour change of the transplanted region
  58_perturb_eval.py       robustness evaluation
figures/                   scripts for the figures of the paper
protocol/                  benchmark protocol (lists only, no images)
results/                   aggregate result tables
scripts/run_all.sh         full pipeline in order
```

## Installation

Tested with Python 3.10 on Windows 11 (CPU; a GPU is optional for ArcFace).

```bash
git clone https://github.com/eunjeong06/PartLeak.git
cd PartLeak
pip install -r requirements.txt
```

External models (not redistributed here):

| Model | Used by | Source |
|---|---|---|
| MediaPipe Face Landmarker (`face_landmarker.task`) | 11, 52, part_swap, 57 | [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) |
| insightface `buffalo_l` (`det_10g.onnx`, `w600k_r50.onnx`) | 14, 15 | [insightface model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) |
| DECA + FLAME 2020 | 13, 52 (deca) | [DECA](https://github.com/yfeng95/DECA) (requires FLAME registration) |

```bash
wget -O src/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

DECA runs in its own environment (we used WSL2 / Ubuntu); follow the DECA instructions and run `13_extract_deca.py` and `52_part_features.py deca` there.

## Data

- **Celeb-K** (AI-Hub, dataset no. 71427, <https://www.aihub.or.kr>): available upon application and approval. Under the provider's policy, the original images and edited copies of them may not be redistributed. We therefore do **not** release the part-transplant images, which contain parts of real subjects, or features extracted from them.
- **Synthetic images**: 1,000 images generated with the DeceiveD model following the AI-Hub synthetic-data procedure for this dataset.
- **Protocol** (`protocol/`), enough to rebuild the benchmark from the AI-Hub data:

| File | Content |
|---|---|
| `gallery_manifest.csv` | the 23,687 gallery images (paths relative to the Celeb-K root) and 1,000 synthetic images |
| `holdout_ids.txt` | the 100 held-out subjects (never in the gallery) |
| `partswap_manifest.csv` | all 8,124 transplants: base, part, condition, donor subject and image, pose / expression gap, QC values |
| `gallery_used.txt` | gallery images excluded as donor images |
| `no_donor_ids.txt` | subjects excluded as donors |
| `perturb_bases.txt` | the 300 bases of the robustness check |

Set the following placeholders in the commands below:
`<CELEBK_ROOT>` Celeb-K root folder, `<SYNTH_ROOT>` synthetic images, `<SWAP_ROOT>` benchmark output folder, `<BUFFALO_L>` insightface model folder, `<DECA_REPO>` DECA repository.

## Reproducing the paper

Run all commands from `src/`. Feature files are written to `features/` (gallery and synthetic images) and `features_partswap_v3/` (benchmark images). Every extractor can be interrupted and resumed. `scripts/run_all.sh` lists the same steps.

**1. Image lists**
```bash
python 10_make_manifest.py --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> --per-id 12 --out manifest.csv
```
(or use `protocol/gallery_manifest.csv` as `manifest.csv`)

**2. Part-transplant benchmark**
```bash
python part_swap.py index --root <CELEBK_ROOT> --id-regex "_(ID\d+)_" --out donors.csv
python part_swap.py run --bases <SYNTH_ROOT> --donors donors.csv --exclude ../protocol/gallery_used.txt \
    --holdout-ids ../protocol/holdout_ids.txt --exclude-donor-ids ../protocol/no_donor_ids.txt \
    --landmarker face_landmarker.task --n-bases 1000 --crop-size 512 --out <SWAP_ROOT>
python 50_partswap_manifest.py --swap-root <SWAP_ROOT> --out manifest_partswap.csv
```

**3. Features**
```bash
# gallery + synthetic images
python 11_extract_mediapipe.py --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> --out-dir features
python 14_arcface.py manifest --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
    --datasets orig synth --max-rank 4 --model-dir <BUFFALO_L> --out-dir features
python 15_arcface_parts.py manifest --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
    --datasets orig,synth --max-rank 4 --model-dir <BUFFALO_L> --out-dir features
# benchmark images
python 11_extract_mediapipe.py --manifest manifest_partswap.csv --orig-root <SWAP_ROOT> --synth-root <SWAP_ROOT> \
    --datasets synth --out-dir features_partswap_v3
python 14_arcface.py partswap --swap-manifest <SWAP_ROOT>/manifest.csv --swap-root <SWAP_ROOT> \
    --model-dir <BUFFALO_L> --out-dir features_partswap_v3
python 15_arcface_parts.py partswap --swap-manifest <SWAP_ROOT>/manifest.csv --swap-root <SWAP_ROOT> \
    --model-dir <BUFFALO_L> --out-dir features_partswap_v3
python 15_arcface_parts.py split --out-dir features
python 15_arcface_parts.py split --out-dir features_partswap_v3
# DECA (DECA environment)
python 13_extract_deca.py --manifest manifest.csv --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
    --deca-repo <DECA_REPO> --out-dir features
python 13_extract_deca.py --manifest manifest_partswap.csv --orig-root <SWAP_ROOT> --synth-root <SWAP_ROOT> \
    --datasets synth --deca-repo <DECA_REPO> --out-dir features_partswap_v3
# part-aligned shape features
python 52_part_features.py mp --anchor fixed --gallery features --dirs features features_partswap_v3
python 52_part_features.py deca --gallery features --dirs features features_partswap_v3 --deca-repo <DECA_REPO>
```

**4. Experiments**
```bash
BLOCKS="eyes=mpF_eyes+arcP_eyes,nose=decaP_nose+arcP_nose,mouth=mpF_mouth+arcP_mouth,contour=mpF_contour"
M=<SWAP_ROOT>/manifest.csv; HO=../protocol/holdout_ids.txt

# pair diagnosis: pair AUC, TPR, localisation (Fig. 3-4, Table 1)
python 53_diag_v2.py --swap-manifest $M --holdout $HO --blocks "$BLOCKS" --out-prefix diag_v3
# two-stage pipeline: stage-1 recall, retrieved-pair localisation (Fig. 5, Table 2)
python 54_pipeline_v2.py --swap-manifest $M --holdout $HO --blocks "$BLOCKS" --out-prefix pipeline5
# audit of the 1,000 synthetic images
python 55_real_diag.py --swap-manifest $M --holdout $HO --orig-root <CELEBK_ROOT> --synth-root <SYNTH_ROOT> \
    --k-arc 20 --k-part 8 --sheets 0 --stage1 fused --blocks "$BLOCKS" --out-prefix real6
# ablation (Table 3)
python 56_ablation.py --swap-manifest $M --holdout $HO --out-dir ablation_v2
# robustness to blur / colour change of the transplanted region
for L in mild strong; do
  python 57_perturb_parts.py --swap-root <SWAP_ROOT> --out-root <SWAP_ROOT>_pert --level $L --n-bases 300
  python 15_arcface_parts.py partswap --swap-manifest <SWAP_ROOT>_pert_$L/manifest.csv \
      --swap-root <SWAP_ROOT>_pert_$L --model-dir <BUFFALO_L> --out-dir features_pert_$L
  python 15_arcface_parts.py split --out-dir features_pert_$L
done
python 58_perturb_eval.py --holdout $HO --sub-manifest <SWAP_ROOT>_pert_mild/manifest.csv
```

Feature extraction (about 33,000 images) is the slow step; each evaluation script then runs on a CPU in minutes.

**5. Figures**
```bash
python ../figures/make_fig_pair.py diag_v3_pairs.csv pair_auc.png confusion.png
python ../figures/make_fig_recall.py recall.png
python ../figures/make_fig_parts.py <a synthetic image> face_landmarker.task fig_parts.png
```

## Responsible use

PartLeak is meant for a **pre-release audit by a data holder** who already owns the training gallery. A high score is a reason for human review, not proof of leakage: non-frontal pose, glasses and "hub" subjects close to the average face also raise scores. Do not use the code to identify people in images without a lawful basis, and do not publish case sheets (`55_real_diag.py --sheets`), which show real people.

## Citation

```bibtex
@article{jang2026partleak,
  title  = {Part-level attribution of identity leakage in synthetic faces},
  author = {Jang, Eun-Jung and Oh, Jun-Hyoung},
  year   = {2026},
  note   = {Manuscript under review},
  url    = {https://github.com/eunjeong06/PartLeak}
}
```

## Acknowledgements

This work was supported by the National Research Foundation of Korea (NRF) grant funded by the Korea government (MSIT) (No. RS-2026-25476234). We use MediaPipe, insightface (ArcFace, SCRFD) and DECA / FLAME; please also follow their licences.

## License

The code is released under the MIT License (`LICENSE`). It does not cover the Celeb-K data, the synthetic images or the third-party models.
