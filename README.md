# Report-supervised Patch MIL for Chest X-ray localisation

Engineering companion repository for Weijun Dou's master-thesis project. It packages the public-safe parts of the chest X-ray pipeline: VinDr-CXR preparation, image-level and localisation evaluation, deterministic box utilities, and the matched Global BCE control used to analyse the PAM experiments.

The repository is designed to be readable as an engineering hand-off. It explains what is fixed, what is measured, what is intentionally omitted, and how to run each public utility without exposing medical data or private cluster artefacts.

> **Scope note.** This is not a data release and it is not a one-command reproduction of the private training run. MIMIC-CXR, VinDr-CXR, checkpoints, and the hash-locked HPC replay package remain outside this public repository.

## 1. Project summary

### Problem

Radiology reports provide useful image-level supervision, but they do not supply a lesion box or segmentation mask. The engineering question is whether a CLIP-style chest X-ray encoder can be adapted with report-derived labels so that its visual evidence is also useful for coarse localisation.

### Main method: PAM

PAM (patch-aligned margin) starts from BiomedCLIP and does not add a new prediction head:

1. Encode the complete frontal chest X-ray with the visual encoder.
2. Encode positive and negative finding prompts with the frozen text encoder.
3. Compute a positive-minus-negative cosine margin for every patch on the 14 × 14 ViT grid.
4. Keep eligible patch centres inside the fixed anatomical ROI and average the four highest margins.
5. Fit the pooled score to the report-derived image label with a masked, class-weighted BCE objective.
6. Fine-tune only the final two visual transformer blocks and the final visual LayerNorm; the text encoder and visual projection remain frozen.

At test time, the native global margin is used for confidence ranking. Gradient-weighted attention rollout (GAR) produces a response map, and a shared decoder scores a fixed candidate-box bank with an additive geometry prior. The decoder returns at most one box per finding and image.

### Matched control: Global BCE

Global BCE is the engineering control for the question “does the patch-level objective add value beyond adapting the encoder?” It starts from the same BiomedCLIP initialisation and keeps the following identical to PAM:

- report labels and validity masks;
- class weighting and preprocessing;
- trainable layers;
- optimiser, epochs and three random seeds;
- internal MIMIC checkpoint rule;
- GAR response map, candidate bank, geometry prior and one-box budget.

The only optimisation change is weighted BCE on the native global image–text margin instead of top-four patch pooling. This isolates the patch objective from the broader effect of adapting the encoder.

## 2. Evaluation protocol

The project materials treat the 3,000-image VinDr-CXR cohort as a **pure external test set**. No threshold, decoder prior or model choice is tuned on those images.

| Cohort | Role | Images / units | What is measured |
| --- | --- | ---: | --- |
| MIMIC-CXR | Training | 237,954 frontal images | Report-supervised encoder updates |
| MIMIC-CXR internal split | Checkpoint and threshold selection | 1,959 images | Whole-image macro-AUROC and calibration |
| MIMIC-CXR held-out split | Internal classification evaluation | 3,403 images | Image-level macro-AUROC |
| VinDr-CXR | **Pure external test set** | 3,000 images | Image-level classification and one-box localisation |
| ChestX-Det | Additional external localisation check | 553 test images | Positive-image conditional localisation AP |
| CheXpert + CheXlocalize | Additional external localisation check | 518 frontal images from 500 patients | Positive-image conditional localisation AP |

The external cohorts are evaluated only after preprocessing, training, checkpoint selection and decoder settings are frozen. The VinDr test set retains its finding-negative images; filtering them out would remove the false-alarm side of the evaluation.

## 3. Metrics and reporting conventions

- **AUROC:** ranking quality of the whole-image score over positive and negative images.
- **IoU:** intersection over union between a predicted box and a reference box.
- **mAP:** confidence-ranked localisation average precision. The primary thesis endpoint uses one box per finding and image at IoU 0.20; IoU 0.50 is a stricter supplementary endpoint.
- **FROC:** sensitivity as a function of false positives per image.
- **One-box budget:** the decoder is intentionally limited to one output per finding and image. It is an engineering constraint and affects bilateral or multi-region findings.

The public `eval_map_simple.py` implementation is a transparent VOC-style evaluator for pipeline checks. The headline thesis numbers were produced with the frozen thesis evaluation protocol and should not be regenerated from dummy predictions.

## 4. Recorded thesis results

These are the strongest reported results in the project materials. They are included for context; they are not generated by the dummy example.

| Endpoint | Pretrained baseline | PAM | Change |
| --- | ---: | ---: | ---: |
| MIMIC held-out macro-AUROC | 68.08% | **74.83%** | **+6.75 pp** |
| VinDr pure-external one-box mAP @ IoU 0.20 | 16.14% | **21.95%** | **+5.81 pp**; paired 95% interval 3.80–7.76 |
| VinDr pure-external image-level macro-AUROC | 87.67% | **90.47%** | +2.80 pp |
| Best VinDr finding-level AP: cardiomegaly | 31.61% | **52.98%** | **+21.37 pp** |

The main engineering conclusion is that report-supervised adaptation improves coarse localisation over the pretrained encoder under the shared decoder. The matched Global BCE control is retained because it separates the general benefit of encoder adaptation from the additional contribution of the patch-level training target.

## 5. Repository layout

```text
.
├── README.md
├── CITATION.cff
├── requirements.txt
├── config/
│   └── paths.example.env
├── scripts/
│   ├── vindr_pipeline/
│   │   ├── check_vindr.py
│   │   ├── prepare_vindr_manifest.py
│   │   ├── download_vindr_test.sh
│   │   ├── eval_auc.py
│   │   ├── eval_map_simple.py
│   │   ├── eval_froc.py
│   │   ├── box_utils.py
│   │   └── make_dummy_predictions.py
│   └── global_bce/
│       ├── README.md
│       ├── prepare_global_bce.py
│       └── evaluate_global_bce.py
└── tests/
    └── test_box_utils.py
```

## 6. Installation

Python 3.10 or newer is recommended.

```bash
git clone https://github.com/weijundou12-arch/MasterThesis-CXR-PAM.git
cd MasterThesis-CXR-PAM

python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The scripts use `pandas`, `numpy`, `pydicom`, `scikit-learn` and related lightweight packages. GPU libraries and model weights are not required for the public evaluation utilities.

## 7. Dataset preparation

VinDr-CXR requires an approved PhysioNet account and acceptance of its data-use terms. Do not put credentials in the repository.

Copy the path template locally:

```bash
cp config/paths.example.env paths.env
source paths.env
```

The expected local layout is:

```text
$VINDR_DIR/
├── Test/
│   ├── <image-id>.dicom
│   └── ...
└── Annotations/
    ├── annotations_test.csv
    └── image_labels_test.csv
```

To download the test files after access has been granted:

```bash
bash scripts/vindr_pipeline/download_vindr_test.sh "$VINDR_DIR"
```

The script asks for the PhysioNet username and password interactively. It does not save either credential.

Check the DICOM and annotation layout:

```bash
python scripts/vindr_pipeline/check_vindr.py \
  --vindr_dir "$VINDR_DIR" \
  --out_json outputs/vindr_check.json
```

Prepare a manifest for the target findings:

```bash
python scripts/vindr_pipeline/prepare_vindr_manifest.py \
  --vindr_dir "$VINDR_DIR" \
  --out_csv outputs/vindr_test_manifest.csv \
  --findings "Cardiomegaly,Pleural effusion,Pneumothorax"
```

The manifest records local paths and image-level/box-derived finding indicators. Keep it outside Git if it contains image identifiers that are not intended for publication.

## 8. Prediction format

The localisation utilities expect one CSV row per prediction:

```csv
image_id,class_name,score,x_min,y_min,x_max,y_max
002a34c58c5b758217ed1f584ccbcfe9,Cardiomegaly,0.83,120,210,900,880
002a34c58c5b758217ed1f584ccbcfe9,Pleural effusion,0.41,300,700,800,1100
```

For image-level AUROC, the box columns are not required:

```csv
image_id,class_name,score
002a34c58c5b758217ed1f584ccbcfe9,Cardiomegaly,0.83
```

Coordinates are interpreted as `x_min, y_min, x_max, y_max` in the same coordinate system as the VinDr annotations. The scripts validate required columns and report the output path explicitly.

## 9. Run the public evaluation utilities

### Image-level AUROC

```bash
python scripts/vindr_pipeline/eval_auc.py \
  --labels_csv "$VINDR_DIR/Annotations/image_labels_test.csv" \
  --pred_csv outputs/image_predictions.csv \
  --out_csv outputs/auc_results.csv
```

### Localisation mAP

```bash
python scripts/vindr_pipeline/eval_map_simple.py \
  --gt_csv "$VINDR_DIR/Annotations/annotations_test.csv" \
  --pred_csv outputs/box_predictions.csv \
  --out_csv outputs/map_results_iou020.csv \
  --iou_threshold 0.20
```

Run the same command with `--iou_threshold 0.50` for the stricter overlap endpoint.

### FROC

```bash
python scripts/vindr_pipeline/eval_froc.py \
  --gt_csv "$VINDR_DIR/Annotations/annotations_test.csv" \
  --pred_csv outputs/box_predictions.csv \
  --out_csv outputs/froc_results_iou020.csv \
  --iou_threshold 0.20
```

### Pipeline smoke test

The dummy generator is for testing file formats and command wiring only. Never report its random predictions as a model result.

```bash
python scripts/vindr_pipeline/make_dummy_predictions.py \
  --gt_csv "$VINDR_DIR/Annotations/annotations_test.csv" \
  --out_csv outputs/dummy_predictions.csv \
  --seed 42

python scripts/vindr_pipeline/eval_map_simple.py \
  --gt_csv "$VINDR_DIR/Annotations/annotations_test.csv" \
  --pred_csv outputs/dummy_predictions.csv \
  --out_csv outputs/dummy_map.csv \
  --iou_threshold 0.20
```

## 10. Matched Global BCE control

The `scripts/global_bce` directory contains the protocol adapter used to stage and evaluate the matched Global BCE control. It expects private, verified training receipts and the frozen replay package from the HPC. Those inputs are not included here because they contain non-public paths, experiment artefacts and data references.

The public scripts document the engineering checks:

- source and protocol hashes must match the verified PAM run;
- the three seed identities must be present;
- the MIMIC training image count must match the recorded protocol;
- checkpoint selection must remain on the internal MIMIC macro-AUROC;
- the same VinDr/CheXpert manifests and decoder prior must be reused;
- paired bootstrap intervals are computed conditional on the fitted checkpoints.

See [`scripts/global_bce/README.md`](scripts/global_bce/README.md) for the private-input boundary and example command shape.

## 11. Reproducibility checklist

Before interpreting a result, record all of the following:

1. Dataset release and access date.
2. Exact Git commit (`git rev-parse HEAD`).
3. Image manifest hash and reference-box hash.
4. Model variant and random seed.
5. Checkpoint-selection split and threshold-selection split.
6. Candidate-box prior and one-box budget.
7. IoU threshold and resampling unit.
8. Whether the cohort is internal, pure external, or positive-image conditional.

Do not tune a threshold, geometry prior or model variant on the pure external VinDr-CXR test set. Any new external evaluation should be frozen before inspecting its outcome.

## 12. Engineering limitations

- The public repository contains evaluation and control components, not the private full training data or checkpoints.
- The decoder emits one box per finding and image, which limits bilateral or multi-region coverage.
- IoU 0.20 measures coarse placement; IoU 0.50 is substantially stricter.
- Positive-image conditional AP on an external cohort does not measure false alarms on finding-negative images by itself.
- The simple public mAP implementation is intended for transparent pipeline checks; use the thesis' frozen evaluator for headline comparisons.

## 13. Data, privacy and responsible use

Chest X-rays and report-derived labels are sensitive medical data. This repository intentionally excludes DICOM files, patient identifiers, label CSVs, model weights, cluster paths and credentials. Use the datasets only under their licences and institutional approvals. The code is an academic engineering artefact, not a clinical diagnostic system.

## 14. Citation

If you use the engineering utilities, cite the associated master's thesis and the relevant dataset/model papers. A machine-readable citation stub is provided in [`CITATION.cff`](CITATION.cff).

## License

MIT for the code in this repository. MIMIC-CXR, VinDr-CXR, pretrained BiomedCLIP weights and any external evaluation data remain subject to their own licences, access agreements and attribution requirements.
