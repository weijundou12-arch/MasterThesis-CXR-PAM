# Matched Global BCE control

`prepare_global_bce.py` stages a matched control from an already verified PAM run. `evaluate_global_bce.py` replays that control under the frozen one-box GAR decoder and computes seed-matched PAM-minus-Global-BCE differences.

The control keeps the following fixed: BiomedCLIP initialisation, report labels and validity masks, class weights, trainable layers, preprocessing, optimiser, two epochs, three random seeds, checkpoint selection on the internal MIMIC macro-AUROC, image manifests, references and decoder prior. The optimisation change is only the objective: weighted BCE on the native global image–text margin instead of patch top-k pooling.

The scripts expect the private replay package and training receipts produced on the HPC. Those inputs are deliberately not included in this repository. Invoke the scripts only after replacing the example paths with your own local or cluster paths:

```bash
python scripts/global_bce/prepare_global_bce.py \
  --original-output /path/to/verified_pam_run \
  --source /path/to/verified_pam_run/source \
  --output /path/to/global_bce_run
```

The evaluator verifies the frozen protocol before writing paired AP tables. It does not download data, contain credentials, or publish checkpoints.
