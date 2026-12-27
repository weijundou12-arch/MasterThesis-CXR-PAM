#!/usr/bin/env python3
"""Evaluate the Global BCE control under the locked November localisation protocol."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True

PHASES = {"vindr-test": (3000, 3000), "chex-test": (518, 500)}
CONTROL = "GLOBAL_BCE"
PAM = "MIL_COS"
SEEDS = (20261016, 20261017, 20261018)
THRESHOLDS = (0.2, 0.5)
PRIOR = 0.65
DRAWS = 2000
BOOTSTRAP_SEED = 20261122
CHECKPOINT_SELECTION = "MIMIC val global macro AUROC"
TRAINING_IMAGES = 237954


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_archive(package, work):
    sys.path.insert(0, str(package / "scripts"))
    import replay_november_results as archive
    import inference

    if archive.ROOT.resolve() != package or Path(inference.__file__).parent.resolve() != archive.SOURCE.resolve():
        raise ValueError("Loaded a different November replay package.")
    original = archive.original
    lock_file = archive.RECORDED_LOCK
    lock = read_json(lock_file)
    design = original.DESIGN
    plan = {key: lock[key] for key in ("design_sha256", "source_sha256", "variants")}
    if (original.sha(archive.SOURCE / "protocol.json") != plan["design_sha256"]
            or original.code_hash() != plan["source_sha256"]
            or read_json(work / "validation_plan.json") != plan
            or original.load_frozen(work, plan) != lock):
        raise ValueError("The saved November protocol and freeze do not match the recorded run.")
    if (lock["selected_variant"] != PAM or lock["selected_prior"] != PRIOR
            or tuple(design["seeds"]) != SEEDS or tuple(design["test_iou"]) != THRESHOLDS
            or design["primary_iou"] != THRESHOLDS[0] or design["output_budget_per_image_finding"] != 1):
        raise ValueError("The reported selection, seeds, endpoints or output budget differ.")
    return archive, inference, lock


def load_inputs(archive, work, stage, bce):
    original, paired = archive.original, archive.paired
    saved = work / stage
    observer, _, _ = paired.PHASES[stage]
    manifest_file = saved / "manifest.csv"
    reference_file = saved / f"reference_{observer}.csv"
    metrics_file = saved / "per_finding_by_seed_and_reader.csv"
    files = [manifest_file, reference_file, metrics_file]
    images = archive.read_csv(manifest_file)
    ids = images.image_id.tolist()
    if (len(ids) != PHASES[stage][0] or len(set(ids)) != len(ids)
            or images.image_id.isna().any() or images.image_id.str.strip().eq("").any()):
        raise ValueError(f"Invalid frozen image manifest for {stage}.")
    for row in images.itertuples(index=False):
        path = Path(row.image_path)
        info = path.stat()
        if (not path.is_file() or info.st_size != row.size or info.st_mtime_ns != row.mtime_ns
                or stage == "vindr-test" and path.suffix.lower() not in (".dcm", ".dicom")):
            raise ValueError(f"A source image differs from the frozen manifest: {row.image_id}.")
    if stage == "vindr-test":
        validation_ids = archive.read_csv(work / "validate/manifest.csv").image_id
        if set(ids).intersection(validation_ids):
            raise ValueError("VinDr validation and test image IDs overlap.")
    units, n_units = paired.unit_index(ids, stage)
    if n_units != PHASES[stage][1]:
        raise ValueError(f"The recorded resampling unit count for {stage} differs.")
    reference = archive.read_csv(reference_file)
    paired.check_boxes(reference, set(ids), original.FINDINGS)
    cohort = archive.Cohort(stage, images, {observer: reference})

    pam_boxes, pam_rows = {}, []
    expected_metrics = archive.read_csv(metrics_file)
    for seed in SEEDS:
        run = f"{PAM}_seed{seed}"
        path = saved / f"{run}_prior{PRIOR:g}_top1.csv"
        files.append(path)
        boxes = archive.read_csv(path)
        paired.check_boxes(boxes, set(ids), original.FINDINGS, predictions=True)
        pam_boxes[run] = boxes
        pam_rows.extend(original.per_class(cohort, boxes, run, PRIOR, THRESHOLDS))
    pam_rows = pd.DataFrame(pam_rows)
    archive.same_table(pam_rows, expected_metrics.loc[expected_metrics.run.isin(pam_boxes)],
                       ["observer", "run", "prior", "finding", "iou"], f"saved {stage} PAM metrics")

    model_protocol = bce / "MODEL_PROTOCOL.json"
    model_hash = original.sha(model_protocol)
    if model_hash != original.sha(archive.ROOT / "configs/training_20261017/MODEL_PROTOCOL.json"):
        raise ValueError("Control must use the original MODEL_PROTOCOL.json byte for byte.")
    model_spec = read_json(model_protocol)
    control_protocol_file = bce / "CONTROL_PROTOCOL.json"
    control_protocol = read_json(control_protocol_file)
    config_file = bce / "config.json"
    config = read_json(config_file)
    config_hash = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"),
                                           allow_nan=False).encode()).hexdigest()
    if (config_hash != control_protocol["control_config_sha256"]
            or config["source_hash"] != control_protocol["control_source_sha256"]
            or control_protocol.get("checkpoint_selection") != CHECKPOINT_SELECTION
            or tuple(config["seeds"]) != SEEDS
            or config["tasks"] != [dict(variant=CONTROL, seed=seed) for seed in SEEDS]):
        raise ValueError("The control configuration differs from the staged training protocol.")
    checkpoints = {}
    for seed in SEEDS:
        run = f"{CONTROL}_seed{seed}"
        file = bce / run / "BEST.pt"
        receipt_file = bce / run / "TRAIN_COMPLETE.json"
        receipt = read_json(receipt_file)
        identity = receipt.get("identity", {})
        if (receipt.get("training_complete") is not True
                or receipt.get("checkpoint_selection") != CHECKPOINT_SELECTION
                or receipt.get("frozen_parameters_unchanged") is not True
                or receipt.get("epochs") != 2 or receipt.get("training_images") != TRAINING_IMAGES
                or receipt.get("best_epoch") not in (1, 2)
                or identity.get("variant") != CONTROL or identity.get("seed") != seed
                or identity.get("config_sha256") != config_hash
                or identity.get("source_hash") != control_protocol["control_source_sha256"]
                or identity.get("model_protocol_sha256") != model_hash
                or identity.get("data_identity") != model_spec["full_training_data_identity"]
                or identity.get("initial_parameter_sha256") != model_spec["initial_parameter_sha256"]):
            raise ValueError(f"Invalid matched-training receipt for {run}.")
        checkpoints[run] = original.sha(file)
        files.append(receipt_file)
    if len(set(checkpoints.values())) != len(SEEDS):
        raise ValueError("Control checkpoint files must be distinct across the three seeds.")
    files.extend([model_protocol, control_protocol_file, config_file])
    hashes = {str(file): original.sha(file) for file in files}
    return cohort, pam_boxes, pam_rows, checkpoints, hashes, units, n_units


def score_comparison(paired, stage, reference, tables, per_finding, findings, units, n_units):
    observer, endpoint, unit_label = paired.PHASES[stage]
    runs = [f"{variant}_seed{seed}" for variant in (CONTROL, PAM) for seed in SEEDS]
    panels = [
        [paired.prepare_finding(reference, tables[run], units, n_units, finding, stage == "chex-test")
         for finding in findings]
        for run in runs
    ]

    def replay(weights):
        return np.array([[[panel.average_precision(weights, threshold) for threshold in THRESHOLDS]
                          for panel in model] for model in panels])

    point = replay(np.ones((1, n_units), dtype=np.int64))[..., 0]
    paired.verify_report(per_finding, point, runs, findings, THRESHOLDS, endpoint, observer, PRIOR)
    point_macro = point.mean(axis=1)
    control, pam = np.split(point_macro, 2)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    probabilities = np.full(n_units, 1 / n_units)
    deltas = []
    for start in range(0, DRAWS, 64):
        weights = rng.multinomial(n_units, probabilities, size=min(64, DRAWS - start))
        draw_control, draw_pam = np.split(replay(weights).mean(axis=1), 2)
        deltas.append((draw_pam - draw_control).mean(axis=0))
    bootstrap = np.concatenate(deltas, axis=1)
    rows = []
    for index, threshold in enumerate(THRESHOLDS):
        valid = bootstrap[index, np.isfinite(bootstrap[index])]
        if len(valid) < 0.95 * DRAWS:
            raise ValueError(f"Insufficient valid bootstrap draws at IoU {threshold}: {len(valid)}.")
        lo, hi = np.percentile(valid, [2.5, 97.5])
        seed_differences = pam[:, index] - control[:, index]
        rows.append(dict(cohort=stage, endpoint=endpoint, iou=threshold, images=len(units),
                         resampling_unit=unit_label, resampling_units=n_units, paired_seeds=len(SEEDS),
                         global_bce_mean_ap=control[:, index].mean(), global_bce_sd_ap=control[:, index].std(ddof=1),
                         pam_mean_ap=pam[:, index].mean(), pam_sd_ap=pam[:, index].std(ddof=1),
                         pam_minus_global_bce_pp=100 * seed_differences.mean(),
                         paired_seed_sd_pp=100 * seed_differences.std(ddof=1),
                         ci95_low_pp=100 * lo, ci95_high_pp=100 * hi, valid_draws=len(valid),
                         requested_draws=DRAWS, bootstrap_seed=BOOTSTRAP_SEED))
    return pd.DataFrame(rows)


def write_csv(table, path):
    temporary = path.with_suffix(".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)


def evaluate(args, archive, inference, lock, inputs):
    original, paired = archive.original, archive.paired
    cohort, tables, pam, checkpoints, hashes, units, n_units = inputs
    folder = args.output / args.stage
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "evaluation.lock").open("a") as mutex:
        fcntl.flock(mutex, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = dict(phase=args.stage, original_freeze=lock, input_sha256=hashes,
                    evaluator_sha256=original.sha(Path(__file__)), bootstrap_draws=DRAWS,
                    paired_code_sha256=original.sha(Path(paired.__file__)),
                    bootstrap_seed=BOOTSTRAP_SEED, control_checkpoint_sha256=checkpoints,
                    primary_iou=THRESHOLDS[0], evaluated_ious=list(THRESHOLDS), prior=PRIOR,
                    selection_on_localisation_outputs=False, output_budget=1,
                    comparison="PAM minus Global BCE at each matched seed, averaged over three seeds",
                    interval_scope="paired input-unit resampling conditional on these fitted checkpoints")
        plan_file = folder / "CONTROL_EVALUATION_PLAN.json"
        complete_file = folder / "CONTROL_EVALUATION_COMPLETE.json"
        original.writes_once(plan_file, plan)
        plan_hash = original.sha(plan_file)
        if complete_file.is_file():
            completed = read_json(complete_file)
            if (completed["plan_sha256"] != plan_hash or not completed["complete"]
                    or any(original.sha(folder / name) != digest
                           for name, digest in completed["output_sha256"].items())):
                raise ValueError(f"Completed control output differs: {folder}.")
            print(f"Verified completed control output: {folder}", flush=True)
            return
        design = dict(original.DESIGN, archive_checkpoint_sha256=checkpoints)
        archived_parser = inference.variant_seed

        def parse_control(run):
            if run in checkpoints:
                return CONTROL, int(run.rsplit("seed", 1)[-1])
            return archived_parser(run)

        control_rows = []
        # The archived GAR uses the native global cosine margin for every variant. Its
        # incidental diagnostic patch scores also use cosine for every non-DOT variant.
        with patch.object(inference, "variant_seed", parse_control), patch.object(original, "variant_seed", parse_control):
            for run in checkpoints:
                maps, logits = inference.run_inference(cohort.images, run, args.bce_output, design, folder / f"{run}.npz")
                boxes = inference.decode_one_box(cohort.images.image_id.tolist(), original.FINDINGS, maps, logits, PRIOR)
                paired.check_boxes(boxes, units, original.FINDINGS, predictions=True)
                write_csv(boxes, folder / f"{run}_prior{PRIOR:g}_top1.csv")
                tables[run] = boxes
                control_rows.extend(original.per_class(cohort, boxes, run, PRIOR, THRESHOLDS))
                del maps, logits
        per_finding = pd.concat([pam, pd.DataFrame(control_rows)], ignore_index=True)
        reference = next(iter(cohort.references.values()))
        bootstrap = score_comparison(paired, args.stage, reference, tables, per_finding,
                                     original.FINDINGS, units, n_units)
        macro_fields = ["AP", "mean_best_iou", "corloc", *(col for col in per_finding if col.startswith("FROC@"))]
        per_seed = per_finding.groupby(["variant", "run", "prior", "iou"], as_index=False)[macro_fields].mean()
        reports = {
            "per_finding_by_seed.csv": per_finding,
            "macro_by_seed.csv": per_seed,
            "paired_macro_ap.csv": bootstrap,
        }
        for name, table in reports.items():
            write_csv(table, folder / name)
        output_files = list(reports) + [f"{run}{suffix}" for run in checkpoints
                                        for suffix in (".npz", f"_prior{PRIOR:g}_top1.csv")]
        original.writes_once(complete_file, {"complete": True, "plan_sha256": plan_hash,
                                             "output_sha256": {name: original.sha(folder / name)
                                                               for name in output_files}})
        print(bootstrap.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-package", type=Path, required=True, help="Unpacked Replay v2 package directory")
    parser.add_argument("--paper-runs", type=Path, required=True, help="Original November paper_runs on TinyX")
    parser.add_argument("--bce-output", type=Path, required=True, help="Completed matched Global BCE training directory")
    parser.add_argument("--stage", choices=PHASES, required=True)
    parser.add_argument("--output", type=Path, help="Separate output root for the control evaluation")
    parser.add_argument("--check", action="store_true", help="Check inputs without creating outputs or using CUDA")
    args = parser.parse_args()
    for name in ("replay_package", "paper_runs", "bce_output"):
        setattr(args, name, getattr(args, name).expanduser().resolve(strict=True))
    if not args.check:
        if args.output is None:
            parser.error("--output is required for evaluation.")
        args.output = args.output.expanduser().resolve()
        for source in (args.replay_package, args.paper_runs, args.bce_output):
            if args.output.is_relative_to(source) or source.is_relative_to(args.output):
                parser.error("The output root must be separate from all input roots.")
    os.umask(0o077)
    archive, inference, lock = load_archive(args.replay_package, args.paper_runs)
    inputs = load_inputs(archive, args.paper_runs, args.stage, args.bce_output)
    print(f"{args.stage}: verified {PHASES[args.stage][0]} images, three saved PAM outputs and three control receipts.",
          flush=True)
    if not args.check:
        evaluate(args, archive, inference, lock, inputs)


if __name__ == "__main__":
    main()
