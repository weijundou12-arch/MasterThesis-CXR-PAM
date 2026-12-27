import argparse
import json
from pathlib import Path

import pandas as pd
import pydicom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vindr_dir", required=True, help="Path to VinDr-CXR root directory")
    parser.add_argument("--out_json", default=None, help="Optional path to save summary JSON")
    args = parser.parse_args()

    root = Path(args.vindr_dir)
    test_dir = root / "Test"
    ann_path = root / "Annotations" / "annotations_test.csv"
    label_path = root / "Annotations" / "image_labels_test.csv"

    required = [test_dir, ann_path, label_path]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    dicoms = sorted(test_dir.glob("*.dicom"))
    ann = pd.read_csv(ann_path)
    labels = pd.read_csv(label_path)

    expected_ann_cols = {"image_id", "class_name", "x_min", "y_min", "x_max", "y_max"}
    missing_ann_cols = sorted(expected_ann_cols - set(ann.columns))

    sample_info = {}
    if dicoms:
        ds = pydicom.dcmread(str(dicoms[0]))
        sample_info = {
            "sample_file": dicoms[0].name,
            "rows": int(getattr(ds, "Rows", -1)),
            "columns": int(getattr(ds, "Columns", -1)),
            "photometric_interpretation": str(getattr(ds, "PhotometricInterpretation", "NA")),
        }
        try:
            sample_info["pixel_array_shape"] = list(ds.pixel_array.shape)
        except Exception as e:
            sample_info["pixel_array_error"] = str(e)

    summary = {
        "vindr_dir": str(root),
        "n_test_dicoms": len(dicoms),
        "annotations_test_shape": list(ann.shape),
        "image_labels_test_shape": list(labels.shape),
        "annotation_columns": ann.columns.tolist(),
        "label_columns": labels.columns.tolist(),
        "missing_expected_annotation_columns": missing_ann_cols,
        "unique_local_findings": sorted(ann["class_name"].dropna().unique().tolist()) if "class_name" in ann.columns else [],
        "sample_dicom": sample_info,
    }

    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
