import argparse
from pathlib import Path

import pandas as pd


def parse_label_vector(row: pd.Series):
    # image_labels_test.csv in VinDr-CXR may contain one column per label or a labels field,
    # depending on preprocessing. This function keeps the script flexible.
    return row.to_dict()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--vindr_dir", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--findings", default="Cardiomegaly,Pleural effusion,Pneumothorax")
    args = parser.parse_args()

    root = Path(args.vindr_dir)
    test_dir = root / "Test"
    ann_path = root / "Annotations" / "annotations_test.csv"
    label_path = root / "Annotations" / "image_labels_test.csv"

    ann = pd.read_csv(ann_path)
    labels = pd.read_csv(label_path)
    findings = [x.strip() for x in args.findings.split(",") if x.strip()]

    image_ids = sorted({p.stem for p in test_dir.glob("*.dicom")})
    manifest = pd.DataFrame({
        "image_id": image_ids,
        "image_path": [str(test_dir / f"{image_id}.dicom") for image_id in image_ids],
    })

    # Add one binary column per target finding based on bounding-box annotations.
    for finding in findings:
        pos_ids = set(ann.loc[ann["class_name"] == finding, "image_id"].astype(str))
        manifest[f"has_box_{finding}"] = manifest["image_id"].astype(str).isin(pos_ids).astype(int)

    # Attach image-level labels if columns match.
    if "image_id" in labels.columns:
        labels = labels.copy()
        labels["image_id"] = labels["image_id"].astype(str)
        manifest = manifest.merge(labels, on="image_id", how="left", suffixes=("", "_labelcsv"))

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(out, index=False)

    print(f"Saved manifest: {out}")
    print(f"Shape: {manifest.shape}")
    for finding in findings:
        col = f"has_box_{finding}"
        print(f"{finding}: {manifest[col].sum()} positive images with boxes")


if __name__ == "__main__":
    main()
