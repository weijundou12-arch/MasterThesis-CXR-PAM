import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--pred_csv", required=True, help="CSV with image_id,class_name,score")
    parser.add_argument("--out_csv", required=True)
    args = parser.parse_args()

    labels = pd.read_csv(args.labels_csv)
    preds = pd.read_csv(args.pred_csv)

    required = {"image_id", "class_name", "score"}
    if not required.issubset(preds.columns):
        raise ValueError(f"pred_csv must contain columns: {required}")

    results = []
    for class_name, group in preds.groupby("class_name"):
        # Flexible label loading: either class_name column exists in labels, or use box-derived positives externally.
        if class_name not in labels.columns:
            print(f"Skip {class_name}: column not found in labels_csv")
            continue
        merged = group.merge(labels[["image_id", class_name]], on="image_id", how="inner")
        y_true = merged[class_name].astype(int)
        y_score = merged["score"].astype(float)
        if y_true.nunique() < 2:
            auc = float("nan")
        else:
            auc = roc_auc_score(y_true, y_score)
        results.append({"class_name": class_name, "n": len(merged), "auc": auc})

    out = pd.DataFrame(results)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
