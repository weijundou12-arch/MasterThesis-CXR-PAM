import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from box_utils import iou_xyxy


def evaluate_class(gt_df, pred_df, class_name, iou_threshold=0.3, fp_points=(0.5, 1, 2, 4, 8)):
    gt_c = gt_df[gt_df["class_name"] == class_name].copy()
    pred_c = pred_df[pred_df["class_name"] == class_name].copy()

    image_ids = sorted(set(gt_df["image_id"].astype(str)) | set(pred_df["image_id"].astype(str)))
    n_images = max(1, len(image_ids))
    n_gt = len(gt_c)
    if n_gt == 0:
        return {"class_name": class_name, "n_gt": 0, "n_pred": len(pred_c), "froc_mean": np.nan}

    pred_c = pred_c.sort_values("score", ascending=False)
    matched = set()
    tp, fp = 0, 0
    curve = []

    for _, pred in pred_c.iterrows():
        pbox = [pred.x_min, pred.y_min, pred.x_max, pred.y_max]
        candidates = gt_c[gt_c["image_id"].astype(str) == str(pred.image_id)]
        best_iou, best_idx = 0.0, None
        for idx, gt in candidates.iterrows():
            if idx in matched:
                continue
            gbox = [gt.x_min, gt.y_min, gt.x_max, gt.y_max]
            iou = iou_xyxy(pbox, gbox)
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        if best_iou >= iou_threshold and best_idx is not None:
            tp += 1
            matched.add(best_idx)
        else:
            fp += 1
        sensitivity = tp / n_gt
        fp_per_image = fp / n_images
        curve.append((fp_per_image, sensitivity))

    sensitivities = []
    for point in fp_points:
        vals = [sens for fp_i, sens in curve if fp_i <= point]
        sensitivities.append(max(vals) if vals else 0.0)

    result = {
        "class_name": class_name,
        "n_gt": n_gt,
        "n_pred": len(pred_c),
        "iou_threshold": iou_threshold,
        "froc_mean": float(np.mean(sensitivities)),
    }
    for point, sens in zip(fp_points, sensitivities):
        result[f"sens_at_{point}_fp_per_image"] = float(sens)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_csv", required=True)
    parser.add_argument("--pred_csv", required=True, help="CSV with image_id,class_name,score,x_min,y_min,x_max,y_max")
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--iou_threshold", type=float, default=0.3)
    args = parser.parse_args()

    gt = pd.read_csv(args.gt_csv)
    pred = pd.read_csv(args.pred_csv)
    required = {"image_id", "class_name", "score", "x_min", "y_min", "x_max", "y_max"}
    if not required.issubset(pred.columns):
        raise ValueError(f"pred_csv must contain columns: {required}")

    classes = sorted(set(gt["class_name"].dropna()) & set(pred["class_name"].dropna()))
    results = [evaluate_class(gt, pred, c, args.iou_threshold) for c in classes]
    out = pd.DataFrame(results)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
