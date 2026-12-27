import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from box_utils import average_precision_from_pr, iou_xyxy


def ap_for_class(gt_df, pred_df, class_name, iou_threshold=0.3):
    gt_c = gt_df[gt_df["class_name"] == class_name].copy()
    pred_c = pred_df[pred_df["class_name"] == class_name].copy().sort_values("score", ascending=False)
    n_gt = len(gt_c)
    if n_gt == 0:
        return np.nan, 0, len(pred_c)

    matched = set()
    tp_list, fp_list = [], []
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
            tp_list.append(1)
            fp_list.append(0)
            matched.add(best_idx)
        else:
            tp_list.append(0)
            fp_list.append(1)

    if not tp_list:
        return 0.0, n_gt, 0

    tp_cum = np.cumsum(tp_list)
    fp_cum = np.cumsum(fp_list)
    recalls = tp_cum / n_gt
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1)
    ap = average_precision_from_pr(recalls, precisions)
    return ap, n_gt, len(pred_c)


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
    rows = []
    for c in classes:
        ap, n_gt, n_pred = ap_for_class(gt, pred, c, args.iou_threshold)
        rows.append({"class_name": c, "AP": ap, "n_gt": n_gt, "n_pred": n_pred, "iou_threshold": args.iou_threshold})

    out = pd.DataFrame(rows)
    mAP = out["AP"].mean(skipna=True)
    out.loc[len(out)] = {"class_name": "mAP", "AP": mAP, "n_gt": out["n_gt"].sum(), "n_pred": out["n_pred"].sum(), "iou_threshold": args.iou_threshold}

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(out)
    print(f"Saved: {args.out_csv}")


if __name__ == "__main__":
    main()
