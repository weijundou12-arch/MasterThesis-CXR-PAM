"""Create dummy prediction files only for testing the evaluation pipeline.
Do not report these numbers as model results.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_csv", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    gt = pd.read_csv(args.gt_csv)
    rows = []
    for _, r in gt.iterrows():
        jitter = rng.normal(0, 10, size=4)
        rows.append({
            "image_id": r.image_id,
            "class_name": r.class_name,
            "score": float(rng.uniform(0.5, 1.0)),
            "x_min": max(0, float(r.x_min) + jitter[0]),
            "y_min": max(0, float(r.y_min) + jitter[1]),
            "x_max": max(0, float(r.x_max) + jitter[2]),
            "y_max": max(0, float(r.y_max) + jitter[3]),
        })
    out = pd.DataFrame(rows)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    print(f"Saved dummy predictions: {args.out_csv}")


if __name__ == "__main__":
    main()
