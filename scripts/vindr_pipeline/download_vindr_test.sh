#!/usr/bin/env bash
set -euo pipefail

OUT_DIR=${1:-}
if [[ -z "$OUT_DIR" ]]; then
  echo "Usage: bash scripts/download_vindr_test.sh /path/to/vindr_cxr"
  exit 1
fi

read -p "PhysioNet username: " PHYSIONET_USER

mkdir -p "$OUT_DIR"
cd "$OUT_DIR"

BASE_URL="https://physionet.org/files/vindr-cxr/1.0.0"

echo "Downloading VinDr-CXR Test folder..."
wget -r -N -c -np -nH --cut-dirs=3 \
  --user "$PHYSIONET_USER" --ask-password \
  -P "$OUT_DIR" \
  "$BASE_URL/Test/"

echo "Downloading test annotation CSVs..."
mkdir -p "$OUT_DIR/Annotations"
wget -N -c --user "$PHYSIONET_USER" --ask-password \
  -P "$OUT_DIR/Annotations" \
  "$BASE_URL/Annotations/annotations_test.csv"

wget -N -c --user "$PHYSIONET_USER" --ask-password \
  -P "$OUT_DIR/Annotations" \
  "$BASE_URL/Annotations/image_labels_test.csv"

echo "Done. Expected structure:"
find "$OUT_DIR" -maxdepth 2 -type f | head -20
