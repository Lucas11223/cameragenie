#!/usr/bin/env bash
# scripts/download_cct20.sh
# Download CCT20 (Caltech Camera Traps ECCV18 subset, 1024px-wide images) from
# the LILA public Google Cloud bucket into Google Drive. Run inside Colab
# after mounting Drive. Takes ~10-20 min; needs ~6.5 GB free on Drive.
#
# Usage:  bash scripts/download_cct20.sh /content/drive/MyDrive/cameragenie/data
set -euo pipefail

DEST="${1:-/content/drive/MyDrive/cameragenie/data}"
BASE="https://storage.googleapis.com/public-datasets-lila/caltechcameratraps"
mkdir -p "$DEST"

# 1) Annotations + official splits (3 MB): train, cis_val, cis_test, trans_val, trans_test
if [ ! -f "$DEST/eccv_18_annotations.tar.gz" ]; then
  wget -q --show-progress -O "$DEST/eccv_18_annotations.tar.gz.part" "$BASE/eccv_18_annotations.tar.gz"
  mv "$DEST/eccv_18_annotations.tar.gz.part" "$DEST/eccv_18_annotations.tar.gz"
fi
tar -xzf "$DEST/eccv_18_annotations.tar.gz" -C "$DEST"

# 2) Images, resized to 1024px wide (6.5 GB, ~57k jpgs). Kept as ONE tar on
#    Drive: Drive is slow with tens of thousands of small files, so each Colab
#    session extracts it to fast local disk instead (see setup notebook).
if [ ! -f "$DEST/eccv_18_all_images_sm.tar.gz" ]; then
  # -c resumes a partial download if Colab disconnects
  wget -c -q --show-progress -O "$DEST/eccv_18_all_images_sm.tar.gz.part" "$BASE/eccv_18_all_images_sm.tar.gz"
  mv "$DEST/eccv_18_all_images_sm.tar.gz.part" "$DEST/eccv_18_all_images_sm.tar.gz"
fi

echo "Checking MD5 (expected 8143c17aa2a12872b66f284ff211531f) ..."
md5sum "$DEST/eccv_18_all_images_sm.tar.gz"
ls -lh "$DEST"
