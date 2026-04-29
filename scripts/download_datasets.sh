#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="${1:-data/raw}"

mkdir -p \
  "$ROOT_DIR/omat24/train" \
  "$ROOT_DIR/omat24/val" \
  "$ROOT_DIR/omat24_1m" \
  "$ROOT_DIR/salex/train" \
  "$ROOT_DIR/salex/val" \
  "$ROOT_DIR/mptrj"

fetch() {
  local url="$1"
  local out="$2"

  if [[ -s "$out" ]]; then
    echo "[skip] $out exists"
    return
  fi

  echo "[download] $out"
  wget \
    --continue \
    --tries=0 \
    --timeout=60 \
    --read-timeout=60 \
    --progress=dot:giga \
    -O "$out" \
    "$url"
}

echo "[info] writing datasets under $ROOT_DIR"
df -h "$ROOT_DIR" || true

# Small development split. This is useful before training on full OMat24.
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/251210/omat24_1M_251210.tar.gz" \
  "$ROOT_DIR/omat24_1m/omat24_1M_251210.tar.gz"

# Full OMat24 train split.
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-1000.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-1000.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-1000-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-1000-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-500.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-500.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-500-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-500-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-300.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-300.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-300-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-300-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/aimd-from-PBE-1000-npt.tar.gz" \
  "$ROOT_DIR/omat24/train/aimd-from-PBE-1000-npt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/aimd-from-PBE-1000-nvt.tar.gz" \
  "$ROOT_DIR/omat24/train/aimd-from-PBE-1000-nvt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/aimd-from-PBE-3000-npt.tar.gz" \
  "$ROOT_DIR/omat24/train/aimd-from-PBE-3000-npt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/aimd-from-PBE-3000-nvt.tar.gz" \
  "$ROOT_DIR/omat24/train/aimd-from-PBE-3000-nvt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/omat/train/rattled-relax.tar.gz" \
  "$ROOT_DIR/omat24/train/rattled-relax.tar.gz"

# Corrected full OMat24 validation split from 2024-12-20.
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-1000.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-1000.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-1000-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-1000-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-500.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-500.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-500-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-500-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-300.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-300.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-300-subsampled.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-300-subsampled.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/aimd-from-PBE-1000-npt.tar.gz" \
  "$ROOT_DIR/omat24/val/aimd-from-PBE-1000-npt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/aimd-from-PBE-1000-nvt.tar.gz" \
  "$ROOT_DIR/omat24/val/aimd-from-PBE-1000-nvt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/aimd-from-PBE-3000-npt.tar.gz" \
  "$ROOT_DIR/omat24/val/aimd-from-PBE-3000-npt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/aimd-from-PBE-3000-nvt.tar.gz" \
  "$ROOT_DIR/omat24/val/aimd-from-PBE-3000-nvt.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241220/omat/val/rattled-relax.tar.gz" \
  "$ROOT_DIR/omat24/val/rattled-relax.tar.gz"

# sAlex fine-tuning dataset.
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/sAlex/train.tar.gz" \
  "$ROOT_DIR/salex/train/train.tar.gz"
fetch \
  "https://dl.fbaipublicfiles.com/opencatalystproject/data/omat/241018/sAlex/val.tar.gz" \
  "$ROOT_DIR/salex/val/val.tar.gz"

# MPtrj v2 direct file URL from the Figshare API.
fetch \
  "https://ndownloader.figshare.com/files/41619375" \
  "$ROOT_DIR/mptrj/MPtrj_2022.9_full.json"

echo "[done] downloads complete"
du -sh "$ROOT_DIR"/* || true
