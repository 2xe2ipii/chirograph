#!/usr/bin/env bash
# Fetches BHSig260 (authors' Google Drive) and CEDAR (Hugging Face mirror; the official
# site's certificate has expired). Both are research datasets: check their terms before
# any other use, and don't redistribute them.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .data/raw
[ -f .data/raw/BHSig260.zip ] || uv run gdown 0B29vNACcjvzVc1RfVkg5dUh2b1E -O .data/raw/BHSig260.zip
[ -f .data/raw/cedar.zip ] || curl -fL -o .data/raw/cedar.zip \
  "https://huggingface.co/datasets/SignatureDetectionGroups/signature-verification-data/resolve/main/cedardataset.zip"
uv run python -m chirograph.data
