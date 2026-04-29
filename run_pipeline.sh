#!/bin/bash
# Full pipeline: metadata → images → RGBA → 3D
# Adjust CKPT_FLUX / CKPT_RMBG / CKPT_TRELLIS as needed.
set -e

CKPT_FLUX="/mnt/zsn/ckpts/FLUX.2-klein-4B"
CKPT_RMBG="/mnt/zsn/ckpts/RMBG-2.0"
CKPT_TRELLIS="/mnt/zsn/ckpts/TRELLIS.2-4B"

DIR="$(cd "$(dirname "$0")" && pwd)"

echo "=== Step 0: Generate metadata.json ==="
python "$DIR/classes.py" "$DIR/metadata.json"

echo "=== Step 1: Generate seed images via FLUX.2-klein ==="
python "$DIR/gen_images.py" \
    --meta     "$DIR/metadata.json" \
    --out_dir  "$DIR/seed_images" \
    --ckpt     "$CKPT_FLUX" \
    --steps    4 \
    --guidance 1.0 \
    --seed     2025

echo "=== Step 2: Remove backgrounds via RMBG-2.0 ==="
python "$DIR/remove_bg.py" \
    --in_dir   "$DIR/seed_images" \
    --out_dir  "$DIR/rgba_images" \
    --ckpt     "$CKPT_RMBG"

echo "=== Step 2.5: QA check RGBA images ==="
python "$DIR/qa_check.py" \
    --img_dir  "$DIR/rgba_images" \
    --out      "$DIR/qa_report.json"

echo "=== Step 3: Generate 3D GLBs via TRELLIS.2 ==="
python "$DIR/to_3d.py" \
    --meta         "$DIR/metadata.json" \
    --img_dir      "$DIR/rgba_images" \
    --out_dir      "$DIR/glb_outputs" \
    --ckpt         "$CKPT_TRELLIS" \
    --texture_size 2048 \
    --decimation   500000

echo "=== Pipeline complete ==="
ls -lh "$DIR/glb_outputs/" | tail -5
