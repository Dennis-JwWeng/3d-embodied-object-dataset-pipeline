#!/bin/bash
# Multi-GPU parallel pipeline launcher
# Step 1: FLUX.2-klein  → pipeline_server env, GPU 0-7, 125 classes each
# Step 2: RMBG-2.0      → pipeline_server env, GPU 0-3 (fast, split 500/500)
# Step 3: TRELLIS.2-4B  → trellis2 env,        GPU 0-7, 125 classes each
set -e

DIR="$(cd "$(dirname "$0")" && pwd)"
META="$DIR/metadata.json"
SEED_DIR="$DIR/seed_images"
RGBA_DIR="$DIR/rgba_images"
GLB_DIR="$DIR/glb_outputs"
LOG_DIR="$DIR/logs"

PYTHON_FLUX="/root/miniconda3/envs/pipeline_server/bin/python"
PYTHON_TRELLIS="/mnt/zsn/3dobject/envs/trellis2/bin/python"

CKPT_FLUX="/mnt/zsn/ckpts/FLUX.2-klein-9B"
CKPT_RMBG="/mnt/zsn/ckpts/RMBG-2.0"
CKPT_TRELLIS="/mnt/zsn/ckpts/TRELLIS.2-4B"

N_GPU=8
TOTAL=1000
PER_GPU=$((TOTAL / N_GPU))   # 125

mkdir -p "$SEED_DIR" "$RGBA_DIR" "$GLB_DIR" "$LOG_DIR"

# ──────────────────────────────────────────────────────────────────────────────
# Step 0: generate metadata if missing
# ──────────────────────────────────────────────────────────────────────────────
if [ ! -f "$META" ]; then
    echo "=== Generating metadata.json ==="
    $PYTHON_FLUX "$DIR/classes.py" "$META"
fi

# ──────────────────────────────────────────────────────────────────────────────
# Step 1: FLUX image generation  (8 GPU workers in parallel)
# ──────────────────────────────────────────────────────────────────────────────
echo "=== Step 1: FLUX.2-klein image generation (8x GPU) ==="
FLUX_PIDS=()
for GPU in $(seq 0 $((N_GPU-1))); do
    START=$((GPU * PER_GPU))
    END=$((START + PER_GPU))
    LOG="$LOG_DIR/flux_gpu${GPU}.log"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON_FLUX "$DIR/gen_images_worker.py" \
        --meta "$META" --out_dir "$SEED_DIR" \
        --ckpt "$CKPT_FLUX" \
        --start $START --end $END \
        --steps 6 --guidance 1.0 --seed 2025 \
        > "$LOG" 2>&1 &
    FLUX_PIDS+=($!)
    echo "  GPU $GPU → classes $START-$END (pid $!)"
done

echo "  Waiting for all FLUX workers..."
for pid in "${FLUX_PIDS[@]}"; do wait $pid || echo "  Warning: pid $pid exited non-zero"; done
echo "  FLUX done. Seed images: $(ls $SEED_DIR/*.png 2>/dev/null | wc -l)"

# ──────────────────────────────────────────────────────────────────────────────
# Step 2: RMBG background removal  (4 GPU workers, 250 each)
# ──────────────────────────────────────────────────────────────────────────────
echo "=== Step 2: RMBG-2.0 background removal (4x GPU) ==="
RMBG_PIDS=()
for GPU in 0 1 2 3; do
    START=$((GPU * 250))
    END=$((START + 250))
    LOG="$LOG_DIR/rmbg_gpu${GPU}.log"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON_FLUX "$DIR/remove_bg_worker.py" \
        --in_dir "$SEED_DIR" --out_dir "$RGBA_DIR" \
        --ckpt "$CKPT_RMBG" \
        --start $START --end $END \
        > "$LOG" 2>&1 &
    RMBG_PIDS+=($!)
    echo "  GPU $GPU → images $START-$END (pid $!)"
done

echo "  Waiting for all RMBG workers..."
for pid in "${RMBG_PIDS[@]}"; do wait $pid || echo "  Warning: pid $pid exited non-zero"; done
echo "  RMBG done. RGBA images: $(ls $RGBA_DIR/*.png 2>/dev/null | wc -l)"

# ──────────────────────────────────────────────────────────────────────────────
# Step 3: TRELLIS.2 3D generation  (8 GPU workers in parallel)
# ──────────────────────────────────────────────────────────────────────────────
echo "=== Step 3: TRELLIS.2-4B 3D generation (8x GPU) ==="
T3D_PIDS=()
for GPU in $(seq 0 $((N_GPU-1))); do
    START=$((GPU * PER_GPU))
    END=$((START + PER_GPU))
    LOG="$LOG_DIR/trellis_gpu${GPU}.log"
    CUDA_VISIBLE_DEVICES=$GPU $PYTHON_TRELLIS "$DIR/to_3d_worker.py" \
        --meta "$META" \
        --img_dir "$RGBA_DIR" --out_dir "$GLB_DIR" \
        --ckpt "$CKPT_TRELLIS" \
        --start $START --end $END \
        --texture_size 2048 --decimation 500000 \
        > "$LOG" 2>&1 &
    T3D_PIDS+=($!)
    echo "  GPU $GPU → classes $START-$END (pid $!)"
done

echo "  Waiting for all TRELLIS workers..."
for pid in "${T3D_PIDS[@]}"; do wait $pid || echo "  Warning: pid $pid exited non-zero"; done
echo "  3D done. GLB files: $(ls $GLB_DIR/*.glb 2>/dev/null | wc -l)"

# ──────────────────────────────────────────────────────────────────────────────
# Final summary
# ──────────────────────────────────────────────────────────────────────────────
echo ""
echo "=== Pipeline complete ==="
echo "  seed_images/  : $(ls $SEED_DIR/*.png  2>/dev/null | wc -l) PNG"
echo "  rgba_images/  : $(ls $RGBA_DIR/*.png  2>/dev/null | wc -l) RGBA PNG"
echo "  glb_outputs/  : $(ls $GLB_DIR/*.glb   2>/dev/null | wc -l) GLB"
echo "  logs/         : $LOG_DIR"
