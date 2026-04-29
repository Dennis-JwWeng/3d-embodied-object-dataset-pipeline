#!/bin/bash
# Real-time pipeline progress monitor
DIR="$(cd "$(dirname "$0")" && pwd)"
LOG_DIR="$DIR/logs"
SEED_DIR="$DIR/seed_images"
RGBA_DIR="$DIR/rgba_images"
GLB_DIR="$DIR/glb_outputs"

while true; do
    clear
    echo "=============================== DATASET GEN MONITOR ==============================="
    echo "Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo ""
    echo "Progress:"
    printf "  seed_images : %4d / 1000\n" "$(ls $SEED_DIR/*.png  2>/dev/null | wc -l)"
    printf "  rgba_images : %4d / 1000\n" "$(ls $RGBA_DIR/*.png  2>/dev/null | wc -l)"
    printf "  glb_outputs : %4d / 1000\n" "$(ls $GLB_DIR/*.glb   2>/dev/null | wc -l)"
    echo ""
    echo "GPU usage:"
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total \
               --format=csv,noheader | awk -F',' '{printf "  GPU %s  util:%s  mem:%s/%s\n",$1,$2,$3,$4}'
    echo ""
    echo "Recent FLUX logs (last line per GPU):"
    for f in $LOG_DIR/flux_gpu*.log; do
        [ -f "$f" ] || continue
        gpu=$(basename $f .log | sed 's/flux_gpu//')
        last=$(tail -1 "$f" 2>/dev/null)
        printf "  GPU%s: %s\n" "$gpu" "$last"
    done
    echo ""
    echo "Recent TRELLIS logs (last line per GPU):"
    for f in $LOG_DIR/trellis_gpu*.log; do
        [ -f "$f" ] || continue
        gpu=$(basename $f .log | sed 's/trellis_gpu//')
        last=$(tail -1 "$f" 2>/dev/null)
        printf "  GPU%s: %s\n" "$gpu" "$last"
    done
    echo "=================================================================================="
    sleep 10
done
