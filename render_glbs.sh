#!/bin/bash
# Render every GLB under glb_outputs to PNGs (front/back/left/right) via Blender.
# Usage: ./render_glbs.sh [out_dir] [-- script args...]
# Example: ./render_glbs.sh /tmp/r -- --max_files 3
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="$DIR/glb_renders"
if [[ $# -gt 0 && "$1" != --* ]]; then
  OUT="$1"
  shift
fi
exec blender -b -P "$DIR/render_glb_views.py" -- --glb_dir "$DIR/glb_outputs" --out_dir "$OUT" "$@"
