"""
TRELLIS.2 batch 3D generation worker.

Example:
    CUDA_VISIBLE_DEVICES=0 python to_3d_worker.py \
        --meta metadata_instances/shard_000001.jsonl \
        --img_dir rgba_images --out_dir glb_outputs --start 0 --end 12500
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

_SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPT_DIR))
from dataset_io import load_records, output_path, record_id, record_name, slice_records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", required=True, help="metadata.json or instance shard .jsonl")
    parser.add_argument("--img_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--trellis_root", default=str(_SCRIPT_DIR.parent / "TRELLIS.2"))
    parser.add_argument("--ckpt", default="/mnt/zsn/ckpts/TRELLIS.2-4B")
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--texture_size", type=int, default=2048)
    parser.add_argument("--decimation", type=int, default=1_000_000)
    parser.add_argument("--remesh", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    original_cwd = Path.cwd()
    meta_path = (original_cwd / args.meta).resolve() if not Path(args.meta).is_absolute() else Path(args.meta)
    img_dir = (original_cwd / args.img_dir).resolve() if not Path(args.img_dir).is_absolute() else Path(args.img_dir)
    out_dir = (original_cwd / args.out_dir).resolve() if not Path(args.out_dir).is_absolute() else Path(args.out_dir)
    trellis_root = Path(args.trellis_root).resolve()

    sys.path.insert(0, str(trellis_root))
    if trellis_root.is_dir():
        os.chdir(trellis_root)

    import o_voxel
    import torch
    from PIL import Image
    from trellis2.pipelines import Trellis2ImageTo3DPipeline

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    out_dir.mkdir(parents=True, exist_ok=True)
    records = slice_records(load_records(meta_path), args.start, args.end)

    print(f"[GPU {gpu}] Loading pipeline from {args.ckpt}", flush=True)
    pipeline = Trellis2ImageTo3DPipeline.from_pretrained(args.ckpt)
    pipeline.cuda()
    print(f"[GPU {gpu}] Pipeline ready. Processing {len(records)} objects.", flush=True)

    total = len(records)
    for i, record in enumerate(records):
        rid = record_id(record)
        glb_path = output_path(record, out_dir, ".glb")
        if glb_path.exists():
            print(f"[GPU {gpu}] [{i + 1}/{total}] skip {rid}", flush=True)
            continue

        img_path = output_path(record, img_dir, ".png")
        if not img_path.exists():
            print(f"[GPU {gpu}] [{i + 1}/{total}] MISSING {img_path}", flush=True)
            continue

        glb_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            image = Image.open(img_path)
            mesh = pipeline.run(image)[0]
            mesh.simplify(16_777_216)
            glb = o_voxel.postprocess.to_glb(
                vertices=mesh.vertices,
                faces=mesh.faces,
                attr_volume=mesh.attrs,
                coords=mesh.coords,
                attr_layout=mesh.layout,
                voxel_size=mesh.voxel_size,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=args.decimation,
                texture_size=args.texture_size,
                remesh=args.remesh,
                verbose=False,
            )
            glb.export(str(glb_path), extension_webp=True)
            print(f"[GPU {gpu}] [{i + 1}/{total}] {rid} {record_name(record)} {time.time() - t0:.1f}s", flush=True)
        except Exception as exc:
            print(f"[GPU {gpu}] [{i + 1}/{total}] ERROR {rid}: {exc}", flush=True)

        torch.cuda.empty_cache()

    print(f"[GPU {gpu}] Done ({args.start}-{args.end})", flush=True)


if __name__ == "__main__":
    main()
