"""
Step 4: Batch RGBA image to 3D GLB using TRELLIS.2-4B.

Example:
    python to_3d.py --meta metadata_instances/shard_000001.jsonl \
        --img_dir rgba_images --out_dir glb_outputs --ckpt /mnt/zsn/ckpts/TRELLIS.2-4B \
        --start 0 --end 1000
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import o_voxel
import torch
from PIL import Image

from dataset_io import load_records, output_path, record_id, record_name, slice_records

os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from trellis2.pipelines import Trellis2ImageTo3DPipeline


def load_pipeline(ckpt_path: str) -> Trellis2ImageTo3DPipeline:
    print(f"Loading TRELLIS.2 from {ckpt_path} ...")
    pipe = Trellis2ImageTo3DPipeline.from_pretrained(ckpt_path)
    pipe.cuda()
    return pipe


def to_glb(mesh, out_path: Path, texture_size: int, decimation: int, remesh: bool = True) -> None:
    mesh.simplify(16_777_216)  # nvdiffrast vertex limit
    glb = o_voxel.postprocess.to_glb(
        vertices=mesh.vertices,
        faces=mesh.faces,
        attr_volume=mesh.attrs,
        coords=mesh.coords,
        attr_layout=mesh.layout,
        voxel_size=mesh.voxel_size,
        aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        decimation_target=decimation,
        texture_size=texture_size,
        remesh=remesh,
        remesh_band=1,
        remesh_project=0,
        verbose=False,
    )
    glb.export(str(out_path), extension_webp=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="metadata.json", help="metadata.json or instance shard .jsonl")
    parser.add_argument("--img_dir", default="rgba_images")
    parser.add_argument("--out_dir", default="glb_outputs")
    parser.add_argument("--ckpt", default="/mnt/zsn/ckpts/TRELLIS.2-4B")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--texture_size", type=int, default=2048)
    parser.add_argument("--decimation", type=int, default=500_000)
    parser.add_argument("--no_remesh", action="store_true")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    records = slice_records(load_records(args.meta), args.start, args.end)
    pipe = load_pipeline(args.ckpt)

    total = len(records)
    for i, record in enumerate(records):
        rid = record_id(record)
        glb_path = output_path(record, args.out_dir, ".glb")
        if glb_path.exists():
            print(f"[{i + 1}/{total}] Skip {rid} {record_name(record)}")
            continue

        img_path = output_path(record, args.img_dir, ".png")
        if not img_path.exists():
            print(f"[{i + 1}/{total}] MISSING image: {img_path}, skip")
            continue

        glb_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        try:
            image = Image.open(img_path)
            mesh = pipe.run(image)[0]
            to_glb(mesh, glb_path, args.texture_size, args.decimation, remesh=not args.no_remesh)
            print(f"[{i + 1}/{total}] {rid} {record_name(record)} - {time.time() - t0:.1f}s -> {glb_path}")
        except Exception as exc:
            print(f"[{i + 1}/{total}] ERROR {rid} {record_name(record)}: {exc}")

        torch.cuda.empty_cache()

    print("Done.")


if __name__ == "__main__":
    main()
