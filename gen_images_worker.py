"""
Single-GPU worker for FLUX.2-klein image generation.

Example:
    CUDA_VISIBLE_DEVICES=0 python gen_images_worker.py \
        --meta metadata_instances/shard_000001.jsonl --out_dir seed_images \
        --start 0 --end 12500
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch

from dataset_io import load_records, output_path, record_id, record_name, slice_records, stable_seed


def get_flux_pipeline_class():
    try:
        from diffusers import Flux2KleinPipeline
        return Flux2KleinPipeline
    except ImportError as exc:
        raise ImportError(
            "Flux2KleinPipeline is not available in the installed diffusers package. "
            "Install the FLUX.2-klein-compatible diffusers fork/package, or replace "
            "gen_images_worker.py with the text-to-image pipeline class used by your checkpoint."
        ) from exc


CKPT = "/mnt/zsn/ckpts/FLUX.2-klein-9B"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="metadata.json", help="metadata.json or instance shard .jsonl")
    parser.add_argument("--out_dir", default="seed_images")
    parser.add_argument("--ckpt", default=CKPT)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--size", type=int, default=1024)
    args = parser.parse_args()

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    records = slice_records(load_records(args.meta), args.start, args.end)

    print(f"[GPU {gpu}] Loading FLUX.2-klein from {args.ckpt} ...")
    pipeline_cls = get_flux_pipeline_class()
    pipe = pipeline_cls.from_pretrained(args.ckpt, torch_dtype=torch.bfloat16)
    pipe.to("cuda")

    total = len(records)
    for i, record in enumerate(records):
        img_path = output_path(record, args.out_dir, ".png")
        if img_path.exists():
            print(f"[GPU {gpu}] [{i + 1}/{total}] skip {record_id(record)}")
            continue

        img_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        result = pipe(
            prompt=record["prompt"],
            height=args.size,
            width=args.size,
            guidance_scale=args.guidance,
            num_inference_steps=args.steps,
            generator=torch.Generator(device="cpu").manual_seed(stable_seed(record, args.seed)),
        )
        result.images[0].save(img_path)
        print(f"[GPU {gpu}] [{i + 1}/{total}] {record_id(record)} {record_name(record)} {time.time() - t0:.1f}s")

    print(f"[GPU {gpu}] Done ({args.start}-{args.end})")


if __name__ == "__main__":
    main()
