"""
Step 2: Batch text-to-image generation using FLUX.2-klein.

Supports both:
  - class metadata JSON from classes.py
  - instance shard JSONL from build_instance_shard.py

Example:
    python gen_images.py --meta metadata_instances/shard_000001.jsonl \
        --out_dir seed_images --ckpt /mnt/zsn/ckpts/FLUX.2-klein-4B \
        --start 0 --end 1000
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from PIL import Image

from dataset_io import load_records, output_path, record_id, record_name, slice_records, stable_seed


def get_flux_pipeline_class():
    try:
        from diffusers import Flux2KleinPipeline
        return Flux2KleinPipeline
    except ImportError as exc:
        raise ImportError(
            "Flux2KleinPipeline is not available in the installed diffusers package. "
            "Install the FLUX.2-klein-compatible diffusers fork/package, or replace "
            "gen_images.py with the text-to-image pipeline class used by your checkpoint."
        ) from exc


def load_pipeline(ckpt_path: str, offload: bool = True):
    print(f"Loading FLUX.2-klein from {ckpt_path} ...")
    pipeline_cls = get_flux_pipeline_class()
    pipe = pipeline_cls.from_pretrained(ckpt_path, torch_dtype=torch.bfloat16)
    if offload:
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cuda")
    return pipe


def generate_one(
    pipe: Flux2KleinPipeline,
    prompt: str,
    seed: int,
    steps: int = 4,
    guidance: float = 1.0,
    size: int = 1024,
) -> Image.Image:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    result = pipe(
        prompt=prompt,
        height=size,
        width=size,
        guidance_scale=guidance,
        num_inference_steps=steps,
        generator=generator,
    )
    return result.images[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default="metadata.json", help="metadata.json or instance shard .jsonl")
    parser.add_argument("--out_dir", default="seed_images")
    parser.add_argument("--ckpt", default="/mnt/zsn/ckpts/FLUX.2-klein-4B")
    parser.add_argument("--start", type=int, default=0, help="Row offset inside metadata/shard")
    parser.add_argument("--end", type=int, default=None, help="Exclusive row offset")
    parser.add_argument("--steps", type=int, default=4, help="Inference steps; 4 is fast, 8 is higher quality")
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2025, help="Base seed; class and variant are added deterministically")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--no_offload", action="store_true", help="Keep the full model on CUDA instead of CPU offload")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    records = slice_records(load_records(args.meta), args.start, args.end)
    pipe = load_pipeline(args.ckpt, offload=not args.no_offload)

    total = len(records)
    for i, record in enumerate(records):
        img_path = output_path(record, args.out_dir, ".png")
        if img_path.exists():
            print(f"[{i + 1}/{total}] Skip {record_id(record)} {record_name(record)}")
            continue

        img_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        img = generate_one(
            pipe,
            record["prompt"],
            seed=stable_seed(record, args.seed),
            steps=args.steps,
            guidance=args.guidance,
            size=args.size,
        )
        img.save(img_path)
        print(f"[{i + 1}/{total}] {record_id(record)} {record_name(record)} - {time.time() - t0:.1f}s -> {img_path}")

    print("Done.")


if __name__ == "__main__":
    main()
