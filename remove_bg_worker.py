"""
Single-GPU worker for RMBG-2.0 background removal.

Example:
    CUDA_VISIBLE_DEVICES=0 python remove_bg_worker.py \
        --meta metadata_instances/shard_000001.jsonl \
        --in_dir seed_images --out_dir rgba_images --start 0 --end 12500
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from dataset_io import iter_image_files, load_records, output_path, paired_output_path, record_id, slice_records

CKPT = "/mnt/zsn/ckpts/RMBG-2.0"

_TRANSFORM = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@torch.inference_mode()
def remove_bg(model, img_pil: Image.Image, device: str) -> Image.Image:
    w, h = img_pil.size
    tensor = _TRANSFORM(img_pil.convert("RGB")).unsqueeze(0).to(device)
    pred = model(tensor)[-1].sigmoid().squeeze().cpu().numpy()
    mask = np.array(Image.fromarray((pred * 255).astype("uint8")).resize((w, h), Image.LANCZOS))
    return Image.fromarray(np.dstack([np.array(img_pil.convert("RGB")), mask]), "RGBA")


def build_jobs(args: argparse.Namespace) -> list[tuple[Path, Path, str]]:
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    if args.meta:
        rows = slice_records(load_records(args.meta), args.start, args.end)
        return [(output_path(row, in_dir, ".png"), output_path(row, out_dir, ".png"), record_id(row)) for row in rows]

    imgs = iter_image_files(in_dir, recursive=not args.no_recursive)[args.start:args.end]
    return [(p, paired_output_path(p, in_dir, out_dir), p.stem) for p in imgs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default=None, help="Optional metadata.json or instance shard .jsonl")
    parser.add_argument("--in_dir", default="seed_images")
    parser.add_argument("--out_dir", default="rgba_images")
    parser.add_argument("--ckpt", default=CKPT)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--no_recursive", action="store_true")
    args = parser.parse_args()

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
    device = "cuda"
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args)

    print(f"[GPU {gpu}] Loading RMBG-2.0 from {args.ckpt} ...")
    model = AutoModelForImageSegmentation.from_pretrained(args.ckpt, trust_remote_code=True)
    model.to(device).eval()

    total = len(jobs)
    for i, (img_path, out_path, rid) in enumerate(jobs):
        if out_path.exists():
            print(f"[GPU {gpu}] [{i + 1}/{total}] skip {rid}")
            continue
        if not img_path.exists():
            print(f"[GPU {gpu}] [{i + 1}/{total}] MISSING {img_path}")
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        remove_bg(model, Image.open(img_path), device).save(out_path)
        print(f"[GPU {gpu}] [{i + 1}/{total}] {rid} -> done")

    print(f"[GPU {gpu}] Done rmbg ({args.start}-{args.end})")


if __name__ == "__main__":
    main()
