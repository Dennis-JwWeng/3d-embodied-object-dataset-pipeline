"""
Step 3: Batch background removal using RMBG-2.0 (BiRefNet).

Can process either metadata rows or recursively scan an image directory.

Example:
    python remove_bg.py --meta metadata_instances/shard_000001.jsonl \
        --in_dir seed_images --out_dir rgba_images --ckpt /mnt/zsn/ckpts/RMBG-2.0
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

from dataset_io import iter_image_files, load_records, output_path, paired_output_path, record_id, slice_records


_TRANSFORM = transforms.Compose([
    transforms.Resize((1024, 1024)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def load_rmbg(ckpt_path: str, device: str = "cuda"):
    print(f"Loading RMBG-2.0 from {ckpt_path} ...")
    model = AutoModelForImageSegmentation.from_pretrained(ckpt_path, trust_remote_code=True)
    model.to(device).eval()
    return model


@torch.inference_mode()
def remove_background(model, img_pil: Image.Image, device: str = "cuda") -> Image.Image:
    w, h = img_pil.size
    tensor = _TRANSFORM(img_pil.convert("RGB")).unsqueeze(0).to(device)
    pred = model(tensor)[-1].sigmoid().squeeze().cpu().numpy()
    mask_pil = Image.fromarray((pred * 255).astype(np.uint8)).resize((w, h), Image.LANCZOS)
    rgba = np.array(img_pil.convert("RGB"))
    return Image.fromarray(np.dstack([rgba, np.array(mask_pil)]), "RGBA")


def build_jobs(args: argparse.Namespace) -> list[tuple[Path, Path, str]]:
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    if args.meta:
        rows = slice_records(load_records(args.meta), args.start, args.end)
        jobs = []
        for row in rows:
            jobs.append((output_path(row, in_dir, ".png"), output_path(row, out_dir, ".png"), record_id(row)))
        return jobs

    imgs = iter_image_files(in_dir, recursive=not args.no_recursive)[args.start:args.end]
    return [(p, paired_output_path(p, in_dir, out_dir), p.stem) for p in imgs]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--meta", default=None, help="Optional metadata.json or instance shard .jsonl")
    parser.add_argument("--in_dir", default="seed_images")
    parser.add_argument("--out_dir", default="rgba_images")
    parser.add_argument("--ckpt", default="/mnt/zsn/ckpts/RMBG-2.0")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--no_recursive", action="store_true", help="Only scan top-level in_dir when --meta is not set")
    args = parser.parse_args()

    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(args)
    print(f"Found {len(jobs)} images to process")
    model = load_rmbg(args.ckpt, args.device)

    total = len(jobs)
    for i, (img_path, out_path, rid) in enumerate(jobs):
        if out_path.exists():
            print(f"[{i + 1}/{total}] Skip {rid}")
            continue
        if not img_path.exists():
            print(f"[{i + 1}/{total}] MISSING image: {img_path}")
            continue

        out_path.parent.mkdir(parents=True, exist_ok=True)
        rgba = remove_background(model, Image.open(img_path), device=args.device)
        rgba.save(out_path)
        print(f"[{i + 1}/{total}] {rid} -> {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
