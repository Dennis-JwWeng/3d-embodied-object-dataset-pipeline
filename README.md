# 3D Embodied Object Dataset Pipeline

This repository contains a script pipeline for generating a large-scale rigid object dataset for embodied AI / robotic manipulation.

Target layout:

```text
1000 base object classes x 1000 variants per class = 1,000,000 object instances
```

The pipeline is:

```text
classes.py
  -> build_instance_shard.py      # class descriptions -> instance JSONL shards
  -> gen_images.py                # instance prompts -> RGB seed images
  -> remove_bg.py                 # RGB seed images -> RGBA foreground images
  -> to_3d.py                     # RGBA images -> GLB assets
  -> qa_check.py                  # optional RGBA QA
```

## Install

Create a Python environment that matches your CUDA/PyTorch setup, then install the common dependencies:

```bash
pip install -r requirements.txt
```

You also need local model/code checkpoints that are not included in this repo:

```text
/mnt/zsn/ckpts/FLUX.2-klein-4B or /mnt/zsn/ckpts/FLUX.2-klein-9B
/mnt/zsn/ckpts/RMBG-2.0
/mnt/zsn/ckpts/TRELLIS.2-4B
../TRELLIS.2 with trellis2 and o_voxel importable
```

For GitHub, keep checkpoints and generated dataset files out of the repo.


## Can Someone Else Use This Repository?

Yes, but there are two levels of usability:

1. Metadata generation works with this repo alone after installing normal Python dependencies. This includes `classes.py` and `build_instance_shard.py`.
2. Image generation, background removal, and 3D reconstruction require external model checkpoints and, for FLUX.2-klein / TRELLIS.2, the matching custom code packages.

The generated descriptions are portable JSONL files. The model checkpoints are intentionally not committed to GitHub.

## Dependency Notes

### Description to Image

`gen_images.py` and `gen_images_worker.py` use:

```python
from diffusers import Flux2KleinPipeline
```

This is the text-to-image dependency for turning prompts into RGB seed images. `Flux2KleinPipeline` is not guaranteed to exist in the public PyPI `diffusers` package. The user must install the FLUX.2-klein-compatible `diffusers` fork/package that provides this pipeline class, or modify `gen_images.py` to use the pipeline class for their own checkpoint.

Required pieces for this stage:

```text
Python packages: torch, diffusers, transformers, accelerate, safetensors, Pillow
Model checkpoint: FLUX.2-klein-4B or FLUX.2-klein-9B
Custom pipeline: Flux2KleinPipeline importable from diffusers or adapted in code
GPU: CUDA strongly recommended
```

If `Flux2KleinPipeline` is missing, the script will raise an explicit error explaining that the compatible FLUX.2-klein pipeline package is not installed.

### Background Removal

`remove_bg.py` uses `transformers.AutoModelForImageSegmentation` with `trust_remote_code=True`, plus `torchvision` transforms.

Required pieces:

```text
Python packages: torch, torchvision, transformers, Pillow, numpy, kornia, timm
Model checkpoint: RMBG-2.0 / BiRefNet-compatible checkpoint
```

### RGBA Image to 3D

`to_3d.py` uses TRELLIS.2:

```python
from trellis2.pipelines import Trellis2ImageTo3DPipeline
import o_voxel
```

Required pieces:

```text
Python packages: torch, Pillow, opencv-python, trimesh, pygltflib
External repo/code: TRELLIS.2 with trellis2 and o_voxel importable
Model checkpoint: TRELLIS.2-4B
```

`requirements.txt` lists common Python dependencies, but TRELLIS.2 and FLUX.2-klein may require their own install instructions from their upstream repositories or local release packages.

## 1. Export Base Class Metadata

`classes.py` contains 10 top-level categories and 1000 base object classes.

```bash
python classes.py metadata.json
```

## 2. Generate Instance Descriptions

Generate the first 100k description shard:

```bash
python build_instance_shard.py \
  --shard_index 1 \
  --instances_per_shard 100000 \
  --variants_per_class 1000
```

Output:

```text
metadata_instances/shard_000001.jsonl
metadata_instances/shard_000001.manifest.json
```

`shard_000001` contains all 1000 classes, with variants `000000-000099` for each class.

## 3. Generate Seed Images

Single process:

```bash
python gen_images.py \
  --meta metadata_instances/shard_000001.jsonl \
  --out_dir seed_images \
  --ckpt /mnt/zsn/ckpts/FLUX.2-klein-4B \
  --start 0 --end 1000
```

Single-GPU worker example:

```bash
CUDA_VISIBLE_DEVICES=0 python gen_images_worker.py \
  --meta metadata_instances/shard_000001.jsonl \
  --out_dir seed_images \
  --ckpt /mnt/zsn/ckpts/FLUX.2-klein-9B \
  --start 0 --end 12500
```

Images are saved by class:

```text
seed_images/0001/0001_v000000.png
```

## 4. Remove Background

```bash
python remove_bg.py \
  --meta metadata_instances/shard_000001.jsonl \
  --in_dir seed_images \
  --out_dir rgba_images \
  --ckpt /mnt/zsn/ckpts/RMBG-2.0 \
  --start 0 --end 1000
```

Worker example:

```bash
CUDA_VISIBLE_DEVICES=0 python remove_bg_worker.py \
  --meta metadata_instances/shard_000001.jsonl \
  --in_dir seed_images \
  --out_dir rgba_images \
  --start 0 --end 12500
```

Output:

```text
rgba_images/0001/0001_v000000.png
```

## 5. Optional RGBA QA

```bash
python qa_check.py --img_dir rgba_images --out qa/rgba_report.json
```

## 6. Convert RGBA Images to 3D GLB

```bash
python to_3d.py \
  --meta metadata_instances/shard_000001.jsonl \
  --img_dir rgba_images \
  --out_dir glb_outputs \
  --ckpt /mnt/zsn/ckpts/TRELLIS.2-4B \
  --start 0 --end 1000
```

Worker example:

```bash
CUDA_VISIBLE_DEVICES=0 python to_3d_worker.py \
  --meta metadata_instances/shard_000001.jsonl \
  --img_dir rgba_images \
  --out_dir glb_outputs \
  --start 0 --end 12500
```

Output:

```text
glb_outputs/0001/0001_v000000.glb
```

## Shard Scheme

With the default settings, each shard has 100k rows:

```text
shard_000001: variants 000000-000099 for every class
shard_000002: variants 000100-000199 for every class
...
shard_000010: variants 000900-000999 for every class
```

Generate another shard by changing `--shard_index`.
