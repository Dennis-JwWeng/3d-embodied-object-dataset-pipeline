#!/usr/bin/env python3
"""Shared helpers for class-level JSON and instance-level JSONL metadata."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


def load_records(meta_path: str | Path) -> list[dict]:
    path = Path(meta_path)
    if path.suffix == ".jsonl":
        records = []
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def slice_records(records: list[dict], start: int = 0, end: int | None = None) -> list[dict]:
    return records[start:end]


def record_id(record: dict) -> str:
    return record.get("instance_id") or record["id"]


def class_id(record: dict) -> str:
    return record.get("class_id") or record["id"]


def record_name(record: dict) -> str:
    return record.get("name_en", record_id(record))


def stable_seed(record: dict, base_seed: int) -> int:
    cls = int(class_id(record))
    variant = int(record.get("variant_id", 0))
    return base_seed + cls * 1_000_000 + variant


def output_path(record: dict, root: str | Path, suffix: str) -> Path:
    root = Path(root)
    rid = record_id(record)
    if "instance_id" in record:
        return root / class_id(record) / f"{rid}{suffix}"
    return root / f"{rid}{suffix}"


def iter_image_files(root: str | Path, recursive: bool = True) -> list[Path]:
    root = Path(root)
    patterns = ["*.png", "*.jpg", "*.jpeg", "*.webp"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(root.rglob(pattern) if recursive else root.glob(pattern))
    return sorted(files)


def paired_output_path(input_path: Path, in_root: str | Path, out_root: str | Path, suffix: str = ".png") -> Path:
    in_root = Path(in_root)
    out_root = Path(out_root)
    rel = input_path.relative_to(in_root)
    return out_root / rel.parent / f"{input_path.stem}{suffix}"


def ensure_parent(path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count
