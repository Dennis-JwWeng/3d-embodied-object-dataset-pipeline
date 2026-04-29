#!/usr/bin/env python3
"""
Batch-render each GLB from four directions (front/back/left/right) using Blender.
Run headless: blender -b -P render_glb_views.py -- [options]

Convention (Blender world, Z up):
  front / back / left / right use horizontal directions (+Y / -Y / -X / +X),
  with a small +Z offset on the camera so the view is slightly top-down and
  shows more of the object; ortho_scale is increased vs a pure side view.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import bpy
from mathutils import Vector


def parse_args():
    # After "--", Blender passes remaining args to the script
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    p = argparse.ArgumentParser(description="Render GLB turntable views (front/back/left/right)")
    p.add_argument(
        "--glb_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "glb_outputs",
        help="Directory containing .glb files",
    )
    p.add_argument(
        "--out_dir",
        type=Path,
        default=Path(__file__).resolve().parent / "glb_renders",
        help="Output directory for PNGs",
    )
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument(
        "--max_files",
        type=int,
        default=0,
        help="If >0, only process first N files (sorted by name)",
    )
    p.add_argument(
        "--pattern",
        type=str,
        default="*.glb",
        help="Glob pattern under glb_dir",
    )
    p.add_argument(
        "--engine",
        type=str,
        choices=("cycles", "eevee"),
        default="cycles",
        help=(
            "Render engine: 'cycles' (default) works headless; "
            "'eevee' often outputs black without a GPU display (no -b)."
        ),
    )
    p.add_argument(
        "--cycles_samples",
        type=int,
        default=32,
        help="Cycles samples per pixel (ignored for EEVEE)",
    )
    p.add_argument(
        "--elev",
        type=float,
        default=0.28,
        help="Slight top-down: extra +Z added to horizontal view before normalize (~0.2–0.35)",
    )
    p.add_argument(
        "--ortho_scale_mult",
        type=float,
        default=1.62,
        help="Ortho scale = max_bbox_edge * this (larger when camera is tilted)",
    )
    p.add_argument(
        "--metadata",
        type=Path,
        default=None,
        help="metadata.json (from classes.py); used with --per_category",
    )
    p.add_argument(
        "--per_category",
        type=int,
        default=0,
        help="If >0, pick this many evenly spaced GLBs per category_id (requires --metadata); ignores --pattern/--max_files",
    )
    p.add_argument(
        "--manifest_out",
        type=Path,
        default=None,
        help="Write selection manifest JSON (default: <out_dir>/category_render_manifest.json when --per_category)",
    )
    p.add_argument(
        "--skip_missing_glb",
        action="store_true",
        help="Skip GLBs that are not on disk instead of exiting with error",
    )
    return p.parse_args(argv)


def pick_evenly_spaced(ids_sorted: list[str], k: int) -> list[str]:
    """Pick k ids spread across the sorted list (beginning, middle, end, …)."""
    if not ids_sorted or k <= 0:
        return []
    if len(ids_sorted) <= k:
        return list(ids_sorted)
    if k == 1:
        return [ids_sorted[len(ids_sorted) // 2]]
    return [
        ids_sorted[int(round(i * (len(ids_sorted) - 1) / (k - 1)))] for i in range(k)
    ]


def build_paths_from_metadata(
    metadata_path: Path,
    glb_dir: Path,
    per_category: int,
) -> tuple[list[Path], dict]:
    with open(metadata_path, encoding="utf-8") as f:
        meta: list[dict] = json.load(f)
    by_cat: dict[int, list[dict]] = defaultdict(list)
    for row in meta:
        by_cat[row["category_id"]].append(row)
    categories_out = []
    paths: list[Path] = []
    for cat_id in sorted(by_cat.keys()):
        rows = by_cat[cat_id]
        rows.sort(key=lambda r: int(r["id"]))
        ids_sorted = [r["id"] for r in rows]
        picked_ids = pick_evenly_spaced(ids_sorted, per_category)
        picked_meta = []
        for pid in picked_ids:
            r = next((x for x in rows if x["id"] == pid), None)
            if r:
                picked_meta.append(
                    {"id": r["id"], "name_en": r["name_en"], "name_zh": r["name_zh"]}
                )
        first = rows[0]
        categories_out.append(
            {
                "category_id": cat_id,
                "category_en": first["category_en"],
                "category_zh": first["category_zh"],
                "count_in_category": len(rows),
                "samples": picked_meta,
            }
        )
        for pid in picked_ids:
            paths.append(glb_dir / f"{pid}.glb")
    manifest = {
        "metadata": str(metadata_path.resolve()),
        "glb_dir": str(glb_dir.resolve()),
        "per_category": per_category,
        "categories": categories_out,
    }
    return paths, manifest


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def configure_cycles(scene, samples: int) -> None:
    scene.cycles.samples = max(1, samples)
    scene.cycles.use_denoising = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.get_devices()
        for d in prefs.devices:
            if getattr(d, "type", None) in ("CUDA", "OPTIX", "HIP", "ONEAPI", "METAL") and d.use:
                scene.cycles.device = "GPU"
                return
    except Exception:
        pass
    scene.cycles.device = "CPU"


def set_render_engine(scene, engine: str) -> str:
    if engine == "eevee":
        for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = name
                return name
            except Exception:
                continue
        scene.render.engine = "CYCLES"
        return "CYCLES"
    scene.render.engine = "CYCLES"
    return "CYCLES"


def world_bounds_from_objects(objects):
    """Combined world-space AABB for mesh objects."""
    if not objects:
        return None, None
    min_c = Vector((math.inf, math.inf, math.inf))
    max_c = Vector((-math.inf, -math.inf, -math.inf))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in objects:
        if obj.type != "MESH":
            continue
        eval_obj = obj.evaluated_get(depsgraph)
        for corner in eval_obj.bound_box:
            w = eval_obj.matrix_world @ Vector(corner)
            min_c.x = min(min_c.x, w.x)
            min_c.y = min(min_c.y, w.y)
            min_c.z = min(min_c.z, w.z)
            max_c.x = max(max_c.x, w.x)
            max_c.y = max(max_c.y, w.y)
            max_c.z = max(max_c.z, w.z)
    if min_c.x == math.inf:
        return None, None
    return min_c, max_c


def setup_lighting(scene, center: Vector, radius: float):
    """Three-point area lights + sun; tuned for Cycles path tracing."""
    for obj in list(bpy.data.objects):
        if obj.type == "LIGHT":
            bpy.data.objects.remove(obj, do_unlink=True)

    def add_light(name, typ, loc, energy, size=1.0):
        light_data = bpy.data.lights.new(name=name, type=typ)
        light_data.energy = energy
        if typ == "AREA":
            light_data.shape = "DISK"
            light_data.size = size * max(radius, 0.5)
        obj = bpy.data.objects.new(name=name, object_data=light_data)
        scene.collection.objects.link(obj)
        obj.location = center + loc
        return obj

    r = max(radius, 0.25)
    add_light("Key", "AREA", Vector((r * 2.2, -r * 2.0, r * 2.5)), 2500.0, size=1.2)
    add_light("Fill", "AREA", Vector((-r * 2.0, r * 1.8, r * 1.2)), 800.0, size=1.0)
    add_light("Rim", "AREA", Vector((0.0, r * 2.5, -r * 1.5)), 600.0, size=0.8)

    sun_data = bpy.data.lights.new("SunFill", type="SUN")
    sun_data.energy = 2.5
    sun_obj = bpy.data.objects.new("SunFill", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_loc = center + Vector((r * 1.5, -r * 2.0, r * 3.0))
    sun_obj.location = sun_loc
    sun_obj.rotation_euler = (center - sun_loc).to_track_quat("-Z", "Y").to_euler()

    world = scene.world
    if world is None:
        world = bpy.data.worlds.new("World")
        scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.55, 0.56, 0.58, 1.0)
        bg.inputs[1].default_value = 0.35


def ensure_camera(scene, name="RenderCam"):
    cam_data = bpy.data.cameras.new(name)
    cam_obj = bpy.data.objects.new(name, cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    cam_data.type = "ORTHO"
    return cam_obj, cam_data


def point_camera_at(cam_obj, target: Vector):
    direction = target - cam_obj.location
    if direction.length < 1e-8:
        direction = Vector((0, -1, 0))
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


# Horizontal view axes (before adding elevation for slight 俯视)
VIEWS = {
    "front": Vector((0.0, 1.0, 0.0)),  # +Y
    "back": Vector((0.0, -1.0, 0.0)),  # -Y
    "left": Vector((-1.0, 0.0, 0.0)),  # -X
    "right": Vector((1.0, 0.0, 0.0)),  # +X
}


def camera_direction(horizontal: Vector, elev: float) -> Vector:
    """Unit vector: horizontal + slight +Z so the shot is slightly from above."""
    v = horizontal + Vector((0.0, 0.0, max(0.0, elev)))
    if v.length < 1e-8:
        v = Vector((0.0, 1.0, elev))
    v.normalize()
    return v


def render_one_glb(
    glb_path: Path,
    out_dir: Path,
    width: int,
    height: int,
    *,
    engine: str,
    cycles_samples: int,
    elev: float,
    ortho_scale_mult: float,
) -> None:
    reset_scene()
    scene = bpy.context.scene
    used = set_render_engine(scene, engine)
    if used == "CYCLES":
        configure_cycles(scene, cycles_samples)

    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"

    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    mesh_objs = [o for o in scene.objects if o.type == "MESH"]
    min_c, max_c = world_bounds_from_objects(mesh_objs)
    if min_c is None:
        print(f"[skip] no mesh bounds: {glb_path}", flush=True)
        return

    center = (min_c + max_c) * 0.5
    size = max_c - min_c
    max_dim = max(size.x, size.y, size.z, 1e-6)
    radius = max_dim * 0.5

    setup_lighting(scene, center, radius)

    cam_obj, cam_data = ensure_camera(scene)
    cam_data.ortho_scale = max_dim * ortho_scale_mult

    dist = max_dim * 2.5
    stem = glb_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, horiz in VIEWS.items():
        dir_unit = camera_direction(horiz, elev)
        cam_obj.location = center + dir_unit * dist
        point_camera_at(cam_obj, center)
        out_path = out_dir / f"{stem}_{label}.png"
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        print(f"  wrote {out_path}", flush=True)


def main():
    args = parse_args()
    glb_dir = args.glb_dir.resolve()
    out_dir = args.out_dir.resolve()

    if not glb_dir.is_dir():
        print(f"glb_dir not found: {glb_dir}", file=sys.stderr)
        sys.exit(1)

    manifest: dict | None = None
    if args.per_category > 0:
        if not args.metadata or not args.metadata.is_file():
            print("--per_category requires a valid --metadata JSON path", file=sys.stderr)
            sys.exit(1)
        paths, manifest = build_paths_from_metadata(
            args.metadata.resolve(), glb_dir, args.per_category
        )
        manifest["render_output_dir"] = str(out_dir.resolve())
        missing = [p for p in paths if not p.is_file()]
        if missing:
            msg = f"{len(missing)} GLB file(s) missing (e.g. {missing[0].name})"
            if args.skip_missing_glb:
                before = len(paths)
                paths = [p for p in paths if p.is_file()]
                print(f"WARNING: {msg}; skipping, rendering {len(paths)}/{before}", flush=True)
            else:
                print(f"ERROR: {msg}", file=sys.stderr)
                sys.exit(1)
        mp = args.manifest_out or (out_dir / "category_render_manifest.json")
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(mp, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
        print(f"Wrote manifest → {mp}", flush=True)
    else:
        paths = sorted(glb_dir.glob(args.pattern))
        if args.max_files > 0:
            paths = paths[: args.max_files]

    if not paths:
        print(f"No GLB files to render under {glb_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Rendering {len(paths)} file(s) → {out_dir}", flush=True)
    failed = []
    for i, p in enumerate(paths):
        print(f"[{i+1}/{len(paths)}] {p.name}", flush=True)
        try:
            render_one_glb(
                p,
                out_dir,
                args.width,
                args.height,
                engine=args.engine,
                cycles_samples=args.cycles_samples,
                elev=args.elev,
                ortho_scale_mult=args.ortho_scale_mult,
            )
        except Exception as e:
            print(f"  ERROR {p}: {e}", flush=True)
            failed.append((p, str(e)))
    if failed:
        print(f"\nFinished with {len(failed)} error(s).", flush=True)
        for p, err in failed[:20]:
            print(f"  {p.name}: {err}", flush=True)
        if len(failed) > 20:
            print(f"  ... and {len(failed) - 20} more", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
