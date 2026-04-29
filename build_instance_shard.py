#!/usr/bin/env python3
"""
Generate instance-level JSONL shards from the 1000 base object classes.

Default shard layout:
  - 1000 base classes
  - 1000 variants per class for the final 1,000,000 instance target
  - 100,000 rows per shard
  - shard_000001 contains variants 000000-000099 for every class
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from classes import ALL_CLASSES


SIZE_VARIANTS = [
    "compact tabletop scale",
    "medium household scale",
    "large but still hand-manipulable scale",
    "short and wide proportions",
    "tall and narrow proportions",
    "slightly flattened profile",
    "chunky thick-walled profile",
    "slim lightweight profile",
]

CONDITION_VARIANTS = [
    "brand-new clean surface",
    "very lightly used surface",
    "subtle handling marks",
    "minor edge wear",
    "faint scuff marks on contact areas",
    "slightly dusty matte areas",
    "small manufacturing imperfections",
    "gentle color variation across the surface",
]

GEOMETRY_VARIANTS = [
    "slightly rounded edges",
    "more pronounced bevels",
    "soft filleted corners",
    "crisper geometric edges",
    "mild asymmetry while preserving the object identity",
    "slightly thicker rim or outer border",
    "slightly deeper body volume",
    "slightly wider base for stable placement",
    "visible seam or join line where plausible",
    "subtle surface relief and tactile detail",
]

MANIPULATION_VARIANTS = [
    "clear graspable silhouette",
    "stable support surface visible",
    "distinct affordance regions for robotic grasping",
    "unoccluded handle or edge features where applicable",
    "complete object geometry with no cropped parts",
    "single rigid object suitable for tabletop manipulation",
]

MATERIAL_APPEARANCE = {
    "ceramic": [
        "warm white glazed ceramic",
        "off-white ceramic with tiny speckles",
        "pale blue glazed ceramic",
        "cream ceramic with glossy highlights",
        "matte stoneware ceramic",
    ],
    "glass": [
        "clear transparent glass",
        "slightly green-tinted glass",
        "faint smoky transparent glass",
        "frosted translucent glass",
        "clear glass with thick polished edges",
    ],
    "stainless": [
        "brushed silver stainless steel",
        "polished stainless steel",
        "satin stainless steel",
        "slightly darker brushed steel",
        "clean reflective steel highlights",
    ],
    "wood": [
        "light maple wood grain",
        "warm walnut wood grain",
        "pale bamboo-like wood tone",
        "dark varnished wood",
        "natural uneven wood grain",
    ],
    "plastic": [
        "matte white plastic",
        "soft gray plastic",
        "muted blue plastic",
        "warm beige plastic",
        "black molded plastic",
        "semi-gloss colored plastic",
    ],
    "rubber": [
        "matte black rubber",
        "dark gray rubber",
        "slightly textured rubber",
        "soft colored rubber",
        "non-slip rubber surface",
    ],
    "fabric_hard": [
        "stiff woven fabric shell",
        "coarse canvas-like texture",
        "dark structured textile",
        "light woven textile",
        "subtle stitched fabric texture",
    ],
    "metal": [
        "painted metal surface",
        "matte black painted metal",
        "powder-coated gray metal",
        "slightly chipped painted metal",
        "smooth colored metal finish",
    ],
    "chrome": [
        "mirror chrome finish",
        "bright chrome-plated metal",
        "slightly brushed chrome",
        "clean high-reflection chrome",
        "cool silver chrome surface",
    ],
    "silicone": [
        "matte food-grade silicone",
        "soft translucent silicone",
        "muted colored silicone",
        "slightly flexible silicone texture",
        "smooth rubbery silicone finish",
    ],
    "paper": [
        "printed cardboard with simple abstract graphics",
        "matte kraft paper surface",
        "white cardboard packaging with colored blocks",
        "slightly worn paperboard edges",
        "corrugated paper texture with no readable text",
    ],
    "leather": [
        "brown leather grain",
        "black leather texture",
        "tan leather with subtle creases",
        "smooth polished leather",
        "pebbled leather surface",
    ],
    "crystal": [
        "clear faceted crystal",
        "slightly smoky crystal",
        "high-refraction polished crystal",
        "transparent crystal with prismatic highlights",
        "heavy cut crystal texture",
    ],
    "aluminum": [
        "matte anodized aluminum",
        "brushed aluminum",
        "silver aluminum with soft highlights",
        "dark anodized aluminum",
        "lightweight satin aluminum",
    ],
    "cast_iron": [
        "dark matte cast iron",
        "seasoned black cast iron",
        "rough cast iron texture",
        "slightly worn cast iron edges",
        "heavy dark metal finish",
    ],
    "marble": [
        "white marble with gray veining",
        "cream marble with subtle veins",
        "dark marble with pale veins",
        "polished stone surface",
        "slightly varied natural marble pattern",
    ],
    "bamboo": [
        "natural bamboo stripe pattern",
        "light bamboo fiber texture",
        "warm bamboo surface",
        "smooth laminated bamboo",
        "pale bamboo with subtle grain",
    ],
    "acrylic": [
        "clear polished acrylic",
        "slightly tinted acrylic",
        "frosted acrylic",
        "transparent acrylic with thick edges",
        "smoky translucent acrylic",
    ],
    "foam": [
        "dense matte foam",
        "fine porous foam texture",
        "soft gray foam",
        "black protective foam",
        "slightly compressed foam edges",
    ],
    "composite": [
        "natural material color variation",
        "mixed matte and glossy surface detail",
        "subtle mottled surface texture",
        "realistic non-uniform surface",
        "fine local color variation",
        "clean synthetic composite finish",
    ],
}


def mixed_radix_pick(options: list[str], variant_id: int, divisor: int, class_offset: int) -> str:
    """Pick one attribute using independent mixed-radix digits.

    This avoids short repeat cycles, so each class can have 1000 coherent but
    distinct variants while preserving deterministic regeneration.
    """
    return options[((variant_id // divisor) + class_offset) % len(options)]


def build_variant_description(cls: dict, variant_id: int) -> str:
    class_num = int(cls["id"])
    material_options = MATERIAL_APPEARANCE.get(cls["material"], MATERIAL_APPEARANCE["composite"])
    material_base = len(SIZE_VARIANTS)
    condition_base = material_base * len(material_options)
    geometry_base = condition_base * len(CONDITION_VARIANTS)
    manipulation_base = geometry_base * len(GEOMETRY_VARIANTS)

    parts = [
        mixed_radix_pick(SIZE_VARIANTS, variant_id, 1, class_num),
        mixed_radix_pick(material_options, variant_id, material_base, class_num // 3),
        mixed_radix_pick(CONDITION_VARIANTS, variant_id, condition_base, class_num // 5),
        mixed_radix_pick(GEOMETRY_VARIANTS, variant_id, geometry_base, class_num // 7),
        mixed_radix_pick(MANIPULATION_VARIANTS, variant_id, manipulation_base, class_num // 11),
        f"variant identity code {class_num:04d}-{variant_id:06d}",
    ]
    return ", ".join(parts)


def build_instance(cls: dict, variant_id: int) -> dict:
    instance_id = f"{cls['id']}_v{variant_id:06d}"
    variant_description = build_variant_description(cls, variant_id)
    prompt = (
        f"{cls['prompt']}, instance variation: {variant_description}, "
        "physically plausible scale, rigid object, isolated complete object"
    )
    return {
        "instance_id": instance_id,
        "class_id": cls["id"],
        "variant_id": variant_id,
        "category_id": cls["category_id"],
        "category_en": cls["category_en"],
        "category_zh": cls["category_zh"],
        "name_en": cls["name_en"],
        "name_zh": cls["name_zh"],
        "material": cls["material"],
        "key_features": cls["key_features"],
        "variant_description": variant_description,
        "prompt": prompt,
        "paths": {
            "seed_image": f"seed_images/{cls['id']}/{instance_id}.png",
            "rgba_image": f"rgba_images/{cls['id']}/{instance_id}.png",
            "glb": f"glb_outputs/{cls['id']}/{instance_id}.glb",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, default=Path("metadata_instances"))
    parser.add_argument("--shard_index", type=int, default=1, help="1-based shard index")
    parser.add_argument("--instances_per_shard", type=int, default=100_000)
    parser.add_argument("--variants_per_class", type=int, default=1_000)
    args = parser.parse_args()

    if args.shard_index < 1:
        raise ValueError("--shard_index must be 1-based")
    if args.instances_per_shard % len(ALL_CLASSES) != 0:
        raise ValueError("--instances_per_shard must be divisible by class count")

    variants_per_shard_per_class = args.instances_per_shard // len(ALL_CLASSES)
    start_variant = (args.shard_index - 1) * variants_per_shard_per_class
    end_variant = start_variant + variants_per_shard_per_class
    if end_variant > args.variants_per_class:
        raise ValueError(
            f"shard {args.shard_index} would require variant {end_variant - 1}, "
            f"but variants_per_class is only {args.variants_per_class}"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"shard_{args.shard_index:06d}.jsonl"
    manifest_path = args.out_dir / f"shard_{args.shard_index:06d}.manifest.json"

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for cls in ALL_CLASSES:
            for variant_id in range(start_variant, end_variant):
                f.write(json.dumps(build_instance(cls, variant_id), ensure_ascii=False) + "\n")
                count += 1

    manifest = {
        "shard_index": args.shard_index,
        "path": str(out_path),
        "count": count,
        "class_count": len(ALL_CLASSES),
        "variants_per_class_in_shard": variants_per_shard_per_class,
        "variant_start_inclusive": start_variant,
        "variant_end_exclusive": end_variant,
        "target_total_instances": len(ALL_CLASSES) * args.variants_per_class,
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {count} rows to {out_path}")
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
