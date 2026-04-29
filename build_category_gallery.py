#!/usr/bin/env python3
"""Build gallery_by_category.html from category_render_manifest.json (no Blender)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument(
        "manifest",
        type=Path,
        help="category_render_manifest.json from render_glb_views.py --per_category",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output HTML path (default: same dir as manifest, gallery_by_category.html)",
    )
    args = p.parse_args()
    man_path = args.manifest.resolve()
    if not man_path.is_file():
        print(f"Not found: {man_path}", file=sys.stderr)
        sys.exit(1)
    with open(man_path, encoding="utf-8") as f:
        m = json.load(f)
    out_html = args.out or (man_path.parent / "gallery_by_category.html")

    parts = [
        """<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>按类别 · 四向渲染</title>
  <link rel="preconnect" href="https://fonts.googleapis.com" />
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
  <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;600&family=Fraunces:opsz,wght@9..144,600&display=swap" rel="stylesheet" />
  <style>
    :root { --bg:#0c0f12; --panel:#151a20; --border:#2a3340; --text:#e8ecf1; --muted:#8b98a8; --accent:#c45c3e; }
    * { box-sizing: border-box; }
    body { margin:0; padding:1.5rem clamp(1rem,3vw,2.5rem) 3rem; background:var(--bg); color:var(--text); font-family:"DM Sans",system-ui,sans-serif; font-size:14px; }
    h1 { font-family:"Fraunces",Georgia,serif; font-size:1.45rem; margin:0 0 .5rem; }
    .meta { color:var(--muted); font-size:.88rem; margin-bottom:1.5rem; line-height:1.5; }
    section.cat { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:1rem 1rem 1.1rem; margin-bottom:1.5rem; }
    section.cat h2 { margin:0 0 .35rem; font-size:1.05rem; color:var(--accent); }
    .sub { color:var(--muted); font-size:.82rem; margin-bottom:.9rem; }
    .sample { margin-bottom:1.25rem; }
    .sample:last-child { margin-bottom:0; }
    .sample h3 { margin:0 0 .5rem; font-size:.88rem; font-weight:600; }
    .views { display:grid; grid-template-columns:repeat(4,1fr); gap:.55rem; }
    @media (max-width:900px) { .views { grid-template-columns:repeat(2,1fr); } }
    figure { margin:0; }
    figcaption { font-size:.68rem; text-transform:uppercase; letter-spacing:.06em; color:var(--muted); margin-bottom:.28rem; }
    .views img { width:100%; height:auto; display:block; border-radius:6px; border:1px solid var(--border); background:#080a0c; }
  </style>
</head>
<body>
  <h1>按类别抽样 · 四向渲染</h1>
  <p class="meta">manifest: """,
        json.dumps(str(man_path)),
        """ · 与 PNG 同目录相对路径引用。</p>
""",
    ]

    labels = [
        ("front", "前"),
        ("back", "后"),
        ("left", "左"),
        ("right", "右"),
    ]

    for cat in m.get("categories", []):
        cid = cat["category_id"]
        cen = cat.get("category_en", "")
        czh = cat.get("category_zh", "")
        n = cat.get("count_in_category", "?")
        parts.append(f'  <section class="cat"><h2>类别 {cid} · {czh}</h2>')
        parts.append(f'    <div class="sub">{cen} · 本类共 {n} 个；此处为均匀抽样的若干。</div>')
        for s in cat.get("samples", []):
            sid = s["id"]
            title = f'{sid} · {s.get("name_zh", "")} <span style="color:var(--muted)">({s.get("name_en", "")})</span>'
            parts.append(f'    <div class="sample"><h3>{title}</h3><div class="views">')
            for key, zh in labels:
                parts.append(
                    f'<figure><figcaption>{zh}</figcaption>'
                    f'<img src="{sid}_{key}.png" alt="{sid} {key}" loading="lazy" /></figure>'
                )
            parts.append("    </div></div>")
        parts.append("  </section>\n")

    parts.append("</body>\n</html>\n")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text("".join(parts), encoding="utf-8")
    print(f"Wrote {out_html}")


if __name__ == "__main__":
    main()
