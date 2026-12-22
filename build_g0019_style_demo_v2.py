# -*- coding: utf-8 -*-
"""G0019 style/color demo v2: tightened boxes and clean labels."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
P = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_coverage_v1"
OUT = P / "style_demo_v2"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

# Tightened coordinates from grid review (0-1000).
INSTANCES = [
    {
        "color_instance_id": "CI01", "style_group": "G0019_SG01", "style_confidence": "high",
        "color_description": "pink/beige heart print",
        "product": [145, 30, 680, 590],
        "parts": {
            "cup": [165, 275, 650, 510],
            "neckline": [180, 225, 650, 330],
            "strap": [250, 30, 630, 260],
            "underband": [170, 490, 650, 570],
        },
        "note": "same style as white instance; color/pattern differs",
    },
    {
        "color_instance_id": "CI02", "style_group": "G0019_SG01", "style_confidence": "high",
        "color_description": "white",
        "product": [205, 355, 780, 935],
        "parts": {
            "cup": [235, 590, 745, 850],
            "neckline": [245, 535, 745, 680],
            "strap": [300, 355, 710, 590],
            "underband": [245, 830, 745, 915],
        },
        "note": "same style group as heart-print instance; separate color instance",
    },
    {
        "color_instance_id": "CI03", "style_group": "uncertain", "style_confidence": "uncertain",
        "color_description": "grey polka dot",
        "product": [595, 0, 960, 585],
        "parts": {
            "cup": [640, 135, 920, 455],
            "neckline": [625, 100, 925, 280],
            "strap": [625, 0, 880, 190],
            "underband": [640, 430, 925, 550],
        },
        "note": "isolated as uncertain; not merged into G0019_SG01",
    },
]

COLORS = {"product": "magenta", "cup": "red", "neckline": "yellow", "strap": "lime", "underband": "cyan"}

def fmt(v):
    return ",".join(str(int(x)) for x in v)

def main():
    src = P / "originals/G0019_candidate_main_b42b12b421.jpg"
    im = Image.open(src).convert("RGB").resize((900, 900), Image.Resampling.LANCZOS)
    bar = 44
    canvas = Image.new("RGB", (900, 900 + bar), "white")
    canvas.paste(im, (0, bar))
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), "G0019 demo v2 | CI01+CI02 = G0019_SG01 | CI03 uncertain", fill="black", font=font(18))
    rows = []
    for inst in INSTANCES:
        pb = inst["product"]
        px = [pb[0]*.9, pb[1]*.9, pb[2]*.9, pb[3]*.9]
        d.rectangle([px[0], px[1]+bar, px[2], px[3]+bar], outline="magenta", width=4)
        d.text((px[0]+2, px[1]+bar+2), f"{inst['color_instance_id']} product", fill="magenta", font=font(13))
        rows.append({
            "image_id": "G0019_candidate_main_b42b12b421",
            "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
            "shared_url_hashes": "b42b12b421;40497ad952;e8cceca8f5",
            "style_group": inst["style_group"], "style_confidence": inst["style_confidence"],
            "color_instance_id": inst["color_instance_id"], "color_description": inst["color_description"],
            "box_type": "product", "box_name": "product", "bbox_norm_0_1000": fmt(pb),
            "status": "manual_demo_v2_candidate", "note": inst["note"],
        })
        for part, box in inst["parts"].items():
            p = [box[0]*.9, box[1]*.9, box[2]*.9, box[3]*.9]
            d.rectangle([p[0], p[1]+bar, p[2], p[3]+bar], outline=COLORS[part], width=3)
            d.text((p[0]+2, p[3]+bar-18), f"{inst['color_instance_id']} {part}", fill=COLORS[part], font=font(12))
            rows.append({
                "image_id": "G0019_candidate_main_b42b12b421",
                "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
                "shared_url_hashes": "b42b12b421;40497ad952;e8cceca8f5",
                "style_group": inst["style_group"], "style_confidence": inst["style_confidence"],
                "color_instance_id": inst["color_instance_id"], "color_description": inst["color_description"],
                "box_type": "part", "box_name": part, "bbox_norm_0_1000": fmt(box),
                "status": "manual_demo_v2_candidate", "note": inst["note"],
            })
    canvas.save(OUT / "style_demo_v2_overlay.jpg", quality=93)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "style_demo_v2_annotations.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "manual_demo_v2_pending_visual_acceptance",
        "image_id": "G0019_candidate_main_b42b12b421",
        "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
        "shared_url_hashes": ["b42b12b421", "40497ad952", "e8cceca8f5"],
        "style_groups": {"G0019_SG01": ["CI01", "CI02"], "uncertain": ["CI03"]},
        "annotation_rows": int(len(df)), "ROI_feature_extracted": False,
        "training": False, "evaluation": False,
    }
    (OUT / "style_demo_v2_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(df[["color_instance_id","style_group","box_type","box_name","bbox_norm_0_1000"]].to_string(index=False))

if __name__ == "__main__":
    main()
