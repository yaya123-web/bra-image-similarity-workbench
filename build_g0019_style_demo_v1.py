# -*- coding: utf-8 -*-
"""G0019 style/color instance demonstration annotation.

Manual candidate boxes for one repeated content asset:
G0019_candidate_main_b42b12b421 = same content as 40497ad952 and e8cceca8f5.
No feature extraction, no training, no evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
P = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_coverage_v1"
OUT = P / "style_demo_v1"
OUT.mkdir(parents=True, exist_ok=True)
FONT = "C:/Windows/Fonts/msyh.ttc"

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

# Normalized 0-1000 candidate boxes from manual visual inspection.
# Instance 1: pink/beige heart-print bra, upper-left.
# Instance 2: white bra, lower-center.
# Instance 3: grey polka-dot bra on card, upper-right; different or uncertain style, kept separate.
INSTANCES = [
    {
        "color_instance_id": "G0019_SG01_CI01",
        "style_group": "G0019_SG01",
        "style_confidence": "high",
        "color_description": "pink/beige heart print",
        "product_bbox": [135, 35, 675, 595],
        "parts": {
            "cup": [165, 215, 645, 510],
            "neckline": [175, 165, 645, 310],
            "strap": [230, 35, 620, 230],
            "underband": [175, 470, 645, 575],
        },
        "note": "same cup/neckline/strap/underband structure as white instance; color/pattern differs",
    },
    {
        "color_instance_id": "G0019_SG01_CI02",
        "style_group": "G0019_SG01",
        "style_confidence": "high",
        "color_description": "white",
        "product_bbox": [205, 385, 770, 935],
        "parts": {
            "cup": [235, 555, 730, 835],
            "neckline": [245, 515, 735, 665],
            "strap": [290, 385, 680, 590],
            "underband": [245, 805, 735, 910],
        },
        "note": "same style group as heart-print instance; separate color instance",
    },
    {
        "color_instance_id": "G0019_SG_UNKNOWN_CI03",
        "style_group": "uncertain",
        "style_confidence": "uncertain",
        "color_description": "grey polka dot",
        "product_bbox": [600, 0, 945, 590],
        "parts": {
            "cup": [640, 135, 910, 450],
            "neckline": [620, 100, 920, 280],
            "strap": [635, 0, 875, 190],
            "underband": [640, 430, 910, 545],
        },
        "note": "different surface pattern and partial presentation; do not merge into G0019_SG01 until verified",
    },
]

def fmt(v):
    return ",".join(str(int(x)) for x in v)

def main():
    src = P / "originals/G0019_candidate_main_b42b12b421.jpg"
    im = Image.open(src).convert("RGB")
    W, H = im.size
    disp = im.resize((900, 900), Image.Resampling.LANCZOS)
    bar = 56
    canvas = Image.new("RGB", (900, 900 + bar), "white")
    canvas.paste(disp, (0, bar))
    d = ImageDraw.Draw(canvas)
    d.text((8, 6), "G0019 style/color instance demo | b42b12b421 | content asset 18050c7410", fill="black", font=font(20))
    colors = {"product": "magenta", "cup": "red", "neckline": "yellow", "strap": "lime", "underband": "cyan"}
    rows = []
    for inst in INSTANCES:
        pb = inst["product_bbox"]
        px = [pb[0]/1000*900, pb[1]/1000*900, pb[2]/1000*900, pb[3]/1000*900]
        d.rectangle([px[0], px[1]+bar, px[2], px[3]+bar], outline="magenta", width=4)
        d.text((px[0], max(bar, px[1]+bar-24)), inst["color_instance_id"], fill="magenta", font=font(16))
        rows.append({
            "image_id": "G0019_candidate_main_b42b12b421",
            "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
            "shared_url_hashes": "b42b12b421;40497ad952;e8cceca8f5",
            "style_group": inst["style_group"],
            "style_confidence": inst["style_confidence"],
            "color_instance_id": inst["color_instance_id"],
            "color_description": inst["color_description"],
            "box_type": "product",
            "box_name": "product",
            "bbox_norm_0_1000": fmt(pb),
            "status": "manual_demo_candidate",
            "note": inst["note"],
        })
        for part, box in inst["parts"].items():
            p = [box[0]/1000*900, box[1]/1000*900, box[2]/1000*900, box[3]/1000*900]
            d.rectangle([p[0], p[1]+bar, p[2], p[3]+bar], outline=colors[part], width=3)
            d.text((p[0], max(bar, p[1]+bar-20)), f"{inst['color_instance_id']} {part}", fill=colors[part], font=font(14))
            rows.append({
                "image_id": "G0019_candidate_main_b42b12b421",
                "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
                "shared_url_hashes": "b42b12b421;40497ad952;e8cceca8f5",
                "style_group": inst["style_group"],
                "style_confidence": inst["style_confidence"],
                "color_instance_id": inst["color_instance_id"],
                "color_description": inst["color_description"],
                "box_type": "part",
                "box_name": part,
                "bbox_norm_0_1000": fmt(box),
                "status": "manual_demo_candidate",
                "note": inst["note"],
            })
    canvas.save(OUT / "style_demo_overlay.jpg", quality=92)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "style_demo_annotations.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "manual_style_color_instance_demo_candidate_pending_acceptance",
        "image_id": "G0019_candidate_main_b42b12b421",
        "content_asset_hash": "18050c74109af6e9b437933a337c3dfa2ee8c5ca",
        "shared_url_hashes": ["b42b12b421", "40497ad952", "e8cceca8f5"],
        "style_groups": {
            "G0019_SG01": ["G0019_SG01_CI01", "G0019_SG01_CI02"],
            "uncertain": ["G0019_SG_UNKNOWN_CI03"],
        },
        "annotation_rows": int(len(df)),
        "ROI_feature_extracted": False,
        "training": False,
        "evaluation": False,
    }
    (OUT / "style_demo_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()
