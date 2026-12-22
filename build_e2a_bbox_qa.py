# -*- coding: utf-8 -*-
"""Build bbox QA package for GPT visual inspection.

Outputs:
offline_e2a/geometry_review/qa_package/
  bbox_review.csv
  measurement_review.csv
  bbox_overlay/*.jpg
  qa_report.json

All reviewed boxes are candidate QA boxes from original images, not applied to formal annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
G = BASE / "offline_e2a/geometry_review"
OUT = G / "qa_package"
(OV := OUT / "bbox_overlay").mkdir(parents=True, exist_ok=True)
UNIQ = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")

FONTP = "C:/Windows/Fonts/msyh.ttc"
def font(sz):
    try:
        return ImageFont.truetype(FONTP, sz)
    except Exception:
        return ImageFont.load_default()

PARTS = ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼"]
COLORS = {
    "左右罩杯": "red", "鸡心": "orange", "杯口": "yellow",
    "肩带": "lime", "下扒": "cyan", "侧比/侧翼": "blue",
}
PRODUCT_COLOR = "magenta"

# Reviewed candidate boxes. Coordinates are normalized 0-1000.
# Product-level boxes for P13/P14/P19, part boxes for P15/P16/P08-P10.
BOXES = {
    # Product region QA
    "IMG011": [("product", "product", "P13:query", [335, 500, 805, 790], "front-clasp bra; avoid face/hands where possible; lower band included")],
    "IMG002": [("product", "product", "P13:candidate_main", [305, 540, 805, 845], "bra includes side wings and lower band; user flagged previous box too small")],
    "IMG008": [
        ("product", "bra_1_beige", "P14:query", [440, 120, 795, 470], "top beige bra"),
        ("product", "bra_2_white", "P14:query", [520, 270, 890, 630], "white bra"),
        ("product", "bra_3_blue", "P14:query", [350, 410, 720, 780], "blue bra"),
        ("product", "bra_4_pink", "P14:query", [455, 610, 850, 960], "front pink bra; likely target"),
    ],
    "IMG018": [
        ("product", "bra_1_beige", "P14:candidate_main", [180, 0, 650, 470], "top beige bra"),
        ("product", "bra_2_white", "P14:candidate_main", [360, 190, 790, 690], "white bra"),
        ("product", "bra_3_blue", "P14:candidate_main", [260, 420, 700, 850], "blue bra"),
        ("product", "bra_4_pink", "P14:candidate_main", [420, 650, 880, 1120], "front pink bra; likely target"),
    ],
    "IMG004": [("product", "product", "P19:query", [130, 140, 880, 830], "large central text covers cups; cropping cannot remove text")],
    "IMG003": [("product", "product", "P19:candidate_main", [150, 150, 880, 850], "central text covers cup area; brand badge at top")],
    # Part boxes for shared query P15/P16
    "IMG012": [
        ("product", "white_bra", "P15/P16:query", [205, 80, 700, 500], "upper white bra"),
        ("product", "beige_bra", "P15/P16:query", [270, 300, 770, 800], "lower beige bra"),
        ("part", "左右罩杯", "P15/P16:query", [230, 130, 660, 390], "white bra cups"),
        ("part", "鸡心", "P15/P16:query", [430, 300, 520, 420], "white bra gore partially visible"),
        ("part", "杯口", "P15/P16:query", [235, 120, 660, 290], "white bra neckline"),
        ("part", "肩带", "P15/P16:query", [270, 60, 620, 180], "white bra straps"),
        ("part", "下扒", "P15/P16:query", [235, 380, 645, 490], "white bra underband"),
        ("part", "侧比/侧翼", "P15/P16:query", [205, 240, 700, 430], "white bra side wings"),
    ],
    "IMG027": [
        ("product", "product", "P15:candidate_main", [190, 90, 850, 870], "two-piece flat lay, upper white + lower green"),
        ("part", "左右罩杯", "P15:candidate_main", [230, 165, 785, 470], "upper white cups"),
        ("part", "鸡心", "P15:candidate_main", [470, 330, 555, 460], "uncertain due overlap"),
        ("part", "杯口", "P15:candidate_main", [235, 145, 780, 330], "upper white neckline"),
        ("part", "肩带", "P15:candidate_main", [285, 80, 690, 240], "upper white straps"),
        ("part", "下扒", "P15:candidate_main", [240, 445, 745, 545], "upper white underband"),
        ("part", "侧比/侧翼", "P15:candidate_main", [190, 300, 850, 505], "upper white side wings"),
    ],
    "IMG025": [
        ("product", "product", "P16:candidate_main", [130, 40, 860, 880], "beige + white flat lay"),
        ("part", "左右罩杯", "P16:candidate_main", [260, 150, 830, 400], "beige upper cups"),
        ("part", "鸡心", "P16:candidate_main", [520, 300, 610, 420], "beige upper gore uncertain"),
        ("part", "杯口", "P16:candidate_main", [260, 110, 830, 300], "beige upper neckline"),
        ("part", "肩带", "P16:candidate_main", [390, 25, 790, 260], "beige upper straps"),
        ("part", "下扒", "P16:candidate_main", [260, 390, 830, 520], "beige upper underband"),
        ("part", "侧比/侧翼", "P16:candidate_main", [230, 260, 850, 480], "beige upper side wings"),
    ],
    "IMG007": [
        ("product", "product", "P08/P09/P10:query", [140, 110, 760, 780], "black lace bra, model pose"),
        ("part", "左右罩杯", "P08/P09/P10:query", [180, 300, 720, 650], "black lace cups"),
        ("part", "鸡心", "P08/P09/P10:query", [455, 520, 560, 650], "deep V gore"),
        ("part", "杯口", "P08/P09/P10:query", [200, 260, 700, 470], "lace neckline"),
        ("part", "肩带", "P08/P09/P10:query", [220, 120, 690, 340], "straps"),
        ("part", "下扒", "P08/P09/P10:query", [230, 630, 700, 760], "underband"),
        ("part", "侧比/侧翼", "P08/P09/P10:query", [150, 390, 750, 690], "side wings"),
    ],
    "IMG005": [
        ("product", "product", "P08/P09/P10:candidate_main", [180, 90, 820, 830], "red lace bra; low-res 240x240 source"),
        ("part", "左右罩杯", "P08/P09/P10:candidate_main", [230, 300, 760, 660], "red lace cups"),
        ("part", "鸡心", "P08/P09/P10:candidate_main", [460, 500, 560, 630], "deep V gore"),
        ("part", "杯口", "P08/P09/P10:candidate_main", [230, 250, 750, 490], "lace neckline"),
        ("part", "肩带", "P08/P09/P10:candidate_main", [250, 90, 720, 340], "straps"),
        ("part", "下扒", "P08/P09/P10:candidate_main", [240, 640, 740, 790], "underband"),
        ("part", "侧比/侧翼", "P08/P09/P10:candidate_main", [180, 390, 810, 710], "side wings"),
    ],
}

MEAS = {
    ("IMG012", "肩带"): ("strap_width_over_cup_width", "0.12", "measured_candidate", "upper white bra straps visually thin"),
    ("IMG012", "左右罩杯"): ("cup_width_over_cup_height", "1.25", "measured_candidate", "upper white bra"),
    ("IMG012", "鸡心"): ("gore_height_over_cup_height", "0.30", "uncertain", "partly visible/overlap"),
    ("IMG012", "下扒"): ("underband_height_over_cup_height", "0.28", "measured_candidate", "upper white bra"),
    ("IMG012", "侧比/侧翼"): ("side_wing_height_over_cup_height", "0.50", "not_measurable", "two overlapping products"),
    ("IMG027", "肩带"): ("strap_width_over_cup_width", "0.11", "measured_candidate", "thin straps"),
    ("IMG027", "左右罩杯"): ("cup_width_over_cup_height", "1.30", "measured_candidate", "upper white bra"),
    ("IMG027", "鸡心"): ("gore_height_over_cup_height", "0.25", "uncertain", "center partly occluded"),
    ("IMG027", "下扒"): ("underband_height_over_cup_height", "0.26", "measured_candidate", "upper white bra"),
    ("IMG027", "侧比/侧翼"): ("side_wing_height_over_cup_height", "0.55", "not_measurable", "multi-product overlap"),
    ("IMG025", "肩带"): ("strap_width_over_cup_width", "0.14", "measured_candidate", "beige bra straps medium-thin"),
    ("IMG025", "左右罩杯"): ("cup_width_over_cup_height", "1.45", "measured_candidate", "beige upper cups wider/shallower"),
    ("IMG025", "鸡心"): ("gore_height_over_cup_height", "0.18", "uncertain", "soft cup gore not clear"),
    ("IMG025", "下扒"): ("underband_height_over_cup_height", "0.30", "measured_candidate", "beige upper bra"),
    ("IMG025", "侧比/侧翼"): ("side_wing_height_over_cup_height", "0.60", "not_measurable", "multi-product overlap"),
    ("IMG007", "肩带"): ("strap_width_over_cup_width", "0.10", "measured_candidate", "thin straps"),
    ("IMG007", "左右罩杯"): ("cup_width_over_cup_height", "1.15", "measured_candidate", "black lace cups"),
    ("IMG007", "鸡心"): ("gore_height_over_cup_height", "0.35", "measured_candidate", "deep V gore"),
    ("IMG007", "下扒"): ("underband_height_over_cup_height", "0.24", "measured_candidate", "narrow band"),
    ("IMG007", "侧比/侧翼"): ("side_wing_height_over_cup_height", "0.52", "measured_candidate", "visible side wings"),
    ("IMG005", "肩带"): ("strap_width_over_cup_width", "0.09", "measured_candidate", "low-res estimate"),
    ("IMG005", "左右罩杯"): ("cup_width_over_cup_height", "1.12", "measured_candidate", "low-res estimate"),
    ("IMG005", "鸡心"): ("gore_height_over_cup_height", "0.32", "measured_candidate", "deep V gore, low-res"),
    ("IMG005", "下扒"): ("underband_height_over_cup_height", "0.22", "measured_candidate", "low-res estimate"),
    ("IMG005", "侧比/侧翼"): ("side_wing_height_over_cup_height", "0.50", "not_measurable", "low-res source"),
}

def draw_overlay(iid):
    u = UNIQ[iid]
    src = Path(u["original_path"])
    im = Image.open(src).convert("RGB")
    W, H = im.size
    maxside = 1100
    scale = min(maxside / W, maxside / H, 1.0)
    disp = im.resize((int(W * scale), int(H * scale)), Image.Resampling.LANCZOS)
    d = ImageDraw.Draw(disp)
    f = font(max(14, int(18 * scale)))
    # add top title bar
    bar = 46
    canvas = Image.new("RGB", (disp.width, disp.height + bar), "white")
    canvas.paste(disp, (0, bar))
    dd = ImageDraw.Draw(canvas)
    dd.text((10, 10), f"{iid} | {u['priority_ids']} | reviewed candidate boxes", fill="black", font=font(22))
    for btype, name, role, box, note in BOXES[iid]:
        x1, y1, x2, y2 = box
        px = [int(x1 / 1000 * disp.width), int(y1 / 1000 * disp.height), int(x2 / 1000 * disp.width), int(y2 / 1000 * disp.height)]
        col = PRODUCT_COLOR if btype == "product" else COLORS.get(name, "red")
        dd.rectangle([px[0], px[1] + bar, px[2], px[3] + bar], outline=col, width=4)
        dd.text((px[0], max(bar, px[1] + bar - 24)), f"{name}", fill=col, font=f)
    p = OV / f"{iid}_bbox_review.jpg"
    canvas.save(p, quality=92)
    return p

def main():
    rows = []
    for iid, items in BOXES.items():
        u = UNIQ[iid]
        for btype, name, role, box, note in items:
            rows.append({
                "image_id": iid,
                "priority_ids": u["priority_ids"],
                "roles": u["roles"],
                "role": role,
                "box_type": btype,
                "name": name,
                "bbox_norm_0_1000": ",".join(map(str, box)),
                "image_w": Image.open(u["original_path"]).size[0],
                "image_h": Image.open(u["original_path"]).size[1],
                "bbox_source": "manual_visual_review_from_original",
                "status": "reviewed_candidate",
                "note": note,
            })
    pd.DataFrame(rows).to_csv(OUT / "bbox_review.csv", index=False, encoding="utf-8-sig")

    mrows = []
    for (iid, part), (name, val, status, note) in MEAS.items():
        mrows.append({
            "image_id": iid, "part": part, "continuous_name": name,
            "reviewed_value": val, "measurement_status": status,
            "image_source": "original", "bbox_source": "manual_visual_review_from_original",
            "note": note,
        })
    pd.DataFrame(mrows).to_csv(OUT / "measurement_review.csv", index=False, encoding="utf-8-sig")

    overlay_paths = []
    for iid in BOXES:
        overlay_paths.append(str(draw_overlay(iid).relative_to(BASE)).replace("\\", "/"))

    report = {
        "status": "reviewed_candidate_pending_GPT_visual_acceptance",
        "formal_annotations_modified": False,
        "bbox_rows": len(rows),
        "measurement_rows": len(mrows),
        "overlay_images": overlay_paths,
        "product_region_images": ["IMG011", "IMG002", "IMG008", "IMG018", "IMG004", "IMG003"],
        "part_geometry_images": ["IMG012", "IMG027", "IMG025", "IMG007", "IMG005"],
        "invariants": [
            "Do not use these boxes as final training labels until GPT/user accepts overlays",
            "P19 text is recorded separately; cropping does not remove text",
            "P14 multi-product images include individual product boxes and exclude black object",
            "P08-P10 reuse the same two unique assets; review once and reference from all pairs",
        ],
    }
    (OUT / "qa_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
