# -*- coding: utf-8 -*-
"""Generate E2-A1/E2-A2 crop previews and manifests from qa_package_v3.

No feature extraction, no model training, no formal annotation changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
QA = BASE / "offline_e2a/geometry_review/qa_package_v3"
OUT = BASE / "offline_e2a/experiments/crop_previews_v1"
(OUT / "E2-A1_product_roi_v1/crops").mkdir(parents=True, exist_ok=True)
(OUT / "E2-A1_product_roi_v1/previews").mkdir(parents=True, exist_ok=True)
(OUT / "E2-A2_part_roi_v1/crops").mkdir(parents=True, exist_ok=True)
(OUT / "E2-A2_part_roi_v1/previews").mkdir(parents=True, exist_ok=True)
(OUT / "reports").mkdir(parents=True, exist_ok=True)

b = pd.read_csv(QA / "bbox_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
uniq = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
FONT = "C:/Windows/Fonts/msyh.ttc"

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

def parse(v):
    return [int(float(x)) for x in v.split(",")]

def crop_abs(im, box):
    W, H = im.size
    x1, y1, x2, y2 = box
    return (int(W*x1/1000), int(H*y1/1000), int(W*x2/1000), int(H*y2/1000))

def save_pair_preview(im, crop, overlay_path, title, subtitle):
    max_side = 500
    left = ImageOps.contain(im, (max_side, max_side), Image.Resampling.LANCZOS)
    right = ImageOps.contain(crop, (max_side, max_side), Image.Resampling.LANCZOS)
    bar = 54
    canvas = Image.new("RGB", (left.width + right.width + 18, max(left.height, right.height) + bar), "white")
    d = ImageDraw.Draw(canvas)
    d.text((10, 8), title, fill="black", font=font(20))
    d.text((10, 32), subtitle, fill="#444444", font=font(14))
    canvas.paste(left, (0, bar)); canvas.paste(right, (left.width + 18, bar))
    d.text((8, bar + 6), "original", fill="red", font=font(16))
    d.text((left.width + 26, bar + 6), "crop", fill="red", font=font(16))
    canvas.save(overlay_path, quality=92)

def make_rows(experiment, boxes, rules):
    rows = []
    for _, r in boxes.iterrows():
        iid = r["image_id"]
        u = uniq[iid]
        im = Image.open(u["original_path"]).convert("RGB")
        box = parse(r["bbox_norm_0_1000"])
        cr = im.crop(crop_abs(im, box))
        group, use, note = rules(iid, r)
        safe_name = f"{iid}_{r['name']}".replace("/", "_").replace(" ", "_")
        crop_path = OUT / experiment / "crops" / f"{safe_name}.jpg"
        prev_path = OUT / experiment / "previews" / f"{safe_name}.jpg"
        cr.save(crop_path, quality=92)
        save_pair_preview(im, cr, prev_path, f"{experiment} | {iid} | {r['name']}", f"bbox={r['bbox_norm_0_1000']} | {note}")
        rows.append({
            "experiment": experiment,
            "image_id": iid,
            "priority_ids": u["priority_ids"],
            "roles": u["roles"],
            "box_name": r["name"],
            "box_type": r["box_type"],
            "bbox_norm_0_1000": r["bbox_norm_0_1000"],
            "usage_group": group,
            "include_in_main_metric": use,
            "crop_path": str(crop_path.relative_to(BASE)).replace("\\", "/"),
            "preview_path": str(prev_path.relative_to(BASE)).replace("\\", "/"),
            "note": note,
        })
    return rows

# E2-A1 product ROI rules
A1 = b[b.box_type == "product"].copy()
A1 = A1[A1.image_id.isin(["IMG011","IMG002","IMG008","IMG025","IMG018","IMG027","IMG003","IMG004"])]

def a1_rule(iid, r):
    if iid in ("IMG011", "IMG002"):
        return "clean_main", "yes", "approved product box"
    if iid == "IMG008":
        return "clean_main", "yes", "individual product box; do not merge multiple products"
    if iid == "IMG025":
        return "clean_main", "yes", "approved split product box"
    if iid == "IMG018":
        return "overlap_stress", "no", "candidate ROI; overlap with upper product; report separately"
    if iid == "IMG027":
        return "multi_product_overlap_stress", "no", "multi_product_overlap=yes; two overlapping products; report separately"
    if iid in ("IMG003", "IMG004"):
        return "text_interference_stress", "no", "text remains inside crop; report separately"
    return "other", "no", ""

a1_rows = make_rows("E2-A1_product_roi_v1", A1, a1_rule)
pd.DataFrame(a1_rows).to_csv(OUT / "E2-A1_product_roi_v1/crop_manifest.csv", index=False, encoding="utf-8-sig")

# E2-A2 part ROI rules
A2 = b[b.box_type == "part"].copy()
A2 = A2[A2.image_id.isin(["IMG007","IMG012","IMG025","IMG027"])]
def a2_rule(iid, r):
    name = r["name"]
    if iid == "IMG007":
        if name in ("杯口", "肩带_左", "肩带_右"):
            return "part_roi_main", "yes", "approved visible part ROI"
        if name.startswith("侧比/侧翼"):
            return "part_roi_occlusion_risk", "no", "candidate ROI; arm/hand/background interference risk"
        if name in ("鸡心", "左右罩杯", "下扒"):
            return "part_roi_main", "yes", "approved visible part ROI"
    if name in ("鸡心", "侧比/侧翼"):
        return "excluded_geometry", "no", "not a valid geometry measurement or blocked by overlap"
    return "part_roi_main", "yes", "approved visible part ROI"
a2_rows = make_rows("E2-A2_part_roi_v1", A2, a2_rule)
pd.DataFrame(a2_rows).to_csv(OUT / "E2-A2_part_roi_v1/crop_manifest.csv", index=False, encoding="utf-8-sig")

# QA report
report = {
    "status": "crop_previews_only_no_feature_extraction",
    "source_qa": "qa_package_v3",
    "formal_annotations_modified": False,
    "experiments_started": False,
    "E2-A1_product_roi_v1": {
        "crops": len(a1_rows),
        "clean_main": sum(r["usage_group"] == "clean_main" for r in a1_rows),
        "stress": sum(r["usage_group"] != "clean_main" for r in a1_rows),
    },
    "E2-A2_part_roi_v1": {
        "crops": len(a2_rows),
        "main_part_roi": sum(r["include_in_main_metric"] == "yes" for r in a2_rows),
        "excluded_or_risk": sum(r["include_in_main_metric"] != "yes" for r in a2_rows),
    },
    "invariants": [
        "IMG027 marked multi_product_overlap=yes and excluded from clean main metric",
        "IMG018 excluded from clean main metric",
        "IMG003/IMG004 text-interference stress group only",
        "IMG005 excluded from both experiments",
        "No batch feature extraction performed",
    ],
}
(OUT / "reports/crop_preview_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
