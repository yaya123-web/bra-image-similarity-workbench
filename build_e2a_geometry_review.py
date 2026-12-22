# -*- coding: utf-8 -*-
"""Build minimal geometry-review package for E2-A.

Review scope:
1) P13/P14/P19 product-region bbox review
2) P15/P16 + P08-P10 part bbox / continuous measurements review
3) P02/P03 data-quality asset mapping review

No model training, no crop experiment, no changes to formal annotations.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/geometry_review"
(OUT / "sheets").mkdir(parents=True, exist_ok=True)
L = BASE / "offline_e2a/labels"

uniq = pd.read_csv(L / "unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
img = pd.read_csv(L / "image_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
parts = pd.read_csv(L / "part_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
pairs = pd.read_csv(L / "pair_structure_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

UNIQ = uniq.set_index("image_id", drop=False).to_dict(orient="index")
IMG = img.set_index("image_id", drop=False).to_dict(orient="index")
PART = {(r["image_id"], r["part"]): r.to_dict() for _, r in parts.iterrows()}

FONT_PATH = "C:/Windows/Fonts/msyh.ttc"


def font(size):
    try:
        return ImageFont.truetype(FONT_PATH, size)
    except Exception:
        return ImageFont.load_default()


def parse_box(v):
    if not v or "," not in v:
        return None
    try:
        return [int(float(x)) for x in v.split(",")]
    except Exception:
        return None


def scale_box(box, im_size, tile_size):
    x1, y1, x2, y2 = box
    W, H = im_size
    scale = min(tile_size[0] / W, tile_size[1] / H)
    nw, nh = int(W * scale), int(H * scale)
    ox = (tile_size[0] - nw) // 2
    oy = (tile_size[1] - nh) // 2
    return [ox + x1 / 1000 * nw, oy + y1 / 1000 * nh, ox + x2 / 1000 * nw, oy + y2 / 1000 * nh]


def make_sheet(image_ids, title, path, draw_parts=False):
    f_small, f_med = font(16), font(20)
    tile, label_h = 420, 88
    cols = 3
    rows = (len(image_ids) + cols - 1) // cols
    W = cols * tile + (cols + 1) * 14
    H = rows * (tile + label_h) + (rows + 1) * 14 + 44
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((14, 10), title, fill="black", font=f_med)
    colors = ["red", "blue", "green", "orange", "purple", "brown"]
    part_order = ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼"]
    for j, iid in enumerate(image_ids):
        x = 14 + (j % cols) * (tile + 14)
        y = 44 + 14 + (j // cols) * (tile + label_h + 14)
        path_orig = Path(UNIQ[iid]["original_path"])
        im = Image.open(path_orig).convert("RGB")
        th = ImageOps.contain(im, (tile, tile), Image.Resampling.LANCZOS)
        tile_im = Image.new("RGB", (tile, tile), "white")
        tile_im.paste(th, ((tile - th.width) // 2, (tile - th.height) // 2))
        td = ImageDraw.Draw(tile_im)
        pb = parse_box(IMG[iid].get("product_bbox_norm_0_1000", ""))
        if pb:
            td.rectangle(scale_box(pb, im.size, (tile, tile)), outline="red", width=3)
        if draw_parts:
            for k, part in enumerate(part_order):
                rec = PART.get((iid, part), {})
                b = parse_box(rec.get("region_norm_0_1000", ""))
                if b:
                    td.rectangle(scale_box(b, im.size, (tile, tile)), outline=colors[k], width=2)
        sheet.paste(tile_im, (x, y))
        roles = UNIQ[iid]["roles"]
        if len(roles) > 80:
            roles = roles[:77] + "..."
        d.text((x, y + tile + 3), iid, fill="black", font=f_med)
        d.text((x, y + tile + 28), roles, fill="#333333", font=f_small)
        d.text((x, y + tile + 52), "red=product box" + ("; colored=parts" if draw_parts else ""), fill="#666666", font=f_small)
    sheet.save(path, quality=92)
    print("wrote", path)


# Group definitions by unique image assets
G1 = ["IMG011", "IMG002", "IMG008", "IMG018", "IMG004", "IMG003"]
G2 = ["IMG012", "IMG027", "IMG025", "IMG007", "IMG005"]
G3 = ["IMG019", "IMG022"]

# Manifest across all 13 unique assets
manifest_rows = []
for group, ids in (("G1_product_region", G1), ("G2_part_geometry", G2), ("G3_data_quality", G3)):
    for iid in ids:
        u = UNIQ[iid]
        i = IMG[iid]
        manifest_rows.append({
            "review_group": group,
            "image_id": iid,
            "priority_ids": u["priority_ids"],
            "roles": u["roles"],
            "asset_reuse_group": u["asset_reuse_group"],
            "original_path": u["original_path"],
            "current_product_bbox": i["product_bbox_norm_0_1000"],
            "bbox_source": "estimated_from_montage",
            "review_status": "pending",
            "reviewed_product_bbox": "",
            "reviewed_part_boxes": "",
            "measurement_reviewed": "",
            "reviewer": "",
            "notes": "",
        })
pd.DataFrame(manifest_rows).to_csv(OUT / "geometry_review_manifest.csv", index=False, encoding="utf-8-sig")

# Product region review template: 6 rows
prod_rows = []
for iid in G1:
    u, i = UNIQ[iid], IMG[iid]
    prod_rows.append({
        "review_group": "G1_product_region",
        "image_id": iid,
        "priority_ids": u["priority_ids"],
        "roles": u["roles"],
        "original_path": u["original_path"],
        "current_product_bbox_norm_0_1000": i["product_bbox_norm_0_1000"],
        "reviewed_product_bbox_norm_0_1000": "",
        "target_item_id": "",
        "product_count_confirmed": "",
        "promo_or_text_inside_box": "",
        "black_or_foreign_object_inside_box": "",
        "box_boundary_ok": "",
        "review_status": "pending",
        "reviewer": "",
        "notes": "",
    })
pd.DataFrame(prod_rows).to_csv(OUT / "product_region_review_template.csv", index=False, encoding="utf-8-sig")

# Part geometry review template: 5 unique images x 6 spatial parts = 30 rows
part_rows = []
for iid in G2:
    for part in ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼"]:
        rec = PART[(iid, part)]
        part_rows.append({
            "review_group": "G2_part_geometry",
            "image_id": iid,
            "priority_ids": UNIQ[iid]["priority_ids"],
            "part": part,
            "visibility_current": rec["visibility"],
            "current_bbox_norm_0_1000": rec["region_norm_0_1000"],
            "reviewed_bbox_norm_0_1000": "",
            "continuous_name": rec["continuous_name"],
            "current_value": rec["continuous_value"],
            "reviewed_value": "",
            "measurement_status_current": rec["measurement_status"],
            "measurement_status_reviewed": "",
            "bbox_boundary_ok": "",
            "review_status": "pending",
            "reviewer": "",
            "notes": "",
        })
pd.DataFrame(part_rows).to_csv(OUT / "part_geometry_review_template.csv", index=False, encoding="utf-8-sig")

# Data quality review template: 2 rows
dq_rows = []
for iid in G3:
    u, i = UNIQ[iid], IMG[iid]
    dq_rows.append({
        "review_group": "G3_data_quality",
        "image_id": iid,
        "priority_ids": u["priority_ids"],
        "roles": u["roles"],
        "pair_keys": u["pair_keys"],
        "asset_reuse_group": u["asset_reuse_group"],
        "current_product_bbox_norm_0_1000": i["product_bbox_norm_0_1000"],
        "image_identity_confidence_current": "unknown",
        "mapping_confidence_current": "unknown",
        "same_asset_as_other_product_key": "",
        "reviewed_image_identity_confidence": "",
        "reviewed_mapping_confidence": "",
        "review_status": "pending",
        "reviewer": "",
        "notes": "P02/P03 mapping remains unknown until verified",
    })
pd.DataFrame(dq_rows).to_csv(OUT / "data_quality_asset_review_template.csv", index=False, encoding="utf-8-sig")

# Contact sheets with current boxes
make_sheet(G1, "G1 product region review - current red product bbox", OUT / "sheets/G1_product_region.jpg", draw_parts=False)
make_sheet(G2, "G2 part geometry review - red product bbox, colored part bboxes", OUT / "sheets/G2_part_geometry.jpg", draw_parts=True)
make_sheet(G3, "G3 data quality asset review - current red product bbox", OUT / "sheets/G3_data_quality.jpg", draw_parts=False)

scope = {
    "decision": "minimum geometry review only; no formal annotation rewrite; no E2-A1/E2-A2 experiments yet",
    "review_groups": {
        "G1_product_region": {"pairs": ["P13", "P14", "P19"], "unique_images": G1},
        "G2_part_geometry": {"pairs": ["P15", "P16", "P08", "P09", "P10"], "unique_images": G2},
        "G3_data_quality": {"pairs": ["P02", "P03"], "unique_images": G3},
    },
    "unique_images_to_review": len(set(G1 + G2 + G3)),
    "templates": {
        "manifest": "geometry_review_manifest.csv",
        "product_region": "product_region_review_template.csv",
        "part_geometry": "part_geometry_review_template.csv",
        "data_quality": "data_quality_asset_review_template.csv",
    },
    "invariants": [
        "Do not change corrected_verdict",
        "Do not mark P02/P03 mapping_confidence as confirmed without asset audit",
        "Do not treat montage-estimated bboxes as high-precision labels",
        "Do not launch E2-A1/E2-A2 before review completion",
    ],
}
(OUT / "geometry_review_scope.json").write_text(json.dumps(scope, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(scope, ensure_ascii=False, indent=2))
