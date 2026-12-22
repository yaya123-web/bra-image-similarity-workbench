# -*- coding: utf-8 -*-
"""Create qa_package_v2 with only the four requested reworks.

Reworks:
1. IMG018 pink product box: fix out-of-range y2.
2. IMG025/IMG027: split product box into upper and lower products.
3. IMG007: tighten strap, neckline, side-wing boxes.
4. IMG005 continuous measurements: downgrade to not_measurable.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
SRC = BASE / "offline_e2a/geometry_review/qa_package"
OUT = BASE / "offline_e2a/geometry_review/qa_package_v2"
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT)

UNIQ = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
FONTP = "C:/Windows/Fonts/msyh.ttc"

def font(sz):
    try:
        return ImageFont.truetype(FONTP, sz)
    except Exception:
        return ImageFont.load_default()

b = pd.read_csv(OUT / "bbox_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
m = pd.read_csv(OUT / "measurement_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

rework_rows = []

# 1. IMG018 pink product box
mask = (b.image_id == "IMG018") & (b.name == "bra_4_pink")
b.loc[mask, "bbox_norm_0_1000"] = "420,650,880,990"
b.loc[mask, "status"] = "reviewed_candidate_v2"
b.loc[mask, "note"] = "rework: y2 clamped from 1120 to 990, within 0-1000"
rework_rows.append({"image_id": "IMG018", "item": "bra_4_pink", "rework": "fix out-of-range y2", "old": "420,650,880,1120", "new": "420,650,880,990", "status": "reviewed_candidate_v2"})

# 2. Split IMG025/IMG027 product boxes
for iid, boxes in {
    "IMG025": [
        ("product_top_beige", "230,40,850,520", "upper beige product only"),
        ("product_bottom_white", "130,330,760,880", "lower white product only"),
    ],
    "IMG027": [
        ("product_top_white", "180,90,720,560", "upper white product only"),
        ("product_bottom_green", "270,330,850,870", "lower green product only"),
    ],
}.items():
    old = b[(b.image_id == iid) & (b.box_type == "product")]["bbox_norm_0_1000"].tolist()
    b = b[~((b.image_id == iid) & (b.box_type == "product"))]
    src = b[b.image_id == iid].iloc[0].to_dict()
    for name, box, note in boxes:
        row = src.copy()
        row.update({"box_type": "product", "name": name, "bbox_norm_0_1000": box, "status": "reviewed_candidate_v2", "note": "rework: " + note})
        b = pd.concat([b, pd.DataFrame([row])], ignore_index=True)
        rework_rows.append({"image_id": iid, "item": name, "rework": "split product bbox", "old": ";".join(old), "new": box, "status": "reviewed_candidate_v2"})

# 3. Tighten IMG007 neckline, straps, side wings
for name in ["杯口", "肩带", "侧比/侧翼"]:
    b = b[~((b.image_id == "IMG007") & (b.name == name))]
src = b[b.image_id == "IMG007"].iloc[0].to_dict()
tight = [
    ("杯口", "190,340,710,520", "tightened lace neckline, less upper-chest skin"),
    ("肩带_左", "235,130,330,390", "left strap only"),
    ("肩带_右", "605,130,700,390", "right strap only"),
    ("侧比/侧翼_左", "150,410,270,660", "left side wing only"),
    ("侧比/侧翼_右", "650,410,760,660", "right side wing only"),
]
for name, box, note in tight:
    row = src.copy(); row.update({"name": name, "bbox_norm_0_1000": box, "status": "reviewed_candidate_v2", "note": "rework: " + note})
    b = pd.concat([b, pd.DataFrame([row])], ignore_index=True)
    rework_rows.append({"image_id": "IMG007", "item": name, "rework": "tighten ROI", "old": "see qa_package_v1", "new": box, "status": "reviewed_candidate_v2"})

# 4. Downgrade IMG005 continuous values
mask = (m.image_id == "IMG005") & (m.measurement_status != "not_measurable")
for i in m[mask].index:
    old = f"{m.loc[i,'reviewed_value']} / {m.loc[i,'measurement_status']}"
    m.loc[i, "reviewed_value"] = ""
    m.loc[i, "measurement_status"] = "not_measurable"
    m.loc[i, "note"] = "rework: low-res 240x240 estimate, not accepted as measured"
    rework_rows.append({"image_id": "IMG005", "item": m.loc[i, "continuous_name"], "rework": "downgrade continuous measurement", "old": old, "new": "not_measurable", "status": "reviewed_candidate_v2"})

b.to_csv(OUT / "bbox_review.csv", index=False, encoding="utf-8-sig")
m.to_csv(OUT / "measurement_review.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(rework_rows).to_csv(OUT / "rework_summary.csv", index=False, encoding="utf-8-sig")

# Regenerate overlays only for reworked images
COLORS = {"product": "magenta", "左右罩杯": "red", "鸡心": "orange", "杯口": "yellow", "肩带": "lime", "肩带_左": "lime", "肩带_右": "lime", "下扒": "cyan", "侧比/侧翼": "blue", "侧比/侧翼_左": "blue", "侧比/侧翼_右": "blue"}
def draw(iid):
    u = UNIQ[iid]; im = Image.open(u["original_path"]).convert("RGB")
    maxside = 1100; scale = min(maxside / im.width, maxside / im.height, 1.0)
    disp = im.resize((int(im.width*scale), int(im.height*scale)), Image.Resampling.LANCZOS)
    bar = 46
    canvas = Image.new("RGB", (disp.width, disp.height+bar), "white"); canvas.paste(disp,(0,bar))
    d = ImageDraw.Draw(canvas); d.text((10,10), f"{iid} | reviewed candidate v2 boxes", fill="black", font=font(22))
    for _, r in b[b.image_id == iid].iterrows():
        try: x1,y1,x2,y2 = [int(v) for v in r["bbox_norm_0_1000"].split(",")]
        except: continue
        px = [int(x1/1000*disp.width), int(y1/1000*disp.height), int(x2/1000*disp.width), int(y2/1000*disp.height)]
        col = COLORS.get(r["name"], "magenta" if r["box_type"]=="product" else "red")
        d.rectangle([px[0], px[1]+bar, px[2], px[3]+bar], outline=col, width=4)
        d.text((px[0], max(bar, px[1]+bar-24)), r["name"], fill=col, font=font(15))
    p = OUT / "bbox_overlay" / f"{iid}_bbox_review_v2.jpg"; canvas.save(p, quality=92)

for iid in ["IMG018", "IMG025", "IMG027", "IMG007"]:
    draw(iid)

report = {
    "status": "rework_v2_pending_second_round_acceptance",
    "formal_annotations_modified": False,
    "experiments_started": False,
    "bbox_rows": int(len(b)),
    "measurement_rows": int(len(m)),
    "rework_rows": int(len(rework_rows)),
    "reworked_overlays": [f"bbox_overlay/{i}_bbox_review_v2.jpg" for i in ["IMG018","IMG025","IMG027","IMG007"]],
    "unchanged_from_v1": "All accepted boxes and non-reworked overlays retained unchanged.",
}
(OUT / "qa_report_v2.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
