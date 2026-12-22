# -*- coding: utf-8 -*-
"""JST mapping audit and ROI bbox candidate padding for E2-A v2.

No feature extraction, no training, no evaluation.
Outputs candidates only; main-group promotion still requires mapping confirmation.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont, ImageOps

BASE = Path(__file__).resolve().parent
CV = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT = CV / "jst_roi_pad_v2"
(OUT / "previews/products").mkdir(parents=True, exist_ok=True)
(OUT / "previews/parts").mkdir(parents=True, exist_ok=True)
(OUT / "reports").mkdir(parents=True, exist_ok=True)

pairs = pd.read_csv(CV / "pair_coverage_matrix.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
amap = pd.read_csv(BASE / "offline_e2a/labels/image_asset_map.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
labels = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
imgann = pd.read_csv(BASE / "offline_e2a/labels/image_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False)
bbox = pd.read_csv(BASE / "offline_e2a/geometry_review/qa_package_v3/bbox_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
uniq = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
FONT = "C:/Windows/Fonts/msyh.ttc"

def font(sz):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()

def parse(v):
    return [int(round(float(x))) for x in str(v).split(",")]

def fmt(v):
    return ",".join(str(int(x)) for x in v)

def derive_parts(box):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return {
        "左右罩杯": [x1 + int(.15*w), y1 + int(.20*h), x2 - int(.15*w), y1 + int(.64*h)],
        "杯口": [x1 + int(.18*w), y1 + int(.14*h), x2 - int(.18*w), y1 + int(.38*h)],
        "肩带": [x1 + int(.20*w), y1, x2 - int(.20*w), y1 + int(.26*h)],
        "下扒": [x1 + int(.18*w), y1 + int(.60*h), x2 - int(.18*w), min(1000, y1 + int(.86*h))],
    }

def part_family(name):
    n = str(name)
    if "罩杯" in n or "cup" in n.lower():
        return "cup"
    if "杯口" in n or "neckline" in n:
        return "neckline"
    if "肩带" in n or "strap" in n.lower():
        return "strap"
    if "下扒" in n or "band" in n.lower():
        return "underband"
    return ""

def status_for(pid, iid):
    p = labels.loc[pairs[pairs.priority_id == pid].iloc[0]["pair_key"]]
    if pid in ("P02", "P03", "P04", "P12"):
        return "audit_only_mapping_unknown", "no", "mapping not confirmed; data-quality audit only"
    if iid == "IMG005":
        return "excluded_low_resolution", "no", "240x240 low-resolution source"
    if p["mapping_confidence"] == "suspicious" or p["asset_reuse_or_style_mapping"] == "yes_suspected":
        return "suspicious_asset_reuse", "no", "asset reuse/style mapping suspicious"
    if p["mapping_confidence"] != "confirmed":
        return "pending_mapping", "no", "mapping_confidence is not confirmed"
    return "main_candidate", "yes", ""

def make_preview(iid, box, title, path):
    im = Image.open(uniq[iid]["original_path"]).convert("RGB")
    W, H = im.size
    x1, y1, x2, y2 = box
    crop = im.crop((int(W*x1/1000), int(H*y1/1000), int(W*x2/1000), int(H*y2/1000)))
    left = ImageOps.contain(im, (420, 420), Image.Resampling.LANCZOS)
    right = ImageOps.contain(crop, (420, 420), Image.Resampling.LANCZOS)
    bar = 48
    c = Image.new("RGB", (left.width + right.width + 16, max(left.height, right.height) + bar), "white")
    d = ImageDraw.Draw(c)
    d.text((8, 6), title, fill="black", font=font(18))
    c.paste(left, (0, bar)); c.paste(right, (left.width + 16, bar))
    d.text((8, bar + 5), "original", fill="red", font=font(15))
    d.text((left.width + 24, bar + 5), "candidate crop", fill="red", font=font(15))
    c.save(path, quality=92)

mapping_rows = []
bbox_rows = []
preview_count = 0
jst = pairs[pairs.business_line == "jst"].copy()
for _, pr in jst.iterrows():
    pid = pr["priority_id"]
    pk = pr["pair_key"]
    p = labels.loc[pk]
    g = amap[amap.pair_key == pk]
    q = g[g.role == "query"].iloc[0]
    c = g[g.role == "candidate_main"].iloc[0]
    for side, row in [("query", q), ("candidate_main", c)]:
        iid = row.image_id
        st, inc, reason = status_for(pid, iid)
        mapping_rows.append({
            "priority_id": pid, "pair_key": pk, "side": side, "image_id": iid,
            "asset_hash": row.image_asset_hash, "verdict": p["corrected_verdict"],
            "group_id": p["group_id"], "source": p["market_source_type"],
            "mapping_confidence": p["mapping_confidence"],
            "asset_reuse_or_style_mapping": p["asset_reuse_or_style_mapping"],
            "data_quality_audit": p["data_quality_audit"],
            "candidate_status": st, "include_in_main_metric": inc, "reason": reason,
        })

        # Product candidate
        prod = bbox[(bbox.image_id == iid) & (bbox.box_type == "product")]
        if not prod.empty:
            pbox = parse(prod.iloc[0]["bbox_norm_0_1000"]); psrc = "qa_package_v3"
        else:
            pbox = parse(imgann.loc[iid, "product_bbox_norm_0_1000"]); psrc = "image_annotations_v1"
        bbox_rows.append({
            "priority_id": pid, "pair_key": pk, "side": side, "image_id": iid,
            "asset_hash": row.image_asset_hash, "box_type": "product", "box_name": "product",
            "part_family": "", "bbox_norm_0_1000": fmt(pbox), "bbox_source": psrc,
            "candidate_status": st, "include_in_main_metric": inc, "reason": reason,
        })
        make_preview(iid, pbox, f"{pid} {side} {iid} product candidate [{st}]", OUT / "previews/products" / f"{pid}_{side}_{iid}_product.jpg")
        preview_count += 1

        # Part candidates
        existing = bbox[(bbox.image_id == iid) & (bbox.box_type == "part")]
        allowed = existing[existing.name.isin(["左右罩杯", "杯口", "肩带", "肩带_左", "肩带_右", "下扒"])]
        if not allowed.empty:
            part_boxes = [(r["name"], parse(r["bbox_norm_0_1000"]), "qa_package_v3") for _, r in allowed.iterrows()]
        else:
            part_boxes = [(n, b, "derived_from_product_bbox_v2") for n, b in derive_parts(pbox).items()]
        for name, box, src in part_boxes:
            bbox_rows.append({
                "priority_id": pid, "pair_key": pk, "side": side, "image_id": iid,
                "asset_hash": row.image_asset_hash, "box_type": "part", "box_name": name,
                "part_family": part_family(name), "bbox_norm_0_1000": fmt(box), "bbox_source": src,
                "candidate_status": st, "include_in_main_metric": inc, "reason": reason,
            })
            make_preview(iid, box, f"{pid} {side} {iid} {name} [{st}]", OUT / "previews/parts" / f"{pid}_{side}_{iid}_{name}.jpg")
            preview_count += 1

mapping = pd.DataFrame(mapping_rows)
bboxc = pd.DataFrame(bbox_rows)
mapping.to_csv(OUT / "jst_mapping_audit.csv", index=False, encoding="utf-8-sig")
bboxc.to_csv(OUT / "jst_roi_bbox_candidates.csv", index=False, encoding="utf-8-sig")

# coverage matrix after candidate padding
cov_rows = []
for _, pr in jst.iterrows():
    pid = pr["priority_id"]
    sub = bboxc[bboxc.priority_id == pid]
    inc = sub[sub.include_in_main_metric == "yes"]
    qprod = inc[(inc.side == "query") & (inc.box_type == "product")]
    cprod = inc[(inc.side == "candidate_main") & (inc.box_type == "product")]
    qpart = set(inc[(inc.side == "query") & (inc.box_type == "part")].part_family) - {""}
    cpart = set(inc[(inc.side == "candidate_main") & (inc.box_type == "part")].part_family) - {""}
    cov_rows.append({
        "priority_id": pid, "business_line": "jst", "verdict": pr["verdict"], "group_id": pr["group_id"], "source": pr["source"],
        "mapping_confirmed": bool(labels.loc[pr["pair_key"], "mapping_confidence"] == "confirmed"),
        "A1_product_bbox_both": bool(len(qprod) and len(cprod)),
        "A2_part_bbox_both": bool(qpart & cpart),
        "common_part_families": ";".join(sorted(qpart & cpart)),
        "v2_feature_ready": False,
        "promotion_status": "main_candidate_pending_mapping" if pid not in ("P02","P03","P04","P12") else "audit_only",
    })
cov = pd.DataFrame(cov_rows)
cov.to_csv(OUT / "jst_roi_coverage_matrix.csv", index=False, encoding="utf-8-sig")

report = {
    "status": "jst_mapping_audit_and_roi_candidates_only_no_extraction",
    "no_training": True, "no_evaluation": True, "no_feature_extraction": True,
    "jst_pairs": int(len(jst)),
    "jst_endpoints": int(len(mapping)),
    "bbox_candidate_rows": int(len(bboxc)),
    "product_candidates": int((bboxc.box_type == "product").sum()),
    "part_candidates": int((bboxc.box_type == "part").sum()),
    "preview_count": int(preview_count),
    "candidate_status_counts": mapping.candidate_status.value_counts().to_dict(),
    "main_eligible_after_candidates": int((cov.A1_product_bbox_both | cov.A2_part_bbox_both).sum()),
    "mapping_confirmed_pairs": int(cov.mapping_confirmed.sum()),
    "decision": "All JST mapping_confidence remain unknown/suspicious; ROI candidates generated but not promoted to main group. v2 extraction remains blocked until mapping confirmation.",
}
(OUT / "reports/jst_roi_pad_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(report, ensure_ascii=False, indent=2))
print("\nCoverage:")
print(cov[["priority_id","verdict","group_id","source","mapping_confirmed","A1_product_bbox_both","A2_part_bbox_both","common_part_families","promotion_status"]].to_string(index=False))
