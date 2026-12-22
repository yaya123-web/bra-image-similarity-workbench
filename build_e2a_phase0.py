# -*- coding: utf-8 -*-
"""E2-A 第0步/第1步：建立独立目录、固定标签、图片资产去重、P15/P16试标。

只使用本地 CSV / 图片缓存，不连接数据库，不跑模型。
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
SRC = BASE / "e2a_review"
OUT = BASE / "offline_e2a"
CACHE = BASE / "p2_cache"

for d in ("labels", "images/originals", "images/crops", "features", "reports"):
    (OUT / d).mkdir(parents=True, exist_ok=True)

priority = pd.read_csv(SRC / "priority19_visual_checklist.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
image_rows = pd.read_csv(SRC / "annotation_image_level.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

# ---------- Step 1: fixed labels ----------
label_cols = [
    "priority_id", "pair_key", "verdict", "business_line", "group_id",
    "market_source_type", "market_key", "candidate_key",
    "标签可信度", "mapping_confidence", "asset_reuse_or_style_mapping",
    "primary_root_cause", "secondary_root_causes", "pair_review_note",
    "next_action_group", "need_zoom", "corrected_verdict", "label_confidence",
]
labels = priority[label_cols].copy()
labels["fixed_verdict"] = labels["corrected_verdict"]
labels["fixed_label_source"] = "2026-12-18 E2-A 人工复核"
labels["data_quality_audit"] = ""
labels.loc[labels["priority_id"].isin(["P02", "P03", "P04", "P12"]), "data_quality_audit"] = "yes"
labels.loc[labels["priority_id"] == "P16", "data_quality_audit"] = "yes"
# P02/P03/P04/P12 explicitly diff; P16 diff; others already corrected verdict.
for pid in ["P02", "P03", "P04", "P12", "P16"]:
    labels.loc[labels["priority_id"] == pid, "fixed_verdict"] = "diff"
# Duplicate/association groups
def dup_group(pid):
    if pid in ("P02", "P03"):
        return "A"
    if pid in ("P05", "P06", "P07"):
        return "B"
    if pid in ("P08", "P09", "P10"):
        return "C"
    return ""
labels["duplicate_group"] = labels["priority_id"].map(dup_group)
labels["review_status"] = "pending"
labels.to_csv(OUT / "labels/priority19_annotations.csv", index=False, encoding="utf-8-sig")

# ---------- Step 0: image asset dedup ----------
# Asset identity uses content hash from p2_cache. URL hash is kept for traceability.
unique_by_hash = {}
for _, r in image_rows.iterrows():
    ah = r.get("image_asset_hash", "")
    if not ah:
        continue
    rec = unique_by_hash.setdefault(ah, {
        "image_asset_hash": ah,
        "image_url_hash": r.get("image_url_hash", ""),
        "image_url": r.get("image_url", ""),
        "roles": [],
        "priority_ids": [],
        "pair_keys": [],
        "asset_reuse_group": "",
    })
    rec["roles"].append(f"{r['priority_id']}:{r['role']}")
    if r["priority_id"] not in rec["priority_ids"]:
        rec["priority_ids"].append(r["priority_id"])
    if r["pair_key"] not in rec["pair_keys"]:
        rec["pair_keys"].append(r["pair_key"])

# Assign reuse groups by known pair clusters, based on hash-sharing.
def cluster_for(pids):
    s = set(pids)
    if s.issubset({"P02", "P03"}):
        return "REUSE_A"
    if s.issubset({"P05", "P06", "P07"}):
        return "REUSE_B"
    if s.issubset({"P08", "P09", "P10"}):
        return "REUSE_C"
    if s.issubset({"P15", "P16"}):
        return "REUSE_D"
    return ""

for ah, rec in unique_by_hash.items():
    rec["asset_reuse_group"] = cluster_for(rec["priority_ids"])

unique = sorted(unique_by_hash.values(), key=lambda x: x["image_asset_hash"])
for i, rec in enumerate(unique, 1):
    rec["image_id"] = f"IMG{i:03d}"
    rec["roles"] = ";".join(rec["roles"])
    rec["priority_ids"] = ";".join(rec["priority_ids"])
    rec["pair_keys"] = ";".join(rec["pair_keys"])
    # copy original once per unique asset
    src = CACHE / (rec["image_url_hash"] + ".img")
    ext = ".img"
    if src.exists():
        try:
            im = Image.open(src)
            ext = ("." + (im.format or "JPEG").lower()).replace(".jpeg", ".jpg")
        except Exception:
            pass
        dst = OUT / "images/originals" / (rec["image_id"] + ext)
        shutil.copyfile(src, dst)
        rec["original_path"] = str(dst.relative_to(BASE)).replace("\\", "/")
    else:
        rec["original_path"] = ""

unique_cols = ["image_id", "image_asset_hash", "image_url_hash", "image_url", "priority_ids", "roles", "pair_keys", "asset_reuse_group", "original_path"]
uniq_df = pd.DataFrame(unique)[unique_cols]
uniq_df.to_csv(OUT / "labels/unique_image_assets.csv", index=False, encoding="utf-8-sig")

# role -> canonical image id map
hash_to_id = {r["image_asset_hash"]: r["image_id"] for r in unique}
role_map = image_rows[["priority_id", "pair_key", "role", "image_url_hash", "image_asset_hash"]].copy()
role_map["image_id"] = role_map["image_asset_hash"].map(hash_to_id)
role_map.to_csv(OUT / "labels/image_asset_map.csv", index=False, encoding="utf-8-sig")

# ---------- Duplicate group audit ----------
dup_audit = {
    "dedup_rule": "image_asset_hash = SHA1 of cached image bytes; URL hash kept separately",
    "endpoint_rows": int(len(image_rows)),
    "unique_image_assets": int(len(uniq_df)),
    "groups": {},
}
for g in ["REUSE_A", "REUSE_B", "REUSE_C", "REUSE_D"]:
    gg = uniq_df[uniq_df["asset_reuse_group"] == g]
    dup_audit["groups"][g] = {
        "pairs": sorted({p for s in gg["priority_ids"] for p in s.split(";")}),
        "unique_assets": int(len(gg)),
        "assets": gg[["image_id", "image_asset_hash", "roles"]].to_dict(orient="records"),
    }
(OUT / "reports/asset_reuse_audit.json").write_text(json.dumps(dup_audit, ensure_ascii=False, indent=2), encoding="utf-8")

# ---------- Step 1: P15/P16 pilot ----------
# Canonical image ids for the three unique assets in P15/P16.
p15q = hash_to_id["7fcebc7ac5c85fd5d75eb8d0414448300351713b"]
p15c = hash_to_id["ef1c74e16a642df32d9f4c1af9201f6adf777f50"]
p16c = hash_to_id["dc9b198b7b9480c0b3451d157e22964d53afc8dd"]

SPATIAL = ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼"]
ATTR = ["杯面及杯垫构造", "表面工艺", "前后连接"]

pilot_rows = []
def add(img, part, kind, visibility, confidence, value, region="", note=""):
    pilot_rows.append({
        "image_id": img, "part": part, "part_type": kind,
        "visibility": visibility, "annotation_confidence": confidence,
        "value": value, "region_norm_0_1000": region, "note": note,
    })

# Shared market image
add(p15q, "左右罩杯", "spatial", "visible", "medium", "圆润/模杯感", "", "正面平铺可见，但无精确框")
add(p15q, "鸡心", "spatial", "uncertain", "low", "uncertain", "", "被多件叠放和角度影响")
add(p15q, "杯口", "spatial", "visible", "medium", "curved/U", "", "杯口曲线可见")
add(p15q, "肩带", "spatial", "visible", "medium", "细/中", "", "宽度需归一化量测")
add(p15q, "下扒", "spatial", "visible", "medium", "连续", "", "相对高度需量测")
add(p15q, "侧比/侧翼", "spatial", "partial", "low", "unknown", "", "部分可见")
add(p15q, "杯面及杯垫构造", "attribute", "visible", "medium", "模杯/软杯感", "", "不根据蕾丝推断杯垫")
add(p15q, "表面工艺", "attribute", "visible", "medium", "光面/无明显蕾丝", "")
add(p15q, "前后连接", "attribute", "not_visible", "high", "unknown", "")

# P15 candidate
add(p15c, "左右罩杯", "spatial", "visible", "medium", "圆润/模杯感", "", "与市场图杯型一致")
add(p15c, "鸡心", "spatial", "uncertain", "low", "uncertain", "")
add(p15c, "杯口", "spatial", "visible", "medium", "curved/U", "")
add(p15c, "肩带", "spatial", "visible", "medium", "细/中", "")
add(p15c, "下扒", "spatial", "visible", "medium", "连续", "")
add(p15c, "侧比/侧翼", "spatial", "partial", "low", "unknown", "")
add(p15c, "杯面及杯垫构造", "attribute", "visible", "medium", "模杯/软杯感", "")
add(p15c, "表面工艺", "attribute", "visible", "medium", "光面/无明显蕾丝", "")
add(p15c, "前后连接", "attribute", "not_visible", "high", "unknown", "")

# P16 candidate
add(p16c, "左右罩杯", "spatial", "visible", "high", "三角软杯", "", "与市场图明显不同")
add(p16c, "鸡心", "spatial", "uncertain", "low", "uncertain", "")
add(p16c, "杯口", "spatial", "visible", "medium", "V/三角", "")
add(p16c, "肩带", "spatial", "visible", "high", "宽肩带", "", "与市场图明显不同")
add(p16c, "下扒", "spatial", "visible", "medium", "连续", "", "需量测相对高度")
add(p16c, "侧比/侧翼", "spatial", "partial", "low", "unknown", "")
add(p16c, "杯面及杯垫构造", "attribute", "visible", "medium", "软杯/可拆垫感", "")
add(p16c, "表面工艺", "attribute", "visible", "medium", "光面/拼接", "")
add(p16c, "前后连接", "attribute", "not_visible", "high", "unknown", "")

pd.DataFrame(pilot_rows).to_csv(OUT / "labels/p15_p16_pilot_parts.csv", index=False, encoding="utf-8-sig")

pilot_pair = pd.DataFrame([
    {
        "priority_id": "P15", "corrected_verdict": "same", "market_image_id": p15q,
        "candidate_image_id": p15c,
        "cup_shape_relation": "same", "gore_relation": "uncertain", "neckline_relation": "same",
        "strap_relation": "same", "underband_relation": "same", "side_wing_relation": "uncertain",
        "surface_technique_relation": "same", "color_pattern_only_difference": "yes",
        "structure_visible_enough": "partial", "structure_comparison_confidence": "medium",
        "image_identity_confidence": "unknown", "hard_negative_type": "", "review_status": "pilot",
        "note": "同款跨色；可见结构总体一致，鸡心/侧翼不可强行判断。",
    },
    {
        "priority_id": "P16", "corrected_verdict": "diff", "market_image_id": p15q,
        "candidate_image_id": p16c,
        "cup_shape_relation": "different", "gore_relation": "uncertain", "neckline_relation": "different",
        "strap_relation": "different", "underband_relation": "uncertain", "side_wing_relation": "uncertain",
        "surface_technique_relation": "different", "color_pattern_only_difference": "no",
        "structure_visible_enough": "partial", "structure_comparison_confidence": "high",
        "image_identity_confidence": "unknown", "hard_negative_type": "cup/strap", "review_status": "pilot",
        "note": "同查询图下的真实不同款；杯型与肩带差异明确。",
    },
])
pilot_pair.to_csv(OUT / "labels/p15_p16_pilot_structure.csv", index=False, encoding="utf-8-sig")

pilot_report = {
    "pilot_pairs": ["P15", "P16"],
    "shared_query_image_id": p15q,
    "candidate_image_ids": {"P15": p15c, "P16": p16c},
    "field_definition_test": "passed_with_conditions",
    "passed": [
        "6个空间部位可以记录 visible/partial/not_visible/uncertain",
        "不可见部位如前后连接已正确标记 not_visible，不强行推断",
        "P15可见结构总体一致，P16杯型和肩带差异明确",
        "结构属性与空间部位分离，蕾丝/杯垫/连接方式不再混在一个字段",
    ],
    "conditions": [
        "region_norm_0_1000 当前为空，需要在正式标注时人工框选",
        "肩带宽度/下扒高度等连续比例字段尚未量测，正式标注时必须补录",
        "鸡心和侧翼在部分图中不可见，正式标注时保持 uncertain/partial，不作为强证据",
    ],
    "decision": "可冻结《文胸部位标注规范 v1》并用于 P01-P19 正式标注；但严格模型验证前需完成坐标框和连续量测。",
}
(OUT / "reports/p15_p16_pilot_report.json").write_text(json.dumps(pilot_report, ensure_ascii=False, indent=2), encoding="utf-8")

print("labels", len(labels))
print("unique assets", len(uniq_df), "from", len(image_rows), "endpoint rows")
print("groups", {k: v["unique_assets"] for k, v in dup_audit["groups"].items()})
print("pilot rows", len(pilot_rows), "pilot structure", len(pilot_pair))
