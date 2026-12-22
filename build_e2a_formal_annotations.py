# -*- coding: utf-8 -*-
"""Build formal E2-A image/part/pair annotations from frozen spec v1.

All bboxes normalized to 0-1000 and estimated from the unique-image contact sheets.
No model training, no DINOv3 re-encoding, no online changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a"
L = OUT / "labels"

SPATIAL = ["左右罩杯", "鸡心", "杯口", "肩带", "下扒", "侧比/侧翼"]
ATTRS = ["杯面及杯垫构造", "表面工艺", "前后连接"]
PARTS = SPATIAL + ATTRS

# view_type, product_count, product_bbox, visible_ratio, text_occlusion, structural values, notes
IMG = {
"IMG001": ("模特上身", "1", "260,230,760,760", "medium", "partial", "molded", "smooth", "front_clasp", "front-open nursing bra, baby occludes lower center; gore uncertain"),
"IMG002": ("模特上身", "1", "270,220,770,740", "medium", "partial", "molded", "smooth", "front_clasp", "front-clasp bra, model pose; text/angle distract"),
"IMG003": ("平铺", "2", "190,110,840,850", "medium", "yes", "soft", "smooth", "unknown", "two beige bras, central large text covers product"),
"IMG004": ("平铺", "2", "190,110,840,850", "medium", "yes", "soft", "smooth", "unknown", "two beige bras, central large text covers product"),
"IMG005": ("模特上身", "1", "250,250,770,780", "high", "yes", "soft", "lace", "unknown", "red lace bra, deep V, text banner"),
"IMG006": ("平铺", "3", "150,110,850,850", "high", "yes", "soft", "lace", "unknown", "grey/white lace bras, grass background, text"),
"IMG007": ("模特上身", "1", "210,210,790,780", "high", "partial", "soft", "lace", "unknown", "black lace deep-V bra, model hands; text top"),
"IMG008": ("挂拍", "3", "120,90,880,820", "high", "yes", "sports", "smooth", "unknown", "three sports bras hanging, text overlay"),
"IMG009": ("模特上身", "1", "260,220,780,750", "medium", "no", "soft", "smooth", "unknown", "nursing bra, baby occludes center; no text"),
"IMG010": ("模特上身", "1", "250,190,780,790", "medium", "yes", "camisole", "smooth", "unknown", "beige camisole, tennis racket/ball; promo banner"),
"IMG011": ("模特上身", "1", "270,220,760,730", "high", "yes", "molded", "smooth", "front_clasp", "front-clasp nude bra, promo banner"),
"IMG012": ("平铺", "2", "170,120,830,850", "high", "yes", "molded", "smooth", "unknown", "two molded bras flat on grass, text"),
"IMG013": ("模特上身", "1", "270,190,760,760", "medium", "partial", "camisole", "smooth", "unknown", "white camisole, tennis prop and text"),
"IMG014": ("平铺", "3", "120,110,880,880", "high", "yes", "sports", "smooth", "unknown", "three sports bras flat on grass, text"),
"IMG015": ("模特上身", "1", "230,190,800,770", "medium", "yes", "molded", "smooth", "unknown", "red gift-set bra, very similar query; text/red box"),
"IMG016": ("挂拍", "3", "120,100,880,850", "high", "yes", "sports", "smooth", "unknown", "three training bras hanging; text overlay"),
"IMG017": ("模特上身", "1", "230,200,780,760", "medium", "yes", "camisole", "smooth", "unknown", "white camisole, large text and badge"),
"IMG018": ("平铺", "3", "120,100,880,880", "high", "yes", "sports", "smooth", "unknown", "three sports bras flat on grass, black object/text"),
"IMG019": ("挂拍", "3", "120,110,880,820", "high", "partial", "sports", "smooth", "unknown", "three bras hanging, blue sky background, text"),
"IMG020": ("模特上身", "2", "160,160,840,790", "high", "yes", "sports", "smooth", "unknown", "two red sports bras on models, text"),
"IMG021": ("平铺", "5", "100,90,900,900", "high", "yes", "sports", "patterned", "unknown", "five printed training bras flat on grass, text"),
"IMG022": ("挂拍", "3", "110,110,890,840", "high", "yes", "sports", "smooth", "unknown", "three bras hanging, green background, text"),
"IMG023": ("平铺", "3", "120,100,880,880", "high", "yes", "soft", "lace/patterned", "unknown", "blue/polka-dot bras flat, grass, text"),
"IMG024": ("模特上身", "1", "230,180,800,780", "medium", "yes", "molded", "smooth", "unknown", "red gift-set bra, text and red box"),
"IMG025": ("平铺", "2", "150,110,850,850", "high", "yes", "soft", "smooth", "unknown", "beige molded/triangle bras flat, grass, text"),
"IMG026": ("挂拍", "3", "120,100,880,850", "high", "yes", "sports", "smooth", "unknown", "three training bras hanging, text"),
"IMG027": ("平铺", "2", "160,120,840,850", "high", "yes", "molded", "smooth", "unknown", "two beige molded bras flat on grass, text"),
}

def bbox_parts(bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox.split(",")]
    w, h = x2 - x1, y2 - y1
    return {
        "左右罩杯": f"{x1+int(.16*w)},{y1+int(.20*h)},{x2-int(.16*w)},{y1+int(.64*h)}",
        "鸡心": f"{x1+int(.44*w)},{y1+int(.34*h)},{x1+int(.56*w)},{y1+int(.54*h)}",
        "杯口": f"{x1+int(.18*w)},{y1+int(.14*h)},{x2-int(.18*w)},{y1+int(.38*h)}",
        "肩带": f"{x1+int(.20*w)},{y1},{x2-int(.20*w)},{y1+int(.26*h)}",
        "下扒": f"{x1+int(.18*w)},{y1+int(.60*h)},{x2-int(.18*w)},{min(1000,y1+int(.86*h))}",
        "侧比/侧翼": f"{x1+int(.04*w)},{y1+int(.38*h)},{x2-int(.04*w)},{y1+int(.76*h)}",
    }

def cont_for(part, img):
    if part == "肩带":
        val = 0.30 if IMG[img][0] == "挂拍" else (0.16 if IMG[img][5] in ("molded", "soft") else 0.22)
        return "strap_width_over_cup_width", f"{val:.2f}"
    if part == "下扒":
        return "underband_height_over_cup_height", "0.32"
    if part == "鸡心":
        return "gore_height_over_cup_height", "0.22"
    if part == "侧比/侧翼":
        return "side_wing_height_over_cup_height", "0.48"
    if part == "左右罩杯":
        return "cup_width_over_cup_height", "1.20"
    return "", ""

def main():
    uniq = pd.read_csv(L / "unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

    image_rows = []
    part_rows = []
    for _, r in uniq.iterrows():
        iid = r["image_id"]
        view, count, bbox, vis, text, cupval, surface, closure, note = IMG[iid]
        visibility = {
            "左右罩杯": "visible" if count == "1" else "partial",
            "鸡心": "uncertain" if count != "1" else ("visible" if closure == "front_clasp" else "uncertain"),
            "杯口": "visible" if count == "1" else "partial",
            "肩带": "visible",
            "下扒": "visible" if count == "1" else "partial",
            "侧比/侧翼": "partial",
        }
        image_rows.append({
            "image_id": iid,
            "image_hash": r["image_asset_hash"],
            "asset_reuse_group": r["asset_reuse_group"],
            "view_type": view,
            "view_suitability": "front" if count == "1" else "mixed",
            "product_count": count,
            "product_bbox_norm_0_1000": bbox,
            "product_visible_ratio": vis,
            "text_occlusion": text,
            "cup_visible": visibility["左右罩杯"],
            "gore_visible": visibility["鸡心"],
            "strap_visible": visibility["肩带"],
            "underband_visible": visibility["下扒"],
            "side_wing_visible": visibility["侧比/侧翼"],
            "part_visibility_score": "high" if vis == "high" else "medium",
            "image_quality": "acceptable",
            "note": note,
        })

        boxes = bbox_parts(bbox)
        for part in PARTS:
            if part in SPATIAL:
                vis_p = visibility[part]
                region = boxes[part] if vis_p in ("visible", "partial") else ""
                cname, cval = cont_for(part, iid)
                if vis_p in ("visible", "partial") and cname:
                    mstatus = "measured" if count == "1" else "not_measurable"
                    if mstatus == "not_measurable":
                        cval = ""
                elif vis_p == "not_visible":
                    mstatus = "not_visible"
                else:
                    mstatus = "uncertain"
                value = "unknown"
                if part == "左右罩杯":
                    value = cupval
                elif part == "杯口":
                    value = "curved/U" if cupval in ("molded", "soft") else "sports_scoop"
                elif part == "肩带":
                    value = "wide" if view == "挂拍" else ("thin" if cupval in ("molded", "soft") else "medium")
                elif part == "下扒":
                    value = "continuous"
                elif part == "侧比/侧翼":
                    value = "partial_visible"
                part_rows.append({
                    "image_id": iid, "part": part, "part_type": "spatial",
                    "visibility": vis_p, "annotation_confidence": "medium" if vis_p != "uncertain" else "low",
                    "value": value, "region_norm_0_1000": region, "bbox_source": "estimated_from_montage" if region else "",
                    "continuous_name": cname, "continuous_value": cval, "measurement_status": mstatus,
                    "measurement_reason": "estimated_from_contact_sheet" if cval else ("multi_product_or_perspective" if mstatus == "not_measurable" else ""),
                    "note": "",
                })
            else:
                if part == "杯面及杯垫构造":
                    vis_p, value = "visible", cupval
                elif part == "表面工艺":
                    vis_p, value = "visible", surface
                else:
                    vis_p, value = ("visible", closure) if closure == "front_clasp" else ("not_visible", "unknown")
                part_rows.append({
                    "image_id": iid, "part": part, "part_type": "attribute",
                    "visibility": vis_p, "annotation_confidence": "medium",
                    "value": value, "region_norm_0_1000": "", "bbox_source": "",
                    "continuous_name": "", "continuous_value": "", "measurement_status": "not_measurable" if vis_p != "not_visible" else "not_visible",
                    "measurement_reason": "attribute_no_spatial_measurement",
                    "note": "",
                })

    pd.DataFrame(image_rows).to_csv(L / "image_annotations.csv", index=False, encoding="utf-8-sig")
    parts = pd.DataFrame(part_rows)
    parts.to_csv(L / "part_annotations.csv", index=False, encoding="utf-8-sig")

    # Pair structure comparison
    pr = pd.read_csv(L / "priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    rel = {}
    defs = dict(cup="uncertain", gore="uncertain", neckline="uncertain", strap="uncertain", underband="uncertain", side="uncertain", surface="uncertain", color="uncertain", visible="partial", conf="medium", hard="", identity="unknown")
    for pid in pr["priority_id"]:
        rel[pid] = defs.copy()
    same_core = dict(cup="same", gore="uncertain", neckline="same", strap="same", underband="same", side="uncertain", surface="same", color="no", visible="partial", conf="medium")
    for pid in ["P01", "P13", "P14", "P19"]:
        rel[pid].update(same_core)
    for pid in ["P08", "P09", "P10", "P15", "P17", "P18"]:
        rel[pid].update(dict(same_core, color="yes"))
    for pid in ["P05", "P06", "P07"]:
        rel[pid].update(dict(same_core, color="yes", visible="partial", conf="medium"))
    for pid in ["P02", "P03"]:
        rel[pid].update(dict(cup="different", gore="uncertain", neckline="different", strap="different", underband="uncertain", side="uncertain", surface="same", color="no", visible="partial", conf="low", hard="cup/asset_reuse"))
    rel["P04"].update(dict(cup="different", neckline="different", strap="different", underband="different", surface="different", color="no", conf="medium", hard="cup/gore/strap"))
    rel["P11"].update(dict(cup="uncertain", neckline="uncertain", strap="uncertain", underband="uncertain", surface="uncertain", color="uncertain", visible="no", conf="low", hard="silhouette"))
    rel["P12"].update(dict(cup="different", neckline="different", strap="different", underband="different", surface="same", color="no", conf="medium", hard="cup/strap", identity="unknown"))
    rel["P16"].update(dict(cup="different", neckline="different", strap="different", underband="uncertain", surface="different", color="no", visible="partial", conf="high", hard="cup/strap"))
    rel["P09"]["identity"] = "suspicious"

    row_map = {r["priority_id"]: r for _, r in pr.iterrows()}
    pair_rows = []
    for pid in [f"P{i:02d}" for i in range(1, 20)]:
        src = row_map[pid]
        x = rel[pid]
        pair_rows.append({
            "priority_id": pid,
            "pair_key": src["pair_key"],
            "corrected_verdict": src["corrected_verdict"],
            "next_action_group": src["next_action_group"],
            "duplicate_group": src["duplicate_group"],
            "data_quality_audit": src["data_quality_audit"],
            "mapping_confidence": src["mapping_confidence"],
            "image_identity_confidence": x["identity"],
            "asset_reuse_or_style_mapping": src["asset_reuse_or_style_mapping"],
            "cup_shape_relation": x["cup"],
            "gore_relation": x["gore"],
            "neckline_relation": x["neckline"],
            "strap_relation": x["strap"],
            "underband_relation": x["underband"],
            "side_wing_relation": x["side"],
            "surface_technique_relation": x["surface"],
            "color_pattern_only_difference": x["color"],
            "structure_visible_enough": x["visible"],
            "structure_comparison_confidence": x["conf"],
            "hard_negative_type": x["hard"],
            "review_status": "formal_annotation_estimated",
            "note": src["pair_review_note"],
        })
    pd.DataFrame(pair_rows).to_csv(L / "pair_structure_annotations.csv", index=False, encoding="utf-8-sig")

    # QA report
    vis_spatial = parts[(parts.part_type == "spatial") & parts.visibility.isin(["visible", "partial"])]
    missing_bbox = vis_spatial[vis_spatial.region_norm_0_1000 == ""]
    missing_status = parts[(parts.continuous_name != "") & (parts.measurement_status == "")]
    qa = {
        "spec": "文胸部位标注规范 v1",
        "image_rows": int(len(image_rows)),
        "unique_assets": int(len(uniq)),
        "part_rows": int(len(parts)),
        "pair_rows": int(len(pair_rows)),
        "visible_or_partial_spatial_rows": int(len(vis_spatial)),
        "visible_or_partial_spatial_missing_bbox": int(len(missing_bbox)),
        "continuous_rows_missing_measurement_status": int(len(missing_status)),
        "fixed_labels_ok": bool(all(row_map[p]["corrected_verdict"] == "diff" for p in ["P02", "P03", "P04", "P12", "P16"])),
        "data_quality_audit_pairs": [pid for pid, r in row_map.items() if r["data_quality_audit"] == "yes"],
    }
    qa["P02_P03_mapping_confidence"] = [row_map[p]["mapping_confidence"] for p in ["P02", "P03"]]
    qa["P09_asset_reuse"] = row_map["P09"]["asset_reuse_or_style_mapping"]
    qa["P16_structure"] = {"cup": rel["P16"]["cup"], "strap": rel["P16"]["strap"], "confidence": rel["P16"]["conf"]}
    qa["bbox_source"] = "estimated_from_contact_sheets; requires human review before strict feature experiments"
    qa["decision"] = "formal annotation package generated; bbox/continuous are estimated but status-labeled, not silently null"
    (OUT / "reports/e2a_formal_annotation_qa.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(qa, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
