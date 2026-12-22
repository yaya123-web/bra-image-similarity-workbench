# -*- coding: utf-8 -*-
"""Build JST mapping audit v2 and updated ROI coverage matrix v2.

Local evidence only. No feature extraction, no evaluation, no training.
Missing fields are literal NULL; mapping_confidence is never upgraded.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
CV = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT = CV / "jst_mapping_audit_v2"
OUT.mkdir(parents=True, exist_ok=True)

PAIRS_CSV = Path("C:/Users/HZ/Desktop/无标题.csv")
MASTER = Path("C:/Users/HZ/Downloads/主数据_在售链接.json")
IDX = BASE / "image_index_dinov3_ft_v4"

pairs = pd.read_csv(PAIRS_CSV, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
labels = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
amap = pd.read_csv(BASE / "offline_e2a/labels/image_asset_map.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
uniq = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
cov_old = pd.read_csv(CV / "pair_coverage_matrix.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("priority_id", drop=False)
roi_cand = pd.read_csv(CV / "jst_roi_pad_v2/jst_roi_bbox_candidates.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
labels_df = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)

keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
keymap = {}
for k in keys:
    st, sk = str(k.get("source_type") or ""), str(k.get("source_key") or "")
    keymap.setdefault((st, sk), k)
    sc = str(k.get("style_code") or "")
    if sc:
        keymap.setdefault(("style", sc), k)

z = np.load(IDX / "jst_multi.npz", allow_pickle=True)
multi_group = {}
for row in z["keys"].tolist():
    multi_group.setdefault(str(row[0]), []).append(str(row[1]))

master = json.loads(MASTER.read_text(encoding="utf-8"))["items"]
master_by_url = {}
for x in master:
    for col in ("img", "imgUrl"):
        u = str(x.get(col) or "").strip()
        if u:
            master_by_url.setdefault(u, []).append(str(x.get("id") or ""))

def clean(u):
    u = str(u or "").strip()
    return "https:" + u if u.startswith("//") else u

def null(v):
    s = str(v or "").strip()
    return s if s else "NULL"

def main():
    audit_rows = []
    jst = cov_old[cov_old.business_line == "jst"]
    for pid, r in jst.iterrows():
        pk = r["pair_key"]
        src = pairs.loc[pk]
        lab = labels_df.loc[pk]
        g = amap[amap.pair_key == pk]
        q = g[g.role == "query"].iloc[0]
        c = g[g.role == "candidate_main"].iloc[0]
        cand_key = lab.get("candidate_key") or lab.get("candidate_source_key") or src.get("own_source_key") or ""
        cand_index = keymap.get(("jst", cand_key)) or keymap.get(("style", cand_key))
        cand_style = str(cand_index.get("style_code") or "") if cand_index else "NULL"
        cand_item_id = str(cand_index.get("item_id") or "") if cand_index else "NULL"
        cand_img = clean(cand_index.get("img_url") or src.get("own_img_url") or "") if cand_index else clean(src.get("own_img_url"))
        multi_urls = multi_group.get(cand_key, [])
        # endpoint-specific audit rows
        endpoints = [
            (f"{pid}_query", "query", q["image_id"], q["image_asset_hash"], clean(src.get("market_img_url")), "NULL", "NULL"),
            (f"{pid}_candidate_main", "candidate_main", c["image_id"], c["image_asset_hash"], cand_img, null(cand_key), cand_style),
        ]
        for endpoint_id, role, iid, ahash, image_url, endpoint_product_key, endpoint_style in endpoints:
            master_ids = sorted(set(master_by_url.get(image_url, [])))
            raw_id = master_ids[0] if len(master_ids) == 1 else "NULL"
            if len(master_ids) > 1:
                raw_id = "NULL"
            evidence_parts = [
                f"pair_csv_market_source_key={src.get('market_source_key') or 'NULL'}",
                f"pair_csv_own_source_key={src.get('own_source_key') or 'NULL'}",
                f"candidate_product_key={cand_key or 'NULL'}",
                f"index_style_code={cand_style}",
                f"index_item_id={cand_item_id}",
                f"jst_multi_group={'yes' if multi_urls else 'no'}",
                f"jst_multi_count={len(multi_urls)}",
                f"image_url_hash={uniq.get(iid, {}).get('image_url_hash', 'NULL')}",
                f"asset_hash={ahash}",
                f"product_master_exact_url_match={'one' if len(master_ids)==1 else ('multiple' if len(master_ids)>1 else 'none')}",
            ]
            if pid in ("P02", "P03", "P04", "P12"):
                verdict = "audit_only_mapping_unknown"
                note = "人工复核标签已修正；映射未核验，禁止进入主组"
            elif pid == "P09":
                verdict = "suspicious_asset_reuse"
                note = "asset_reuse_or_style_mapping=yes_suspected，禁止进入主组"
            elif iid == "IMG005":
                verdict = "excluded_low_resolution"
                note = "IMG005 为 240x240 低分辨率，保留候选但不进入精细ROI实验"
            else:
                verdict = "pending_mapping_confirmation"
                note = "ROI候选已生成；商品映射与图片归属尚未确认"
            audit_rows.append({
                "pair_id": pid,
                "endpoint_id": endpoint_id,
                "endpoint_role": role,
                "verdict": lab["corrected_verdict"],
                "business_line": "jst",
                "group_id": lab["group_id"],
                "raw_product_id": raw_id,
                "candidate_product_key": endpoint_product_key,
                "main_image_url": null(cand_img if role == "candidate_main" else src.get("market_img_url")),
                "image_url": null(image_url),
                "asset_hash": ahash,
                "multi_image_group": null(cand_key) if multi_urls else "NULL",
                "sku_id": "NULL",
                "style_id": endpoint_style,
                "mapping_evidence": "; ".join(evidence_parts),
                "mapping_confidence": lab["mapping_confidence"] if lab["mapping_confidence"] else "unknown",
                "mapping_audit_verdict": verdict,
                "audit_note": note,
            })
    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUT / "jst_mapping_audit_v2.csv", index=False, encoding="utf-8-sig")

    # Updated coverage matrix: candidate boxes exist, but main eligibility remains blocked by mapping.
    cov_rows = []
    for pid, r in jst.iterrows():
        pk = r["pair_key"]
        lab = labels_df.loc[pk]
        cand = roi_cand[roi_cand.priority_id == pid]
        prod_cand_q = cand[(cand.side == "query") & (cand.box_type == "product")]
        prod_cand_c = cand[(cand.side == "candidate_main") & (cand.box_type == "product")]
        part_fams_q = set(cand[(cand.side == "query") & (cand.box_type == "part")].part_family) - {"", "NULL"}
        part_fams_c = set(cand[(cand.side == "candidate_main") & (cand.box_type == "part")].part_family) - {"", "NULL"}
        common = sorted(part_fams_q & part_fams_c)
        mapping_confirmed = lab["mapping_confidence"] == "confirmed"
        audit_verdicts = audit[audit.pair_id == pid].mapping_audit_verdict.tolist()
        pair_status = "audit_only" if pid in ("P02", "P03", "P04", "P12") else ("suspicious_asset_reuse" if pid == "P09" else ("excluded_low_resolution" if "excluded_low_resolution" in audit_verdicts else "pending_mapping_confirmation"))
        cov_rows.append({
            "priority_id": pid,
            "business_line": "jst",
            "verdict": lab["corrected_verdict"],
            "group_id": lab["group_id"],
            "source": lab["market_source_type"],
            "mapping_confirmed": bool(mapping_confirmed),
            "mapping_audit_status": pair_status,
            "A1_product_bbox_candidate_both": bool(len(prod_cand_q) and len(prod_cand_c)),
            "A2_part_bbox_candidate_both": bool(common),
            "A1_main_ready": bool(mapping_confirmed and len(prod_cand_q) and len(prod_cand_c) and pair_status == "pending_mapping_confirmation"),
            "A2_main_ready": bool(mapping_confirmed and common and pair_status == "pending_mapping_confirmation"),
            "main_eligible_after_candidates": False,
            "common_part_families": ";".join(common),
            "v2_feature_ready": False,
            "promotion_status": pair_status,
        })
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(OUT / "jst_roi_coverage_matrix_v2.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": "jst_mapping_audit_v2_only_no_extraction",
        "no_feature_extraction": True,
        "no_evaluation": True,
        "no_training": True,
        "formal_annotations_modified": False,
        "mapping_confidence_upgraded": False,
        "audit_rows": int(len(audit)),
        "pairs": int(cov.shape[0]),
        "mapping_confirmed_pairs": int(cov.mapping_confirmed.sum()),
        "main_eligible_after_candidates": int(cov.main_eligible_after_candidates.sum()),
        "A1_product_bbox_candidate_both": int(cov.A1_product_bbox_candidate_both.sum()),
        "A2_part_bbox_candidate_both": int(cov.A2_part_bbox_candidate_both.sum()),
        "audit_status_counts": audit.mapping_audit_verdict.value_counts().to_dict(),
        "pair_status_counts": cov.promotion_status.value_counts().to_dict(),
        "decision": "v2 feature extraction remains frozen; JST mapping must be confirmed before promotion.",
    }
    (OUT / "jst_mapping_audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nAudit sample:")
    print(audit[["pair_id","endpoint_id","raw_product_id","candidate_product_key","mapping_confidence","mapping_audit_verdict"]].to_string(index=False))
    print("\nCoverage:")
    print(cov[["priority_id","verdict","group_id","mapping_confirmed","mapping_audit_status","main_eligible_after_candidates","common_part_families"]].to_string(index=False))

if __name__ == "__main__":
    main()
