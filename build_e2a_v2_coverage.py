# -*- coding: utf-8 -*-
"""Build E2-A v2 coverage list. No extraction, no evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT.mkdir(parents=True, exist_ok=True)

amap = pd.read_csv(BASE / "offline_e2a/labels/image_asset_map.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
lab = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
bb = pd.read_csv(BASE / "offline_e2a/geometry_review/qa_package_v3/bbox_review.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
fm = pd.read_csv(BASE / "offline_e2a/experiments/features_v1/feature_manifest.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
uniq = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")

valid = fm[(fm.success == "True") & (fm.empty_feature == "False")]
orig_imgs = set(valid[valid.experiment == "original_baseline"].image_id)
prod_imgs = set(valid[valid.experiment == "product_roi"].image_id)
part_imgs = set(valid[valid.experiment == "part_roi"].image_id)
prod_bbox_imgs = set(bb[bb.box_type == "product"].image_id)
part_bbox_imgs = set(bb[bb.box_type == "part"].image_id)
part_features_by_img = {i: set(g.part_name) for i, g in valid[valid.experiment == "part_roi"].groupby("image_id")}
part_bbox_by_img = {i: set(g.name) for i, g in bb[bb.box_type == "part"].groupby("image_id")}

endpoint_rows = []
pair_rows = []
for pk, g in amap.groupby("pair_key"):
    p = lab.loc[pk]
    q = g[g.role == "query"]
    c = g[g.role == "candidate_main"]
    if q.empty or c.empty:
        continue
    qr, cr = q.iloc[0], c.iloc[0]
    qi, ci = qr.image_id, cr.image_id
    for side, row in [("query", qr), ("candidate", cr)]:
        iid = row.image_id
        endpoint_rows.append({
            "pair_key": pk, "priority_id": p["priority_id"], "side": side,
            "business_line": p["business_line"], "verdict": p["corrected_verdict"], "group_id": p["group_id"],
            "source": p["market_source_type"], "image_id": iid,
            "asset_hash": row.image_asset_hash,
            "has_product_bbox_v3": iid in prod_bbox_imgs,
            "has_part_bbox_v3": iid in part_bbox_imgs,
            "has_original_feature_v1": iid in orig_imgs,
            "has_product_feature_v1": iid in prod_imgs,
            "has_part_feature_v1": iid in part_imgs,
            "part_names_feature_v1": ";".join(sorted(part_features_by_img.get(iid, set()))),
            "part_names_bbox_v3": ";".join(sorted(part_bbox_by_img.get(iid, set()))),
        })
    common_parts = sorted(part_features_by_img.get(qi, set()) & part_features_by_img.get(ci, set()))
    pair_rows.append({
        "priority_id": p["priority_id"], "pair_key": pk,
        "business_line": p["business_line"], "verdict": p["corrected_verdict"], "group_id": p["group_id"], "source": p["market_source_type"],
        "query_image_id": qi, "candidate_image_id": ci,
        "query_asset_hash": qr.image_asset_hash, "candidate_asset_hash": cr.image_asset_hash,
        "A1_original_pair_ready": qi in orig_imgs and ci in orig_imgs,
        "A1_product_pair_ready": qi in prod_imgs and ci in prod_imgs,
        "A1_pair_ready": (qi in orig_imgs and ci in orig_imgs) and (qi in prod_imgs and ci in prod_imgs),
        "A2_original_pair_ready": qi in orig_imgs and ci in orig_imgs,
        "A2_part_pair_ready": bool(common_parts),
        "A2_pair_ready": (qi in orig_imgs and ci in orig_imgs) and bool(common_parts),
        "common_part_names": ";".join(common_parts),
        "needed_action": (
            "A1+A2 ready" if ((qi in orig_imgs and ci in orig_imgs) and (qi in prod_imgs and ci in prod_imgs) and common_parts)
            else "A1 ready only" if ((qi in orig_imgs and ci in orig_imgs) and (qi in prod_imgs and ci in prod_imgs))
            else "A2 ready only" if ((qi in orig_imgs and ci in orig_imgs) and common_parts)
            else "original only" if (qi in orig_imgs and ci in orig_imgs)
            else "no paired coverage"
        ),
    })
endpoints = pd.DataFrame(endpoint_rows)
pairs = pd.DataFrame(pair_rows)
endpoints.to_csv(OUT / "endpoint_coverage_list.csv", index=False, encoding="utf-8-sig")
pairs.to_csv(OUT / "pair_coverage_matrix.csv", index=False, encoding="utf-8-sig")

def uniq_count(col_df, col):
    return int(col_df[col].nunique())

summary = {
    "status": "coverage_list_only_no_extraction_no_evaluation",
    "pairs": int(len(pairs)),
    "endpoints": int(len(endpoints)),
    "unique_asset_hashes": int(endpoints.asset_hash.nunique()),
    "A1_pair_ready": int(pairs.A1_pair_ready.sum()),
    "A1_pair_ready_by_line": pairs.groupby("business_line").A1_pair_ready.sum().astype(int).to_dict(),
    "A1_original_pair_ready": int(pairs.A1_original_pair_ready.sum()),
    "A1_product_pair_ready": int(pairs.A1_product_pair_ready.sum()),
    "A2_pair_ready": int(pairs.A2_pair_ready.sum()),
    "A2_pair_ready_by_line": pairs.groupby("business_line").A2_pair_ready.sum().astype(int).to_dict(),
    "A2_part_pair_ready": int(pairs.A2_part_pair_ready.sum()),
    "ready_pairs": pairs[pairs.A1_pair_ready | pairs.A2_pair_ready][["priority_id", "business_line", "verdict", "group_id", "source", "needed_action", "common_part_names"]].to_dict(orient="records"),
    "gap_counts": {
        "missing_original_feature_endpoint": int((~endpoints.has_original_feature_v1).sum()),
        "missing_product_feature_endpoint": int((~endpoints.has_product_feature_v1).sum()),
        "missing_part_feature_endpoint": int((~endpoints.has_part_feature_v1).sum()),
        "missing_product_bbox_v3_endpoint": int((~endpoints.has_product_bbox_v3).sum()),
        "missing_part_bbox_v3_endpoint": int((~endpoints.has_part_bbox_v3).sum()),
    },
    "stop_condition": "If JST remains zero or independent groups too few, keep evaluation paused.",
}
(OUT / "coverage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
print("\nPair coverage:")
print(pairs[["priority_id","business_line","verdict","group_id","source","A1_pair_ready","A2_pair_ready","needed_action","common_part_names"]].to_string(index=False))
