# -*- coding: utf-8 -*-
"""Supplement original features for P01/P05/P11 JST endpoints only.

No product/part ROI features, no training, no evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_original_patch_v1"
OUT.mkdir(parents=True, exist_ok=True)
UNIQ = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
AMAP = pd.read_csv(BASE / "offline_e2a/labels/image_asset_map.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

PAIR_IDS = ["P01", "P05", "P11"]
WANTED = set()
for pid in PAIR_IDS:
    g = AMAP[AMAP.priority_id == pid]
    WANTED |= set(g[g.role == "query"].image_id)
    WANTED |= set(g[g.role == "candidate_main"].image_id)
WANTED = sorted(WANTED)

import extract_e2a_features as ef

def main():
    torch, model = ef.load_model()
    rows = []
    for iid in WANTED:
        u = UNIQ[iid]
        rows.append({
            "feature_id": f"original_baseline__{iid}",
            "experiment": "original_baseline",
            "patch_batch": "jst_original_patch_v1",
            "image_id": iid,
            "asset_hash": u["image_asset_hash"],
            "roi_id": "ORIGINAL",
            "box_type": "original",
            "part_name": "",
            "experiment_group": "original_reference",
            "include_in_main_metric": "reference",
            "bbox_version": "qa_package_v3",
            "source_path": u["original_path"],
            "width": ef.Image.open(u["original_path"]).size[0],
            "height": ef.Image.open(u["original_path"]).size[1],
        })
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    feats = np.zeros((len(m), ef.DIM), dtype=np.float32)
    ok = np.zeros(len(m), dtype=bool)
    batch = 3
    for s in range(0, len(m), batch):
        ch = m.iloc[s:s+batch]
        arr = ef.encode_batch(torch, model, list(ch.source_path))
        feats[s:s+len(ch)] = arr
        ok[s:s+len(ch)] = True
    np.save(OUT / "features.npy", feats)
    np.save(OUT / "feature_ok.npy", ok)
    m["success"] = ok
    m["feature_norm"] = np.linalg.norm(feats, axis=1)
    m["empty_feature"] = (~ok) | (m.feature_norm < 0.5)
    m.to_csv(OUT / "feature_manifest.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "jst_original_feature_patch_complete",
        "target_pairs": PAIR_IDS,
        "target_images": WANTED,
        "rows": int(len(m)),
        "success": int(ok.sum()),
        "failures": int((~ok).sum()),
        "empty_features": int(m.empty_feature.sum()),
        "product_or_part_features_extracted": False,
        "training": False,
        "evaluation": False,
        "formal_annotations_modified": False,
        "online_modified": False,
    }
    (OUT / "feature_patch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
