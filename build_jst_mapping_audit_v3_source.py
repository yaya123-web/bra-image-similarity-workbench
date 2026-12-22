# -*- coding: utf-8 -*-
"""JST mapping audit v3 with read-only source-record evidence.

No writes to DB. No feature extraction. No evaluation. No training.
Upgrade rule: exact raw record hit AND exact image URL match => confirmed.
Audit-only, suspicious, and low-resolution pairs stay isolated even if mapping is confirmed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pymysql

import server

BASE = Path(__file__).resolve().parent
CV = BASE / "offline_e2a/experiments/features_v2_coverage"
OUT = CV / "jst_mapping_audit_v3"
OUT.mkdir(parents=True, exist_ok=True)

PAIRS = Path("C:/Users/HZ/Desktop/无标题.csv")
IDX = BASE / "image_index_dinov3_ft_v4"

pairs = pd.read_csv(PAIRS, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
labels = pd.read_csv(BASE / "offline_e2a/labels/priority19_annotations.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
amap = pd.read_csv(BASE / "offline_e2a/labels/image_asset_map.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
uniq = pd.read_csv(BASE / "offline_e2a/labels/unique_image_assets.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("image_id", drop=False).to_dict(orient="index")
roi_cand = pd.read_csv(CV / "jst_roi_pad_v2/jst_roi_bbox_candidates.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)

z = np.load(IDX / "jst_multi.npz", allow_pickle=True)
multi = {}
for row in z["keys"].tolist():
    multi.setdefault(str(row[0]), []).append(str(row[1]))

my = server.CFG["mysql"]

def clean(u):
    u = str(u or "").strip()
    return "https:" + u if u.startswith("//") else u

def conn():
    return pymysql.connect(
        host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
        password=my["password"], database=my.get("database") or my.get("db"),
        charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
    )

def one(c, sql, args):
    with c.cursor() as cur:
        cur.execute(sql, tuple(args))
        return cur.fetchone()

def source_record(c, source_type, source_key):
    if source_type == "rank":
        r = one(c, "SELECT id,item_id,item_title,shop_name,img_url,item_url,stat_date FROM yingd.sc_market_rank WHERE item_id=%s ORDER BY stat_date DESC LIMIT 1", (source_key,))
        table = "yingd.sc_market_rank"
    elif source_type == "comp":
        r = one(c, "SELECT id,item_id,item_title,shop_name,img_url,item_url,stat_date FROM yingd.tb_comp_shop_goods WHERE item_id=%s ORDER BY stat_date DESC LIMIT 1", (source_key,))
        table = "yingd.tb_comp_shop_goods"
    elif source_type == "search":
        r = one(c, "SELECT id,item_id,item_title,shop_name,img_url,item_url,stat_date FROM yingd.tb_jingdian_xinpin WHERE item_id=%s ORDER BY stat_date DESC LIMIT 1", (source_key,))
        table = "yingd.tb_jingdian_xinpin"
    else:
        return None, ""
    return r, table

def jst_record(c, candidate_key):
    r = one(c, "SELECT raw_id,i_id,sku_id,sku_code,supplier_i_id,supplier_sku_id,name,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id=%s ORDER BY dt DESC LIMIT 1", (candidate_key,))
    if r is None:
        r = one(c, "SELECT raw_id,i_id,sku_id,sku_code,supplier_i_id,supplier_sku_id,name,pic,pic_big,created,modified FROM wanpan.jst_dwd_mall_item WHERE i_id=%s ORDER BY created_at DESC, dt DESC LIMIT 1", (candidate_key,))
    return r

def val(x, maxlen=180):
    s = "" if x is None else str(x).strip()
    if not s or s.lower() == "none":
        return "NULL"
    return s[:maxlen]

def main():
    c = conn()
    audit_rows = []
    try:
        jst_labels = labels[labels.business_line == "jst"]
        for pk, lab in jst_labels.iterrows():
            pid = lab["priority_id"]
            src = pairs.loc[pk]
            candidate_key = lab.get("candidate_key") or lab.get("candidate_source_key") or src.get("own_source_key") or ""
            g = amap[amap.pair_key == pk]
            q = g[g.role == "query"].iloc[0]
            cand = g[g.role == "candidate_main"].iloc[0]

            # query / market endpoint
            mrow, mtable = source_record(c, src.get("market_source_type"), src.get("market_source_key"))
            m_url_db = clean(mrow.get("img_url")) if mrow else ""
            m_url_pair = clean(src.get("market_img_url"))
            m_exact = bool(mrow and m_url_db == m_url_pair and str(mrow.get("item_id")) == str(src.get("market_source_key")))
            audit_rows.append({
                "pair_id": pid, "endpoint_id": f"{pid}_query", "endpoint_role": "query",
                "verdict": lab["corrected_verdict"], "business_line": "jst", "group_id": lab["group_id"],
                "raw_product_id": val(mrow.get("id")) if mrow else "NULL",
                "candidate_product_key": val(src.get("market_source_key")),
                "main_image_url": val(m_url_db) if mrow else "NULL",
                "image_url": val(m_url_pair),
                "asset_hash": q.image_asset_hash,
                "multi_image_group": "NULL",
                "sku_id": "NULL", "style_id": "NULL",
                "mapping_evidence": f"table={mtable}; item_id_exact={bool(mrow)}; img_url_exact={m_exact}; source_key={val(src.get('market_source_key'))}",
                "mapping_confidence": "confirmed" if m_exact else "unknown",
                "mapping_audit_verdict": "confirmed_endpoint" if m_exact else "insufficient_source_evidence",
                "audit_note": "market endpoint verified by exact item_id and image URL" if m_exact else "source record or image URL not exactly matched",
            })

            # candidate / JST endpoint
            jrow = jst_record(c, candidate_key)
            j_url = clean(jrow.get("pic") or jrow.get("pic_big")) if jrow else ""
            cand_url = clean(uniq.get(cand.image_id, {}).get("image_url", ""))
            j_exact = bool(jrow and j_url == cand_url and str(jrow.get("i_id")) == str(candidate_key))
            in_multi = candidate_key in multi and cand_url in [clean(u) for u in multi[candidate_key]]
            audit_rows.append({
                "pair_id": pid, "endpoint_id": f"{pid}_candidate_main", "endpoint_role": "candidate_main",
                "verdict": lab["corrected_verdict"], "business_line": "jst", "group_id": lab["group_id"],
                "raw_product_id": val(jrow.get("raw_id")) if jrow else "NULL",
                "candidate_product_key": val(candidate_key),
                "main_image_url": val(j_url) if jrow else "NULL",
                "image_url": val(cand_url),
                "asset_hash": cand.image_asset_hash,
                "multi_image_group": val(candidate_key) if in_multi else "NULL",
                "sku_id": val(jrow.get("sku_id")) if jrow else "NULL",
                "style_id": val(jrow.get("sku_code") or jrow.get("sku_id")) if jrow else "NULL",
                "mapping_evidence": f"table=wanpan.jst_v_sku/jst_dwd_mall_item; i_id_exact={bool(jrow)}; img_url_exact={j_exact}; sku_id={val(jrow.get('sku_id')) if jrow else 'NULL'}; multi_group={in_multi}",
                "mapping_confidence": "confirmed" if j_exact else "unknown",
                "mapping_audit_verdict": "confirmed_endpoint" if j_exact else "insufficient_source_evidence",
                "audit_note": "JST endpoint verified by exact i_id and image URL" if j_exact else "JST source record or image URL not exactly matched",
            })
    finally:
        c.close()

    audit = pd.DataFrame(audit_rows)
    audit.to_csv(OUT / "jst_mapping_audit_v3.csv", index=False, encoding="utf-8-sig")

    # pair-level status
    cov_rows = []
    for pk, lab in labels[labels.business_line == "jst"].iterrows():
        pid = lab["priority_id"]
        sub = audit[audit.pair_id == pid]
        both_conf = len(sub) == 2 and all(sub.mapping_confidence == "confirmed")
        cand = roi_cand[roi_cand.priority_id == pid]
        prod_both = bool(len(cand[(cand.side == "query") & (cand.box_type == "product")]) and len(cand[(cand.side == "candidate_main") & (cand.box_type == "product")]))
        fam_q = set(cand[(cand.side == "query") & (cand.box_type == "part")].part_family) - {"", "NULL"}
        fam_c = set(cand[(cand.side == "candidate_main") & (cand.box_type == "part")].part_family) - {"", "NULL"}
        common = sorted(fam_q & fam_c)
        if pid in ("P02", "P03", "P04", "P12"):
            status = "audit_only"
        elif pid == "P09":
            status = "suspicious_asset_reuse"
        elif cand[(cand.side == "candidate_main")].image_id.eq("IMG005").any():
            status = "excluded_low_resolution"
        elif both_conf:
            status = "mapping_confirmed_pending_coverage_review"
        else:
            status = "pending_mapping_confirmation"
        main_ready = bool(both_conf and prod_both and common and status == "mapping_confirmed_pending_coverage_review")
        cov_rows.append({
            "priority_id": pid, "pair_key": pk, "business_line": "jst", "verdict": lab["corrected_verdict"], "group_id": lab["group_id"], "source": lab["market_source_type"],
            "mapping_confirmed": bool(both_conf),
            "mapping_audit_status": status,
            "A1_product_bbox_candidate_both": bool(prod_both),
            "A2_part_bbox_candidate_both": bool(common),
            "A1_main_ready": bool(main_ready), "A2_main_ready": bool(main_ready),
            "main_eligible_after_candidates": bool(main_ready),
            "common_part_families": ";".join(common),
            "v2_feature_ready": False,
            "promotion_status": status,
        })
    cov = pd.DataFrame(cov_rows)
    cov.to_csv(OUT / "jst_roi_coverage_matrix_v3.csv", index=False, encoding="utf-8-sig")

    report = {
        "status": "jst_mapping_audit_v3_source_records_only",
        "read_only_db": True,
        "no_feature_extraction": True,
        "no_evaluation": True,
        "no_training": True,
        "formal_annotations_modified": False,
        "audit_rows": int(len(audit)),
        "pairs": int(len(cov)),
        "mapping_confirmed_pairs": int(cov.mapping_confirmed.sum()),
        "main_eligible_after_candidates": int(cov.main_eligible_after_candidates.sum()),
        "pair_status_counts": cov.promotion_status.value_counts().to_dict(),
        "endpoint_confirmation_counts": audit.mapping_confidence.value_counts().to_dict(),
        "decision": "Only source-record mapping audit was performed. v2 extraction remains frozen unless coverage review and acceptance pass.",
    }
    (OUT / "jst_mapping_audit_report_v3.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nEndpoint evidence:")
    print(audit[["pair_id","endpoint_id","raw_product_id","candidate_product_key","sku_id","mapping_confidence","mapping_audit_verdict"]].to_string(index=False))
    print("\nCoverage:")
    print(cov[["priority_id","verdict","group_id","mapping_confirmed","mapping_audit_status","main_eligible_after_candidates"]].to_string(index=False))


if __name__ == "__main__":
    main()
