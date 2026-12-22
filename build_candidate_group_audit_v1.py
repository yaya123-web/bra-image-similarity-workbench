# -*- coding: utf-8 -*-
"""Audit candidate groups G0002/G0019/G0006.

Read-only mapping + coverage audit. No feature extraction, no training, no evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pymysql

import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/candidate_group_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)

FULL = BASE / "e2a_review/error_review_full_254.csv"
DESKTOP = Path("C:/Users/HZ/Desktop/无标题.csv")
PRIORITY = BASE / "offline_e2a/labels/priority19_annotations.csv"
UNIQ = BASE / "offline_e2a/labels/unique_image_assets.csv"
CACHE = BASE / "p2_cache"
FM1 = BASE / "offline_e2a/experiments/features_v1/feature_manifest.csv"
FMP = BASE / "offline_e2a/experiments/features_original_patch_v1/feature_manifest.csv"
ROI = BASE / "offline_e2a/experiments/features_v2_coverage/jst_roi_pad_v2/jst_roi_bbox_candidates.csv"

GROUPS = ["G0002", "G0019", "G0006"]
my = server.CFG["mysql"]

def clean(u):
    u = str(u or "").strip()
    return "https:" + u if u.startswith("//") else u

def url_hash(u):
    u = clean(u)
    return hashlib.sha1(u.encode("utf-8")).hexdigest() if u else ""

def content_hash(uh):
    p = CACHE / (uh + ".img")
    return hashlib.sha1(p.read_bytes()).hexdigest() if p.exists() else ""

def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], database=my.get("database") or my.get("db"),
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)

def fetch_by_item(c, table, items):
    out = {}
    if not items:
        return out
    ph = ",".join(["%s"] * len(items))
    sql = f"SELECT id,item_id,shop_name,item_title,img_url,item_url,stat_date FROM {table} WHERE item_id IN ({ph}) ORDER BY stat_date DESC"
    with c.cursor() as cur:
        cur.execute(sql, tuple(items))
        for r in cur.fetchall():
            k = str(r.get("item_id") or "")
            if k and k not in out:
                out[k] = r
    return out

def fetch_jst(c, keys):
    out = {}
    if not keys:
        return out
    ph = ",".join(["%s"] * len(keys))
    sql = f"SELECT raw_id,i_id,sku_id,sku_code,name,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC"
    with c.cursor() as cur:
        cur.execute(sql, tuple(keys))
        for r in cur.fetchall():
            k = str(r.get("i_id") or "")
            if k and k not in out:
                out[k] = r
    missing = [k for k in keys if k not in out]
    if missing:
        ph = ",".join(["%s"] * len(missing))
        sql = f"SELECT raw_id,i_id,sku_id,sku_code,name,pic,pic_big,created,modified FROM wanpan.jst_dwd_mall_item WHERE i_id IN ({ph}) ORDER BY created_at DESC, dt DESC"
        with c.cursor() as cur:
            cur.execute(sql, tuple(missing))
            for r in cur.fetchall():
                k = str(r.get("i_id") or "")
                if k and k not in out:
                    out[k] = r
    return out

def main():
    full = pd.read_csv(FULL, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    desk = pd.read_csv(DESKTOP, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False).to_dict(orient="index")
    pri = pd.read_csv(PRIORITY, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
    uniq = pd.read_csv(UNIQ, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    by_url = {r.image_url_hash: r.image_id for _, r in uniq.iterrows()}
    by_content = {r.image_asset_hash: r.image_id for _, r in uniq.iterrows() if r.image_asset_hash}
    fm1 = pd.read_csv(FM1, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    fmp = pd.read_csv(FMP, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    orig_imgs = set(fm1[(fm1.experiment=="original_baseline") & (fm1.success=="True")].image_id) | set(fmp[(fmp.experiment=="original_baseline") & (fmp.success=="True")].image_id)
    roi = pd.read_csv(ROI, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    roi_imgs = set(roi.image_id)

    sub = full[(full.business_line=="jst") & full.group_id.isin(GROUPS)].copy()
    sub["verdict_use"] = sub.corrected_verdict.where(sub.corrected_verdict != "", sub.verdict)
    sub = sub[sub.pair_key.isin(set(desk))]
    c = conn()
    try:
        market_items = {st: sorted(set(sub[sub.market_source_type==st].market_key)) for st in sub.market_source_type.unique()}
        recs = {}
        for st, items in market_items.items():
            table = {"rank":"yingd.sc_market_rank", "comp":"yingd.tb_comp_shop_goods", "search":"yingd.tb_jingdian_xinpin"}.get(st)
            if table:
                recs[st] = fetch_by_item(c, table, items)
        jrecs = fetch_jst(c, sorted(set(sub.candidate_key)))
    finally:
        c.close()

    rows = []
    for _, r in sub.iterrows():
        pk = r.pair_key
        src = r.market_source_type
        mkey = r.market_key
        ckey = r.candidate_key
        d = desk[pk]
        murl = clean(d.get("market_img_url"))
        curl = clean(d.get("own_img_url"))
        mrec = recs.get(src, {}).get(mkey)
        jrec = jrecs.get(ckey)
        m_conf = bool(mrec and clean(mrec.get("img_url")) == murl and str(mrec.get("item_id")) == mkey)
        j_conf = bool(jrec and (clean(jrec.get("pic")) == curl or clean(jrec.get("pic_big")) == curl) and str(jrec.get("i_id")) == ckey)
        muh, cuh = url_hash(murl), url_hash(curl)
        mah, cah = content_hash(muh), content_hash(cuh)
        mid = by_url.get(muh) or by_content.get(mah, "")
        cid = by_url.get(cuh) or by_content.get(cah, "")
        in_pri = pk in pri.index
        audit_only = bool(in_pri and pri.loc[pk, "data_quality_audit"] == "yes")
        rows.append({
            "group_id": r.group_id, "pair_key": pk, "verdict": r.verdict_use,
            "market_source_type": src, "market_key": mkey, "candidate_key": ckey,
            "market_img_url_hash": muh, "candidate_img_url_hash": cuh,
            "market_content_hash": mah or "NULL", "candidate_content_hash": cah or "NULL",
            "market_image_id": mid or "NULL", "candidate_image_id": cid or "NULL",
            "market_mapping_confirmed": m_conf, "candidate_mapping_confirmed": j_conf,
            "mapping_pair_confirmed": bool(m_conf and j_conf),
            "market_raw_product_id": str(mrec.get("id")) if mrec else "NULL",
            "candidate_raw_product_id": str(jrec.get("raw_id")) if jrec else "NULL",
            "candidate_sku_id": str(jrec.get("sku_id")) if jrec else "NULL",
            "label_status": r.label_status or "original",
            "audit_only": audit_only,
            "original_feature_query": bool(mid in orig_imgs),
            "original_feature_candidate": bool(cid in orig_imgs),
            "A1_ROI_candidate_query": bool(mid in roi_imgs),
            "A1_ROI_candidate_candidate": bool(cid in roi_imgs),
            "A2_ROI_candidate_query": bool(mid in roi_imgs),
            "A2_ROI_candidate_candidate": bool(cid in roi_imgs),
        })
    audit = pd.DataFrame(rows)
    audit.to_csv(OUT / "candidate_group_pair_audit.csv", index=False, encoding="utf-8-sig")

    summaries = []
    for g in GROUPS:
        d = audit[audit.group_id == g]
        statuses = []
        for _, x in d.iterrows():
            if x.audit_only:
                statuses.append("audit-only")
            elif not x.mapping_pair_confirmed:
                statuses.append("pending")
            elif x.original_feature_query and x.original_feature_candidate and x.A1_ROI_candidate_query and x.A1_ROI_candidate_candidate:
                statuses.append("confirmed")
            else:
                statuses.append("pending")
        mh = pd.concat([d.market_img_url_hash, d.candidate_img_url_hash])
        summaries.append({
            "group_id": g,
            "pairs": int(len(d)),
            "same": int((d.verdict == "same").sum()),
            "diff": int((d.verdict == "diff").sum()),
            "market_keys": int(d.market_key.nunique()),
            "candidate_keys": int(d.candidate_key.nunique()),
            "unique_url_hashes": int(mh.nunique()),
            "mapping_confirmed_pairs": int(d.mapping_pair_confirmed.sum()),
            "audit_only_pairs": int(d.audit_only.sum()),
            "original_feature_both_pairs": int((d.original_feature_query & d.original_feature_candidate).sum()),
            "A1_ROI_candidate_both_pairs": int((d.A1_ROI_candidate_query & d.A1_ROI_candidate_candidate).sum()),
            "A2_ROI_candidate_both_pairs": int((d.A2_ROI_candidate_query & d.A2_ROI_candidate_candidate).sum()),
            "status_counts": pd.Series(statuses).value_counts().to_dict(),
            "group_status": "audit-only" if d.audit_only.all() else ("pending" if any(s == "pending" for s in statuses) else "confirmed"),
            "exclusion_reason": "contains current audit-only pair" if d.audit_only.any() else "coverage not ready",
        })
    s = pd.DataFrame(summaries)
    s.to_csv(OUT / "candidate_group_summary.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "candidate_group_mapping_and_coverage_audit_only",
        "no_feature_extraction": True, "no_training": True, "no_evaluation": True,
        "formal_annotations_modified": False, "online_modified": False,
        "groups": summaries,
        "note": "mapping uses exact item_id/i_id plus exact image URL; coverage checks only existing original features and existing ROI candidates.",
    }
    (OUT / "candidate_group_audit_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nPair audit:")
    print(audit[["group_id","verdict","market_source_type","mapping_pair_confirmed","audit_only","original_feature_query","original_feature_candidate","A1_ROI_candidate_query","A1_ROI_candidate_candidate"]].to_string(index=False))

if __name__ == "__main__":
    main()
