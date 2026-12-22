# -*- coding: utf-8 -*-
"""Mapping audit for first batch of 4:4 larger-pool candidate groups.

Read-only. Exact evidence only. No ROI annotation, no feature extraction.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pymysql

import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/first_batch_4x4_mapping_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = [
    "00008Fha3OR_vMQcHcY_t8AcsnKu-VdZM8lsDvZmkcGybYQ",
    "0000NpYo-TiGTtqFQgALdIKh8qCWcbdnb_RNrGL-9-QzWA0",
    "0000PWLhu-MhL9kiMRkSqSB3fMkWO2nERHN8sXehHgPu1BA",
    "0000vOYGjZRLV8TYruUAqsGK24D0C-A8xKTsrPrLxSmLxLE",
]
my = server.CFG["mysql"]


def uhash(u):
    return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()


def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], database=my.get("database") or my.get("db"),
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def fetch_market(c, keys):
    out = {}
    ph = ",".join(["%s"] * len(keys))
    with c.cursor() as cur:
        cur.execute(f"SELECT id,item_id,shop_name,item_title,img_url,item_url,stat_date FROM yingd.sc_market_rank WHERE item_id IN ({ph}) ORDER BY stat_date DESC", tuple(keys))
        for r in cur.fetchall():
            k = str(r.get("item_id") or "")
            if k and k not in out:
                out[k] = r
    return out


def fetch_jst(c, keys):
    out = {}
    ph = ",".join(["%s"] * len(keys))
    with c.cursor() as cur:
        cur.execute(f"SELECT raw_id,i_id,sku_id,sku_code,name,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC", tuple(keys))
        for r in cur.fetchall():
            k = str(r.get("i_id") or "")
            if k and k not in out:
                out[k] = r
    return out


def main():
    d = pd.read_csv("C:/Users/HZ/Desktop/无标题.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sub = d[d.market_source_key.isin(GROUPS)].copy()
    c = conn()
    try:
        market = fetch_market(c, sorted(set(sub.market_source_key)))
        jst = fetch_jst(c, sorted(set(sub.own_source_key)))
    finally:
        c.close()
    rows = []
    for _, r in sub.iterrows():
        m = market.get(r.market_source_key)
        j = jst.get(r.own_source_key)
        m_exact = bool(m and str(m.get("item_id") or "") == str(r.market_source_key) and str(m.get("img_url") or "").strip() == str(r.market_img_url or "").strip())
        j_exact = bool(j and str(j.get("i_id") or "") == str(r.own_source_key) and (
            str(j.get("pic") or "").strip() == str(r.own_img_url or "").strip() or
            str(j.get("pic_big") or "").strip() == str(r.own_img_url or "").strip()
        ))
        rows.append({
            "group_key": r.market_source_key,
            "pair_key": r.pair_key,
            "verdict": r.verdict,
            "market_item_id_exact": bool(m),
            "market_url_exact": m_exact,
            "candidate_i_id_exact": bool(j),
            "candidate_url_exact": j_exact,
            "market_raw_id": str(m.get("id")) if m else "NULL",
            "candidate_raw_id": str(j.get("raw_id")) if j else "NULL",
            "candidate_sku_id": str(j.get("sku_id")) if j else "NULL",
            "market_url_hash": uhash(r.market_img_url),
            "candidate_url_hash": uhash(r.own_img_url),
            "mapping_confirmed": bool(m_exact and j_exact),
        })
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "pair_mapping_audit.csv", index=False, encoding="utf-8-sig")

    summaries = []
    for g in GROUPS:
        x = a[a.group_key == g]
        conf = x[x.mapping_confirmed]
        summaries.append({
            "group_key": g,
            "pairs": int(len(x)),
            "same": int((x.verdict == "same").sum()),
            "diff": int((x.verdict == "diff").sum()),
            "market_id_exact": int(x.market_item_id_exact.sum()),
            "market_url_exact": int(x.market_url_exact.sum()),
            "candidate_id_exact": int(x.candidate_i_id_exact.sum()),
            "candidate_url_exact": int(x.candidate_url_exact.sum()),
            "mapping_confirmed_pairs": int(x.mapping_confirmed.sum()),
            "confirmed_same": int((conf.verdict == "same").sum()),
            "confirmed_diff": int((conf.verdict == "diff").sum()),
            "market_raw_ids": int(x[x.market_raw_id != "NULL"].market_raw_id.nunique()),
            "candidate_raw_ids": int(x[x.candidate_raw_id != "NULL"].candidate_raw_id.nunique()),
            "unique_url_hashes": int(pd.concat([x.market_url_hash, x.candidate_url_hash]).nunique()),
            "status": "confirmed_candidate_group" if (len(conf) and conf.verdict.nunique() >= 2) else ("confirmed_single_label" if len(conf) else "pending_mapping"),
        })
    s = pd.DataFrame(summaries)
    s.to_csv(OUT / "group_status.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "FIRST_BATCH_4x4_MAPPING_AUDIT_DONE",
        "groups": len(GROUPS), "pairs": int(len(a)),
        "mapping_confirmed_pairs": int(a.mapping_confirmed.sum()),
        "confirmed_groups_both_labels": int((s.status == "confirmed_candidate_group").sum()),
        "formal_group_status": "no ROI annotation or coverage audit performed",
        "no_roi_annotation": True, "no_feature_extraction": True, "no_training": True, "no_evaluation": True,
    }
    (OUT / "batch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nGroup status:")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
