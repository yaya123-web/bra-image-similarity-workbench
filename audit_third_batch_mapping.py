# -*- coding: utf-8 -*-
"""Third batch mapping audit: four un-audited 3:3 candidate groups.

Read-only. Exact market item_id/img_url and JST i_id/pic matches only.
Ambiguous cases are exported as needs_human_confirmation.
No ROI annotation, no feature extraction, no training/evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pymysql

import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/third_batch_mapping_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
GROUPS = [
    "0000EfiigoTYd7OnpHiu5NDE8n-oFDcKRlMVrMHE6Qy9wr0",
    "0000NQVtJhp5R93V4I-Gs7rqEiaw3HYwGxCTcDxsZ9pWbdI",
    "0000OqlB2w3lfVfdGwjzdMpImezdoGGIVOkvAca6pRpd69M",
    "0000h2ExZxEkCzvyM-VMPmPjPjv3vLDNIbxcMT7uylnWrgA",
]
my = server.CFG["mysql"]


def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], database=my.get("database") or my.get("db"),
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def fetch_market(c, source_type, keys):
    table = {"rank": "yingd.sc_market_rank", "search": "yingd.tb_jingdian_xinpin"}.get(source_type)
    out = {}
    if not table or not keys:
        return out
    ph = ",".join(["%s"] * len(keys))
    with c.cursor() as cur:
        cur.execute(f"SELECT id,item_id,shop_name,item_title,img_url,item_url,stat_date FROM {table} WHERE item_id IN ({ph}) ORDER BY stat_date DESC", tuple(keys))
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
    with c.cursor() as cur:
        cur.execute(f"SELECT raw_id,i_id,sku_id,sku_code,name,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC", tuple(keys))
        for r in cur.fetchall():
            k = str(r.get("i_id") or "")
            if k and k not in out:
                out[k] = r
    return out


def uhash(u):
    return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()


def main():
    d = pd.read_csv("C:/Users/HZ/Desktop/无标题.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sub = d[d.market_source_key.isin(GROUPS)].copy()
    c = conn()
    try:
        mrecs = {}
        for st in sub.market_source_type.unique():
            keys = sorted(set(sub[sub.market_source_type == st].market_source_key))
            mrecs[st] = fetch_market(c, st, keys)
        jrecs = fetch_jst(c, sorted(set(sub.own_source_key)))
    finally:
        c.close()
    rows = []
    for _, r in sub.iterrows():
        m = mrecs.get(r.market_source_type, {}).get(r.market_source_key)
        j = jrecs.get(r.own_source_key)
        m_exact = bool(m and str(m.get("item_id") or "") == str(r.market_source_key) and str(m.get("img_url") or "").strip() == str(r.market_img_url or "").strip())
        j_exact = bool(j and str(j.get("i_id") or "") == str(r.own_source_key) and (
            str(j.get("pic") or "").strip() == str(r.own_img_url or "").strip() or
            str(j.get("pic_big") or "").strip() == str(r.own_img_url or "").strip()
        ))
        confirmed = bool(m_exact and j_exact)
        needs_human = bool((m and not m_exact) or (j and not j_exact))
        rows.append({
            "group_key": r.market_source_key,
            "pair_key": r.pair_key,
            "verdict": r.verdict,
            "market_source_type": r.market_source_type,
            "market_item_id_exact": bool(m),
            "market_url_exact": m_exact,
            "candidate_i_id_exact": bool(j),
            "candidate_url_exact": j_exact,
            "market_raw_id": str(m.get("id")) if m else "NULL",
            "candidate_raw_id": str(j.get("raw_id")) if j else "NULL",
            "candidate_sku_id": str(j.get("sku_id")) if j else "NULL",
            "market_title": str(m.get("item_title")) if m else "NULL",
            "candidate_name": str(j.get("name")) if j else "NULL",
            "market_url_hash": uhash(r.market_img_url),
            "candidate_url_hash": uhash(r.own_img_url),
            "mapping_confirmed": confirmed,
            "needs_human_confirmation": needs_human,
        })
    a = pd.DataFrame(rows)
    a.to_csv(OUT / "pair_mapping_audit.csv", index=False, encoding="utf-8-sig")
    hum = a[a.needs_human_confirmation & ~a.mapping_confirmed].copy()
    hum.to_csv(OUT / "needs_human_confirmation.csv", index=False, encoding="utf-8-sig")
    summaries = []
    for g in GROUPS:
        x = a[a.group_key == g]
        conf = x[x.mapping_confirmed]
        summaries.append({
            "group_key": g,
            "pairs": int(len(x)), "same": int((x.verdict == "same").sum()), "diff": int((x.verdict == "diff").sum()),
            "market_id_exact": int(x.market_item_id_exact.sum()), "market_url_exact": int(x.market_url_exact.sum()),
            "candidate_id_exact": int(x.candidate_i_id_exact.sum()), "candidate_url_exact": int(x.candidate_url_exact.sum()),
            "mapping_confirmed_pairs": int(x.mapping_confirmed.sum()),
            "confirmed_same": int((conf.verdict == "same").sum()), "confirmed_diff": int((conf.verdict == "diff").sum()),
            "needs_human_confirmation": int(x.needs_human_confirmation.sum()),
            "market_raw_ids": int(x[x.market_raw_id != "NULL"].market_raw_id.nunique()),
            "candidate_raw_ids": int(x[x.candidate_raw_id != "NULL"].candidate_raw_id.nunique()),
            "status": "confirmed_candidate" if len(conf) and conf.verdict.nunique() >= 2 else ("confirmed_single_label" if len(conf) else "pending_mapping"),
        })
    s = pd.DataFrame(summaries)
    s.to_csv(OUT / "group_status.csv", index=False, encoding="utf-8-sig")
    report = {
        "status": "THIRD_BATCH_MAPPING_AUDIT_DONE",
        "groups": len(s), "pairs": int(len(a)),
        "mapping_confirmed_pairs": int(a.mapping_confirmed.sum()),
        "confirmed_groups_both_labels": int((s.status == "confirmed_candidate").sum()),
        "needs_human_confirmation_pairs": int(len(hum)),
        "formal_identity_audit": "not performed",
        "no_roi_annotation": True, "no_feature_extraction": True, "no_training": True, "no_evaluation": True,
    }
    (OUT / "batch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nGroup status:")
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
