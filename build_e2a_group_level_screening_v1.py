# -*- coding: utf-8 -*-
"""Independent group-level screening for E2-A candidate groups.

Read-only mapping evidence + group/asset relation + ROI coverage status.
No feature extraction, no training, no evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import pymysql

import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/group_level_screening_v1"
OUT.mkdir(parents=True, exist_ok=True)
FULL = BASE / "e2a_review/error_review_full_254.csv"
DESK = Path("C:/Users/HZ/Desktop/无标题.csv")
PRIORITY = BASE / "offline_e2a/labels/priority19_annotations.csv"
my = server.CFG["mysql"]

# Groups already used as main JST groups or archived for rule validation.
EXCLUDED_GROUPS = {"G0004", "G0001", "G0019"}
# Historical exclusions from prior user/GPT decisions.
RISK_GROUPS = {"G0015"}


def uhash(u):
    return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()


def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], database=my.get("database") or my.get("db"),
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def fetch_market(c, table, keys):
    out = {}
    if not keys:
        return out
    ph = ",".join(["%s"] * len(keys))
    with c.cursor() as cur:
        cur.execute(f"SELECT id,item_id,img_url,stat_date FROM {table} WHERE item_id IN ({ph}) ORDER BY stat_date DESC", tuple(keys))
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
        cur.execute(f"SELECT raw_id,i_id,sku_id,pic,pic_big,dt FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC", tuple(keys))
        for r in cur.fetchall():
            k = str(r.get("i_id") or "")
            if k and k not in out:
                out[k] = r
    missing = [k for k in keys if k not in out]
    if missing:
        ph = ",".join(["%s"] * len(missing))
        with c.cursor() as cur:
            cur.execute(f"SELECT raw_id,i_id,sku_id,pic,pic_big,created_at,dt FROM wanpan.jst_dwd_mall_item WHERE i_id IN ({ph}) ORDER BY created_at DESC, dt DESC", tuple(missing))
            for r in cur.fetchall():
                k = str(r.get("i_id") or "")
                if k and k not in out:
                    out[k] = r
    return out


def main():
    full = pd.read_csv(FULL, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    desk = pd.read_csv(DESK, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False).to_dict(orient="index")
    pri = pd.read_csv(PRIORITY, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("pair_key", drop=False)
    j = full[(full.business_line == "jst") & full.pair_key.isin(set(desk))].copy()
    j["verdict_use"] = j.corrected_verdict.where(j.corrected_verdict != "", j.verdict)
    j = j[~j.group_id.isin(EXCLUDED_GROUPS)].copy()

    c = conn()
    try:
        market = {}
        for st in j.market_source_type.unique():
            table = {"rank": "yingd.sc_market_rank", "comp": "yingd.tb_comp_shop_goods", "search": "yingd.tb_jingdian_xinpin"}.get(st)
            keys = sorted(set(j[j.market_source_type == st].market_key))
            if table:
                market[st] = fetch_market(c, table, keys)
        jst = fetch_jst(c, sorted(set(j.candidate_key)))
    finally:
        c.close()

    rows = []
    for _, r in j.iterrows():
        d = desk[r.pair_key]
        murl = str(d.get("market_img_url") or "").strip()
        curl = str(d.get("own_img_url") or "").strip()
        mrec = market.get(r.market_source_type, {}).get(r.market_key)
        jrec = jst.get(r.candidate_key)
        mok = bool(mrec and str(mrec.get("img_url") or "").strip() == murl and str(mrec.get("item_id") or "") == str(r.market_key))
        jok = bool(jrec and (str(jrec.get("pic") or "").strip() == curl or str(jrec.get("pic_big") or "").strip() == curl) and str(jrec.get("i_id") or "") == str(r.candidate_key))
        audit_only = bool(r.pair_key in pri.index and pri.loc[r.pair_key, "data_quality_audit"] == "yes")
        rows.append({
            "group_id": r.group_id, "pair_key": r.pair_key, "verdict": r.verdict_use,
            "market_source_type": r.market_source_type, "market_key": r.market_key, "candidate_key": r.candidate_key,
            "market_url_hash": uhash(murl), "candidate_url_hash": uhash(curl),
            "mapping_confirmed": bool(mok and jok), "audit_only": audit_only,
            "risk_group": r.group_id in RISK_GROUPS,
        })
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "pair_mapping_screen.csv", index=False, encoding="utf-8-sig")

    summaries = []
    for gid, g in d.groupby("group_id"):
        conf = g[g.mapping_confirmed & ~g.audit_only & ~g.risk_group]
        summaries.append({
            "group_id": gid,
            "pairs": int(len(g)),
            "same_pairs": int((g.verdict == "same").sum()),
            "diff_pairs": int((g.verdict == "diff").sum()),
            "mapping_confirmed_pairs": int(g.mapping_confirmed.sum()),
            "confirmed_same": int((conf.verdict == "same").sum()),
            "confirmed_diff": int((conf.verdict == "diff").sum()),
            "audit_only_pairs": int(g.audit_only.sum()),
            "risk_group": bool(gid in RISK_GROUPS),
            "market_keys": int(g.market_key.nunique()),
            "candidate_keys": int(g.candidate_key.nunique()),
            "unique_url_hashes": int(pd.concat([g.market_url_hash, g.candidate_url_hash]).nunique()),
            "roi_coverage": "none_in_current_manual_annotations",
            "screen_status": (
                "candidate_both_labels" if conf.verdict.nunique() >= 2 else
                "candidate_single_label" if len(conf) else
                "excluded_risk" if gid in RISK_GROUPS else
                "pending_mapping"
            ),
        })
    s = pd.DataFrame(summaries).sort_values(
        ["candidate_both_labels", "confirmed_same", "confirmed_diff", "pairs"] if "candidate_both_labels" in summaries[0] else ["pairs"],
        ascending=False,
    )
    # simpler deterministic reorder
    s = s.assign(priority=(s.screen_status == "candidate_both_labels").astype(int) * 100 + s.confirmed_same + s.confirmed_diff)
    s = s.sort_values("priority", ascending=False).drop(columns="priority")
    s.to_csv(OUT / "group_screen_summary.csv", index=False, encoding="utf-8-sig")

    both = s[s.screen_status == "candidate_both_labels"]
    report = {
        "status": "group_level_screening_only_no_extraction",
        "excluded_groups": sorted(EXCLUDED_GROUPS),
        "risk_groups": sorted(RISK_GROUPS),
        "groups_screened": int(len(s)),
        "candidate_both_labels_groups": int(len(both)),
        "candidate_both_labels_group_ids": both.group_id.tolist(),
        "main_ready_groups": 0,
        "reason": "ROI coverage is not present for any screened group; group-level admission requires mapping first, then ROI annotation coverage, then explicit acceptance.",
        "no_feature_extraction": True, "no_training": True, "no_evaluation": True,
    }
    (OUT / "group_screen_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\nTop groups:")
    print(s.head(15).to_string(index=False))


if __name__ == "__main__":
    main()
