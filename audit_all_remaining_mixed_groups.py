# -*- coding: utf-8 -*-
"""Audit all remaining same/diff mixed groups with strict exact mapping.

Read-only source record lookup. No ROI, no feature extraction.
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd, pymysql
import server

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/all_remaining_mapping_audit_v1"
OUT.mkdir(parents=True, exist_ok=True)
my = server.CFG["mysql"]


def conn():
    return pymysql.connect(host=my["host"], port=int(my.get("port",3306)), user=my["user"],
                           password=my["password"], database=my.get("database") or my.get("db"),
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def fetch_market(c, st, keys):
    table={"rank":"yingd.sc_market_rank","search":"yingd.tb_jingdian_xinpin","comp":"yingd.tb_comp_shop_goods"}.get(st)
    out={}
    if not table: return out
    for i in range(0,len(keys),200):
        chunk=keys[i:i+200]; ph=",".join(["%s"]*len(chunk))
        with c.cursor() as cur:
            cur.execute(f"SELECT id,item_id,shop_name,item_title,img_url,item_url,stat_date FROM {table} WHERE item_id IN ({ph}) ORDER BY stat_date DESC",tuple(chunk))
            for r in cur.fetchall():
                k=str(r.get("item_id") or "")
                if k and k not in out: out[k]=r
    return out


def fetch_jst(c, keys):
    out={}
    for i in range(0,len(keys),200):
        chunk=keys[i:i+200]; ph=",".join(["%s"]*len(chunk))
        with c.cursor() as cur:
            cur.execute(f"SELECT raw_id,i_id,sku_id,sku_code,name,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC",tuple(chunk))
            for r in cur.fetchall():
                k=str(r.get("i_id") or "")
                if k and k not in out: out[k]=r
    return out


def uhash(u): return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()

def main():
    base=BASE/"offline_e2a/experiments/features_v2_coverage"
    screen=pd.read_csv(base/"larger_pool_screen_v1/mixed_group_screen.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False)
    audited=set()
    status_paths=list(base.glob("*batch*mapping*audit_v1/group_status.csv"))
    for p in status_paths:
        g=pd.read_csv(p,encoding="utf-8-sig",dtype=str,keep_default_na=False)
        audited |= set(x.split(":")[-1] for x in g.group_key)
    pri=pd.read_csv(BASE/"offline_e2a/labels/priority19_annotations.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False)
    for pk in pri[pri.group_id.isin({"G0001","G0002","G0004","G0006","G0015","G0019"})].pair_key:
        if ":" in pk: audited.add(pk.split(":",1)[1].split("|",1)[0])
    rem=screen[~screen.group_key.str.split(":",n=1).str[1].isin(audited)].copy()
    keys=set(rem.group_key.str.split(":",n=1).str[1])
    d=pd.read_csv("C:/Users/HZ/Desktop/无标题.csv",encoding="utf-8-sig",dtype=str,keep_default_na=False)
    sub=d[d.market_source_key.isin(keys)].copy()
    c=conn()
    try:
        mrecs={}
        for st in sub.market_source_type.unique():
            mrecs[st]=fetch_market(c,st,sorted(set(sub[sub.market_source_type==st].market_source_key)))
        jrecs=fetch_jst(c,sorted(set(sub.own_source_key)))
    finally:
        c.close()
    rows=[]
    for _,r in sub.iterrows():
        m=mrecs.get(r.market_source_type,{}).get(r.market_source_key)
        j=jrecs.get(r.own_source_key)
        m_exact=bool(m and str(m.get("item_id") or "")==str(r.market_source_key) and str(m.get("img_url") or "").strip()==str(r.market_img_url or "").strip())
        j_exact=bool(j and str(j.get("i_id") or "")==str(r.own_source_key) and (str(j.get("pic") or "").strip()==str(r.own_img_url or "").strip() or str(j.get("pic_big") or "").strip()==str(r.own_img_url or "").strip()))
        rows.append({"group_key":r.market_source_key,"market_source_type":r.market_source_type,"pair_key":r.pair_key,"verdict":r.verdict,
                     "market_item_id_exact":bool(m),"market_url_exact":m_exact,"candidate_i_id_exact":bool(j),"candidate_url_exact":j_exact,
                     "market_raw_id":str(m.get("id")) if m else "NULL","candidate_raw_id":str(j.get("raw_id")) if j else "NULL",
                     "candidate_sku_id":str(j.get("sku_id")) if j else "NULL","market_title":str(m.get("item_title")) if m else "NULL",
                     "candidate_name":str(j.get("name")) if j else "NULL","market_url_hash":uhash(r.market_img_url),"candidate_url_hash":uhash(r.own_img_url),
                     "mapping_confirmed":bool(m_exact and j_exact),"needs_human_confirmation":bool((m and not m_exact) or (j and not j_exact))})
    a=pd.DataFrame(rows); a.to_csv(OUT/"pair_mapping_audit.csv",index=False,encoding="utf-8-sig")
    a[a.needs_human_confirmation & ~a.mapping_confirmed].to_csv(OUT/"needs_human_confirmation.csv",index=False,encoding="utf-8-sig")
    summaries=[]
    for gk in sorted(keys):
        x=a[a.group_key==gk]; conf=x[x.mapping_confirmed]
        summaries.append({"group_key":gk,"pairs":int(len(x)),"same":int((x.verdict=="same").sum()),"diff":int((x.verdict=="diff").sum()),
            "mapping_confirmed_pairs":int(x.mapping_confirmed.sum()),"confirmed_same":int((conf.verdict=="same").sum()),"confirmed_diff":int((conf.verdict=="diff").sum()),
            "needs_human_confirmation":int((x.needs_human_confirmation&~x.mapping_confirmed).sum()),
            "market_raw_ids":int(x[x.market_raw_id!="NULL"].market_raw_id.nunique()),"candidate_raw_ids":int(x[x.candidate_raw_id!="NULL"].candidate_raw_id.nunique()),
            "status":"confirmed_candidate" if len(conf) and conf.verdict.nunique()>=2 else ("confirmed_single_label" if len(conf) else "pending_mapping")})
    s=pd.DataFrame(summaries); s.to_csv(OUT/"group_status.csv",index=False,encoding="utf-8-sig")
    dual=s[s.status=="confirmed_candidate"]
    dual.to_csv(OUT/"dual_label_candidates.csv",index=False,encoding="utf-8-sig")
    report={"status":"ALL_REMAINING_MAPPING_AUDIT_DONE","audited_status_files":len(status_paths),"remaining_groups":int(len(rem)),"remaining_pairs":int(len(a)),
            "mapping_confirmed_pairs":int(a.mapping_confirmed.sum()),"dual_label_candidate_groups":int(len(dual)),
            "dual_label_group_ids":dual.group_key.tolist(),"needs_human_confirmation_pairs":int((a.needs_human_confirmation&~a.mapping_confirmed).sum()),
            "no_roi_annotation":True,"no_feature_extraction":True,"no_training":True,"no_evaluation":True}
    (OUT/"audit_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("\nDual candidates:")
    print(dual.to_string(index=False))

if __name__=="__main__": main()
