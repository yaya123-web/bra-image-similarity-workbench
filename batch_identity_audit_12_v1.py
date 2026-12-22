# -*- coding: utf-8 -*-
"""Batch identity audit for 12 dual-label candidates from all-remaining mapping audit."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import pandas as pd, pymysql
import server

BASE=Path(__file__).resolve().parent
SRC=BASE/'offline_e2a/experiments/features_v2_coverage/all_remaining_mapping_audit_v1/pair_mapping_audit.csv'
OUT=BASE/'offline_e2a/experiments/features_v2_coverage/batch_identity_audit_12_v1'
OUT.mkdir(parents=True,exist_ok=True)
my=server.CFG['mysql']

def conn():
    return pymysql.connect(host=my['host'],port=int(my.get('port',3306)),user=my['user'],password=my['password'],database=my.get('database') or my.get('db'),charset='utf8mb4',cursorclass=pymysql.cursors.DictCursor)

def fetch_market(c,st,keys):
    table={'rank':'yingd.sc_market_rank','search':'yingd.tb_jingdian_xinpin','comp':'yingd.tb_comp_shop_goods'}.get(st); out={}
    if not table: return out
    ph=','.join(['%s']*len(keys))
    with c.cursor() as cur:
        cur.execute(f"SELECT id,item_id,shop_name,item_title,img_url,item_url,stat_date FROM {table} WHERE item_id IN ({ph}) ORDER BY stat_date DESC",tuple(keys))
        for r in cur.fetchall():
            k=str(r.get('item_id') or '')
            if k and k not in out: out[k]=r
    return out

def fetch_jst(c,keys):
    out={}
    for i in range(0,len(keys),200):
        chunk=keys[i:i+200]; ph=','.join(['%s']*len(chunk))
        with c.cursor() as cur:
            cur.execute(f"SELECT raw_id,i_id,sku_id,sku_code,name,brand,pic,pic_big,created,modified FROM wanpan.jst_v_sku WHERE i_id IN ({ph}) ORDER BY dt DESC",tuple(chunk))
            for r in cur.fetchall():
                k=str(r.get('i_id') or '')
                if k and k not in out: out[k]=r
    return out

def raw_counts(c,raw_ids):
    out={}
    if not raw_ids: return out
    ph=','.join(['%s']*len(raw_ids))
    with c.cursor() as cur:
        cur.execute(f"SELECT raw_id,COUNT(DISTINCT i_id) n_iid,COUNT(DISTINCT sku_id) n_sku FROM wanpan.jst_v_sku WHERE raw_id IN ({ph}) GROUP BY raw_id",tuple(raw_ids))
        for r in cur.fetchall(): out[str(r['raw_id'])]=r
    return out

def main():
    a=pd.read_csv(SRC,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    conf=a[a.mapping_confirmed=='True'].copy()
    s=conf.groupby('group_key').agg(confirmed_same=('verdict',lambda x:(x=='same').sum()),confirmed_diff=('verdict',lambda x:(x=='diff').sum()),pairs=('pair_key','size')).reset_index()
    dual=s[(s.confirmed_same>0)&(s.confirmed_diff>0)].copy()
    d=pd.read_csv('C:/Users/HZ/Desktop/无标题.csv',encoding='utf-8-sig',dtype=str,keep_default_na=False)
    d['group_key']=d.market_source_type+':'+d.market_source_key
    gkeys=set(dual.group_key)
    desk=pd.read_csv('C:/Users/HZ/Desktop/无标题.csv',encoding='utf-8-sig',dtype=str,keep_default_na=False).set_index('pair_key',drop=False)
    sub=conf[conf.group_key.isin(gkeys)].copy()
    sub['own_source_key']=sub.pair_key.map(desk.own_source_key)
    c=conn()
    try:
        mrecs={}
        for st in sub.market_source_type.unique():
            mrecs[st]=fetch_market(c,st,sorted(set(sub[sub.market_source_type==st].group_key)))
        jrecs=fetch_jst(c,sorted(set(sub.own_source_key)))
        rcounts=raw_counts(c,sorted(set(x for x in sub.candidate_raw_id if x!='NULL')))
    finally: c.close()
    rows=[]
    for gk in gkeys:
        x=sub[sub.group_key==gk]
        market_titles=[]; candidate_names=[]; brands=[]; rawids=[]; iids=[]
        for _,r in x.iterrows():
            market_titles.append(r.market_title); candidate_names.append(r.candidate_name); rawids.append(r.candidate_raw_id); iids.append(r.candidate_sku_id)
            j=jrecs.get(r.own_source_key)
            if j and j.get('brand'): brands.append(str(j['brand']))
        rawids=[v for v in rawids if v!='NULL']
        max_raw_iid=max([int(rcounts.get(r,{}).get('n_iid',0)) for r in rawids],default=0)
        # cross-group URL reuse
        cand_h=set(x.candidate_url_hash); mh=set(x.market_url_hash)
        cand_cross=max([d[d.own_img_url.map(lambda u:hashlib.sha1(str(u).encode('utf-8')).hexdigest())==h].group_key.nunique() for h in cand_h],default=0)
        market_cross=max([d[d.market_img_url.map(lambda u:hashlib.sha1(str(u).encode('utf-8')).hexdigest())==h].group_key.nunique() for h in mh],default=0)
        # heuristic: source identity conflict if market title contains a brand not represented in candidate names
        title_brands=[b for b in ['ubras','维密','猫人','古今','浪莎','欧迪芬','都市丽人','波司登','优衣库'] if any(b in str(t) for t in market_titles)]
        cand_brands=[b for b in ['ubras','维密','猫人','古今','浪莎','欧迪芬','都市丽人','波司登','优衣库'] if any(b in str(t) for t in candidate_names)]
        brand_conflict=bool(title_brands and cand_brands and not set(title_brands).intersection(cand_brands))
        risk=[]
        if brand_conflict: risk.append('brand_conflict')
        if max_raw_iid>20: risk.append('raw_id_broad')
        if cand_cross>1: risk.append('candidate_url_cross_group')
        if market_cross>1: risk.append('market_url_cross_group')
        status='identity_conflict' if risk else 'identity_candidate_pending_image_review'
        rows.append({'group_key':gk,'pairs':int(len(x)),'confirmed_same':int((x.verdict=='same').sum()),'confirmed_diff':int((x.verdict=='diff').sum()),
                     'market_titles':' || '.join(sorted(set(market_titles)))[:500],'candidate_names':' || '.join(sorted(set(candidate_names)))[:500],
                     'candidate_raw_ids':' || '.join(sorted(set(rawids))),'candidate_skus':' || '.join(sorted(set(iids)))[:500],
                     'market_brands':'/'.join(title_brands),'candidate_brands':'/'.join(cand_brands),'max_raw_iid_count':max_raw_iid,
                     'candidate_url_cross_group':cand_cross,'market_url_cross_group':market_cross,'risk_flags':'/'.join(risk),'status':status})
    df=pd.DataFrame(rows).sort_values(['status','confirmed_same','confirmed_diff'],ascending=[True,False,False])
    df.to_csv(OUT/'identity_batch_summary.csv',index=False,encoding='utf-8-sig')
    candidates=df[df.status=='identity_candidate_pending_image_review']
    candidates.to_csv(OUT/'identity_candidates.csv',index=False,encoding='utf-8-sig')
    report={'status':'BATCH_IDENTITY_AUDIT_DONE','dual_label_groups':int(len(df)),'identity_conflict_groups':int((df.status=='identity_conflict').sum()),
            'identity_candidate_groups':int(len(candidates)),'candidate_group_ids':candidates.group_key.tolist(),
            'no_roi_annotation':True,'no_feature_extraction':True,'no_training':True,'no_evaluation':True}
    (OUT/'batch_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print('\nCandidates:')
    print(candidates[['group_key','confirmed_same','confirmed_diff','market_brands','candidate_brands','max_raw_iid_count','risk_flags']].to_string(index=False))

if __name__=='__main__': main()
