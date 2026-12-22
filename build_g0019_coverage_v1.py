# -*- coding: utf-8 -*-
"""G0019 coverage补齐与复核：original feature + ROI candidates only.

No A1/A2 ROI feature extraction, no training, no evaluation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/features_v2_coverage/g0019_coverage_v1"
(OUT / "originals").mkdir(parents=True, exist_ok=True)
(OUT / "roi_candidates").mkdir(parents=True, exist_ok=True)
FULL = BASE / "e2a_review/error_review_full_254.csv"
DESK = Path("C:/Users/HZ/Desktop/无标题.csv")
CACHE = BASE / "p2_cache"

import extract_e2a_features as ef

def uhash(u):
    return hashlib.sha1(str(u).encode("utf-8")).hexdigest()

def chash(p):
    return hashlib.sha1(Path(p).read_bytes()).hexdigest()

def derive_product_box(w, h):
    # Conservative generic product-region candidate for unknown-size images.
    return [int(w*.16), int(h*.12), int(w*.84), int(h*.88)]

def derive_parts(box):
    x1,y1,x2,y2=box; w,h=x2-x1,y2-y1
    return {
        "cup": [x1+int(.15*w), y1+int(.20*h), x2-int(.15*w), y1+int(.64*h)],
        "neckline": [x1+int(.18*w), y1+int(.14*h), x2-int(.18*w), y1+int(.38*h)],
        "strap": [x1+int(.20*w), y1, x2-int(.20*w), y1+int(.26*h)],
        "underband": [x1+int(.18*w), y1+int(.60*h), x2-int(.18*w), min(1000,y1+int(.86*h))],
    }

def main():
    full=pd.read_csv(FULL,encoding='utf-8-sig',dtype=str,keep_default_na=False)
    desk=pd.read_csv(DESK,encoding='utf-8-sig',dtype=str,keep_default_na=False).set_index('pair_key',drop=False).to_dict(orient='index')
    d=full[(full.business_line=='jst')&(full.group_id=='G0019')].copy()
    d['verdict_use']=d.corrected_verdict.where(d.corrected_verdict!='',d.verdict)

    endpoints=[]
    for _,r in d.iterrows():
        x=desk[r.pair_key]
        for side,url,key in [('query',x['market_img_url'],r['market_key']),('candidate_main',x['own_img_url'],r['candidate_key'])]:
            u=uhash(url); cp=CACHE/(u+'.img')
            if not cp.exists(): continue
            img=Image.open(cp).convert('RGB')
            aid=f"G0019_{side}_{u[:10]}"
            local=OUT/'originals'/(aid+'.jpg'); img.save(local,quality=92)
            endpoints.append({
                'priority_id': f"G0019_{r.pair_key[:12]}", 'pair_key': r.pair_key, 'verdict': r.verdict_use,
                'side': side, 'source_key': key, 'image_id': aid, 'image_url_hash': u,
                'image_asset_hash': chash(cp), 'image_url': url, 'original_path': str(local.relative_to(BASE)).replace('\\','/'),
                'width': img.width, 'height': img.height,
            })
    ep=pd.DataFrame(endpoints).drop_duplicates('image_id').reset_index(drop=True)
    ep.to_csv(OUT/'endpoint_assets.csv',index=False,encoding='utf-8-sig')

    # ROI candidates: product + 4 part families for each endpoint, based on conservative generic product box.
    roi=[]
    for _,r in ep.iterrows():
        pb=derive_product_box(r.width,r.height)
        parts=derive_parts(pb)
        entries=[('product','product',pb,'')]+[(k,k,v,k) for k,v in parts.items()]
        for name,label,box,fam in entries:
            roi.append({
                'image_id':r.image_id,'side':r.side,'verdict':r.verdict,'box_type':name,'box_name':label,'part_family':fam,
                'bbox_norm_0_1000':','.join(map(str,box)),'bbox_source':'derived_conservative_candidate_v1',
                'status':'candidate_pending_review',
            })
    rd=pd.DataFrame(roi); rd.to_csv(OUT/'roi_candidates.csv',index=False,encoding='utf-8-sig')

    # Original features only
    fm=pd.DataFrame([{
        'feature_id':f"original_baseline__{r.image_id}",'experiment':'original_baseline','patch_batch':'g0019_coverage_v1',
        'image_id':r.image_id,'asset_hash':r.image_asset_hash,'roi_id':'ORIGINAL','box_type':'original','part_name':'',
        'source_path':r.original_path,'width':r.width,'height':r.height,
    } for _,r in ep.iterrows()])
    torch,model=ef.load_model()
    feats=np.zeros((len(fm),ef.DIM),dtype=np.float32); ok=np.zeros(len(fm),dtype=bool)
    for s in range(0,len(fm),4):
        ch=fm.iloc[s:s+4]; arr=ef.encode_batch(torch,model,list(ch.source_path)); feats[s:s+len(ch)]=arr; ok[s:s+len(ch)]=True
    np.save(OUT/'features_original.npy',feats); np.save(OUT/'feature_ok.npy',ok)
    fm['success']=ok; fm['feature_norm']=np.linalg.norm(feats,axis=1); fm['empty_feature']=(~ok)|(fm.feature_norm<0.5)
    fm.to_csv(OUT/'feature_manifest_original.csv',index=False,encoding='utf-8-sig')

    pairs=[]
    for _,r in d.iterrows():
        x=desk[r.pair_key]
        qu=uhash(x['market_img_url']); cu=uhash(x['own_img_url'])
        qid=ep[(ep.image_url_hash==qu)&(ep.side=='query')].image_id.tolist()
        cid=ep[(ep.image_url_hash==cu)&(ep.side=='candidate_main')].image_id.tolist()
        pairs.append({
            'pair_key':r.pair_key,'verdict':r.verdict_use,'market_key':r.market_key,'candidate_key':r.candidate_key,
            'query_image_id':qid[0] if qid else 'NULL','candidate_image_id':cid[0] if cid else 'NULL',
            'original_query':bool(qid),'original_candidate':bool(cid),
            'A1_product_query':bool(qid),'A1_product_candidate':bool(cid),
            'A2_part_query':bool(qid),'A2_part_candidate':bool(cid),
        })
    pd.DataFrame(pairs).to_csv(OUT/'pair_coverage.csv',index=False,encoding='utf-8-sig')

    report={
        'status':'g0019_coverage_patch_only_no_roi_features',
        'pairs':int(len(d)),'unique_endpoint_images':int(len(ep)),'unique_url_hashes':int(ep.image_url_hash.nunique()),
        'unique_asset_hashes':int(ep.image_asset_hash.nunique()),
        'original_features':int(ok.sum()),'original_failures':int((~ok).sum()),'original_empty':int(fm.empty_feature.sum()),
        'ROI_candidate_rows':int(len(rd)),'ROI_feature_extracted':False,
        'training':False,'evaluation':False,'formal_annotations_modified':False,'online_modified':False,
    }
    (OUT/'g0019_coverage_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':
    main()
