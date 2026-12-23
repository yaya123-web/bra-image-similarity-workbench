@echo off
rem = r"""
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -X utf8 -x "%~f0"
pause
exit /b
:missing
echo Place beside run.cmd in your installed project.
pause
exit /b
"""
import json, webbrowser, getpass
from collections import Counter
from pathlib import Path
from datetime import datetime
from html import escape
from urllib.parse import urlsplit
import numpy as np
import server as S

def records():
    owner=S.LOCAL_OWNER
    if not owner or S.TOKENS:
        token=getpass.getpass("本地访问令牌（本机免登录可直接回车）：")
        if token:
            owner=(S.TOKENS.get(token) or {}).get("owner_id")
    if not owner:
        raise SystemExit("没有可用的本地身份")
    c=S._new_conn()
    try:
        with c.cursor() as cur:
            cur.execute("START TRANSACTION READ ONLY")
            cur.execute("""SELECT pair_key,verdict,tag,market_img_url,own_img_url
                FROM yingd.selection_calib_pairs WHERE owner_id=%s
                AND verdict IN ('same','diff') ORDER BY id""",(owner,))
            return list(cur.fetchall())
    finally:
        c.close()

from collections import defaultdict
import zipfile, csv, io
from jst_local import Ranker

def labels(rows,K,pm,ids,stats):
    by=defaultdict(set)
    known=set(ids)
    for r in rows:
        v=r["verdict"]
        stats["原始_"+v]+=1
        try:
            left,right=r["pair_key"].split("|",1)
            st,sk=left.split(":",1)
        except ValueError:
            stats["键异常"]+=1
            continue
        if st not in ("comp","rank","search"):
            stats["非市场参考"]+=1
            continue
        if r.get("tag")=="retrieve" and v=="diff":
            stats["旧检索负例待核"]+=1
            continue
        if right.startswith("jst:"):
            raw=right[4:]
            code=raw if raw in known else S.jst_identity({"style_code":raw})
            if code not in known:
                stats["聚水潭款未映射_"+v]+=1
                continue
        elif r.get("tag")=="retrieve" and ("jst",right) in pm and ("ods",right) not in pm:
            k=K[pm["jst",right]]
            if not r.get("own_img_url") or r["own_img_url"]!=k.get("img_url"):
                stats["无前缀图片不符"]+=1
                continue
            code=S.jst_identity(k)
            if code not in known:
                stats["聚水潭款未映射_"+v]+=1
                continue
            stats["通过原始编号及图片恢复聚水潭"]+=1
        else:
            stats["我店或来源不确定_"+v]+=1
            continue
        q=pm.get((st,sk))
        if q is None:
            stats["参考图不在索引"]+=1
            continue
        if r.get("market_img_url") and r["market_img_url"]!=K[q].get("img_url"):
            stats["参考图网址变化"]+=1
            continue
        by[q,code].add(v)
    grouped=defaultdict(dict)
    for (q,code),v in by.items():
        if len(v)>1:
            stats["同参考同款判定冲突"]+=1
            continue
        grouped[q][code]=next(iter(v))
    return grouped

def audit(rows,idx,mv,mk):
    K,V=idx["keys"],idx["vectors"]
    pm={(k["source_type"],str(k["source_key"])):i for i,k in enumerate(K)}
    J=np.array([i for i,k in enumerate(K) if k["source_type"]=="jst" and S.jst_identity(k)],dtype=int)
    ids=[S.jst_identity(K[i]) for i in J]
    raw=[str(K[i].get("style_code") or K[i]["source_key"]).strip() for i in J]
    if not len(J) or mv is None or not mk or mv.shape!=(len(mk),V.shape[1]):
        raise SystemExit("缺少匹配的主图或多图索引")
    stats=Counter()
    grouped=labels(rows,K,pm,ids,stats)
    stats["有效参考图"]=len(grouped)
    penalty=np.zeros(len(J))
    from jst_pool import load_pools
    clear,fb=load_pools(J,K)
    if fb is not None and len(clear):
        penalty[~np.isin(J,clear)]=float(S.CFG["opportunity"].get("jst_low_penalty",.02))
    ranker=Ranker(S.INDEX_DIR,K,J,mk)
    fields=["query","style","source","label","active","raw_rank","A_rank","B_rank","C_rank","A","B","C","patch","shape","alt","variant","in_pool"]
    buf=io.StringIO()
    writer=csv.writer(buf)
    writer.writerow(fields)
    aliases={}
    P=list(grouped)
    color=idx.get("color")
    for start in range(0,len(P),32):
        pp=P[start:start+32]
        print("只读复算",start+len(pp),"/",len(P),flush=True)
        raw_scores=S.zone_scores(V[pp],V[J],idx)
        scores=raw_scores.copy()
        if color is not None and len(color)==len(K):
            x,y=color[pp].astype("float32"),color[J].astype("float32")
            scores=np.where(np.any(x,1)[:,None]&np.any(y,1)[None,:],.9*scores+.1*(x@y.T),scores)
        extra=V[pp]@mv.T
        for n,q in enumerate(pp):
            a=scores[n]-penalty
            b=a.copy()
            best={}
            for (style,url),score in zip(mk,extra[n]):
                name=str(style).strip()
                if url and np.isfinite(score) and score>best.get(name,(-np.inf,None))[0]:
                    best[name]=(score,url)
            alt={}
            for col,name in enumerate(raw):
                if name in best and best[name][0]-penalty[col]>b[col]:
                    b[col]=best[name][0]-penalty[col]
                    alt[col]=best[name][1]
            pool=[]
            def select(arr,names,limit):
                ii=S.distinct_hits(arr,names,limit)
                pool.extend(ii)
                return ii
            c,urls,local,shape=ranker.rank(K[q].get("img_url"),a,b,alt,ids,select)
            active=len(local)>=5 or bool(shape)
            if not active: c=b if S.CFG["opportunity"].get("jst_use_multi") else a
            stats["C实际生效"]+=int(active)
            stats["C细节生效"]+=int(len(local)>=5)
            stats["C轮廓候选"]+=int(bool(shape))
            ranks=[]
            for arr in (raw_scores[n],a,b,c):
                order={}
                for col in np.argsort(-arr,kind="stable"):
                    order.setdefault(ids[col],(len(order)+1,col))
                ranks.append(order)
            pos=[t for t,v in grouped[q].items() if v=="same"]
            neg=[t for t,v in grouped[q].items() if v=="diff"]
            for v,items in (("same",pos),("diff",neg)):
                stats["有效对_"+v]+=len(items)
                if not items: continue
                stats[v+"参考数"]+=1
                for name,order in zip(("结构","A","B","C"),ranks):
                    rank=min(order[t][0] for t in items)
                    for cutoff in (1,5,24):
                        stats[f"{v}_{name}_前{cutoff}"]+=int(rank<=cutoff)
            if pos and neg:
                stats["同图同时有正负例"]+=1
                for name,order in zip(("结构","A","B","C"),ranks):
                    stats[name+"_最佳same领先最佳diff"]+=int(min(order[t][0] for t in pos)<min(order[t][0] for t in neg))
            if pos:
                for name,i in (("A",1),("B",2)):
                    before=any(ranks[i][t][0]<=5 for t in pos)
                    after=any(ranks[3][t][0]<=5 for t in pos)
                    if active:
                        stats["C生效且有same_"+name]+=1
                        stats[name+"到C救回"]+=int(after and not before)
                        stats[name+"到C丢失"]+=int(before and not after)
                stats["same未进24款初选"]+=int(not any(ids[i] in pos for i in pool))
            for code,v in grouped[q].items():
                aliases.setdefault(code,len(aliases)+1)
                ranks4=[order[code][0] for order in ranks]
                ia,ib,ic=[order[code][1] for order in ranks[1:]]
                writer.writerow([start+n+1,aliases[code],K[q]["source_type"],v,int(active),*ranks4,
                    round(a[ia],5),round(b[ib],5),round(c[ic],5),local.get(ic,""),shape.get(ic,""),
                    int(ib in alt),int(code.endswith(("红品","红色"))),int(any(ids[i]==code for i in pool))])
    return dict(stats),buf.getvalue()

def main():
    rows=records()
    idx=S.load_index()
    if not idx: raise SystemExit("缺少主索引")
    stats,table=audit(rows,idx,*S.jst_multi_index())
    out=Path("audit_labels_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".zip")
    summary=json.dumps(stats,ensure_ascii=False,indent=2)
    with zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("summary.json",summary)
        z.writestr("anonymous_pairs.csv",table.encode("utf-8-sig"))
    print(summary)
    print("仅含匿名编号与统计，不含图片、链接、令牌或商品名称。",out.name)

if __name__=="__main__": main()
