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

def records(run):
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
            cur.execute("""SELECT market_source_type,market_source_key,market_img_url,jst_top_json
                FROM yingd.selection_opportunities WHERE owner_id=%s AND run_id=%s
                ORDER BY id""",(owner,run))
            return list(cur.fetchall())
    finally:
        c.close()

def img(url,label):
    url=str(url or "").strip()
    if url.startswith("//"): url="https:"+url
    src=escape(url,quote=True) if url.lower().startswith(("https://","http://")) else ""
    return '<figure><img loading="lazy" referrerpolicy="no-referrer" src="'+src+'"><figcaption>'+escape(label)+'</figcaption></figure>'

def compare(idx, rows, mv, mk, builder=None, full=False):
    K,V=idx["keys"],idx["vectors"]
    pm={(k["source_type"],str(k["source_key"])):i for i,k in enumerate(K)}
    J=np.array([i for i,k in enumerate(K) if k["source_type"]=="jst" and S.jst_identity(k)],dtype=int)
    ids=[S.jst_identity(K[i]) for i in J]
    raw=[str(K[i].get("style_code") or K[i]["source_key"]).strip() for i in J]
    lookup={v:i for i,v in enumerate(raw)}
    if not len(J) or mv is None or not mk or mv.shape!=(len(mk),V.shape[1]):
        raise SystemExit("主索引或多图索引缺失、维度不符，停止比较")
    pairs=[(r,pm.get((r["market_source_type"],str(r["market_source_key"])))) for r in rows]
    pairs=[(r,i) for r,i in pairs if i is not None]
    if not pairs: raise SystemExit("本次记录与当前索引没有交集")
    P=np.array([i for _,i in pairs])
    Q=V[P]
    scores=S.zone_scores(Q,V[J],idx)
    C=idx.get("color")
    if C is not None and len(C)==len(K):
        x,y=C[P].astype("float32"),C[J].astype("float32")
        scores=np.where(np.any(x,1)[:,None]&np.any(y,1)[None,:],.9*scores+.1*(x@y.T),scores)
    penalty=np.zeros(len(J))
    oc=S.CFG["opportunity"]
    try:
        from jst_pool import load_pools
        clear,fb=load_pools(J,K)
        if fb is not None and len(clear): penalty[~np.isin(J,clear)]=float(oc.get("jst_low_penalty",.02))
    except Exception:
        print("未启用清晰度扣分")
    scores-=penalty
    stats=Counter()
    stats.update({"扫描记录":len(rows),"成功复算":len(P),"聚水潭标准款数":len(set(ids)),
        "多图总行数":len(mk),"多图可关联行数":sum(str(k[0]).strip() in lookup for k in mk),
        "有副图的标准款数":len({ids[lookup[str(k[0]).strip()]] for k in mk if str(k[0]).strip() in lookup})})
    for title in ["与保存结果仅A一致","与保存结果仅B一致","两者均一致","两者均不一致","首款改变","前五款集合改变","B前五使用副图的参考图数"]:
        stats[title]=0
    extra=Q@mv.T
    pages=[]
    if builder:
        from jst_local import Ranker
        todo=[K[pos].get("img_url") for _,pos in pairs]
        if full:
            todo.extend(K[i].get("img_url") for i in J)
            todo.extend(url for _,url in mk)
        else:
            for n,a in enumerate(scores):
                todo.extend(K[J[c]].get("img_url") for c in S.distinct_hits(a,ids,32))
                for j in np.argsort(-extra[n])[:32]:
                    todo.append(mk[j][1])
        print("准备局部轮廓，去重前图片数",len(todo),flush=True)
        builder.prepare(todo,"shape")
        ranker=Ranker(S.INDEX_DIR,K,J,mk)
        stats["识别到上衣轮廓的候选图片"]=len(set(ranker.bank[1]))
    for n,(r,pos) in enumerate(pairs):
        a=scores[n]
        b=a.copy()
        urls={}
        for (style,url),score in zip(mk,extra[n]):
            col=lookup.get(str(style).strip())
            if col is None or not url or not np.isfinite(score): continue
            if float(score)-penalty[col]>b[col]:
                b[col]=score-penalty[col]
                urls[col]=url
        def top(row,alt):
            return [(ids[c],str(alt.get(c) or K[J[c]].get("img_url") or ""),float(row[c]),c)
                    for c in S.distinct_hits(row,ids,5)]
        A,B=top(a,{}),top(b,urls)
        groups=[("A 主图",A),("B 加副图",B)]
        if builder:
            print("局部复核",n+1,"/",len(pairs),flush=True)
            new,images,local,shape=ranker.rank(K[pos].get("img_url") or "",a,b,urls,ids,S.distinct_hits,builder.prepare)
            active=len(local)>=5 or bool(shape)
            result=top(new,images) if active else (B if oc.get("jst_use_multi",False) else A)
            groups.append(("C 局部" if active else "C 未生效",result))
            stats["C有效复核"]+=int(active)
            stats["C有效局部细节"]+=int(len(local)>=5)
            stats["C有轮廓候选"]+=int(bool(shape))
            stats["C与A首款不同"]+=int(A[0][0]!=result[0][0])
            if K[pos].get("image_hash")=="ea3cd7aaaac44d39c663e6081ea78020986afcf37e9849a2af276200cd7d4a6e":
                for name,values in (("A",a),("B",b),("C",new if active else (b if oc.get("jst_use_multi",False) else a))):
                    order=S.distinct_hits(values,ids,len(ids))
                    for rank,c in enumerate(order,1):
                        if ids[c] in ("ZH982","ZH982红品","ZH982红色"):
                            stats[name+" 红色参考图 "+ids[c]+" 名次"]=rank
        old=r.get("jst_top_json") or []
        if isinstance(old,str): old=json.loads(old) or []
        saved=[(x.get("style_code"),str(x.get("img_url") or "")) for x in old[:5]]
        sa,sb=([x[:2] for x in t] for t in (A,B))
        stats[("两者均一致" if sb==saved else "与保存结果仅A一致") if sa==saved else
              ("与保存结果仅B一致" if sb==saved else "两者均不一致")]+=1
        stats["首款改变"]+=int(A[0][0]!=B[0][0])
        stats["前五款集合改变"]+=int({x[0] for x in A}!={x[0] for x in B})
        stats["B前五使用副图的参考图数"]+=int(any(c in urls for _,_,_,c in B))
        html='<section>'+img(r["market_img_url"],str(n+1)+" · 参考图")+'<div>'
        for title,items in groups:
            html+='<div class="line"><b>'+title+'<br><label><input type="checkbox" data-g="'+title[0]+'" onchange="count()">有相似款</label></b>' 
            for code,url,score,c in items:
                if builder and items is result and active:
                    code+=(" · 轮廓" if c in shape else "")+(" · 细节" if c in local else "")
                html+=img(url,f"{code} {score:.3f}"+(" · 副图" if items is B and c in urls else ""))
            html+="</div>"
        pages.append(((sa==sb if not builder else sa==[x[:2] for x in result]),html+"</div></section>"))
    return stats,"".join(html for _,html in sorted(pages,key=lambda x:x[0]))

def main():
    run=input("扫描批次（回车使用 scan_20261223_130533）：").strip() or "scan_20261223_130533"
    rows=records(run)
    if not rows: raise SystemExit("当前身份未找到该批次，可能已被新扫描覆盖。请改用当前页面的 run_id。")
    idx=S.load_index()
    if not idx: raise SystemExit("未找到当前索引")
    mv,mk=S.jst_multi_index()
    mode=input("回车试跑前20条，1 全批候选，2 全批并扫描全库轮廓（较慢），A 仅原对照：").strip().upper()
    builder=None
    if mode!="A":
        from build_jst_local import Builder
        builder=Builder(S.INDEX_DIR)
        if mode not in ("1","2"): rows=rows[:20]
    stats,html=compare(idx,rows,mv,mk,builder,mode=="2")
    if builder: stats.update(builder.stats)
    summary="批次 "+run+"\n当前配置 jst_use_multi="+str(S.CFG["opportunity"].get("jst_use_multi",False))
    summary+="\n当前索引 "+str(idx["meta"].get("version"))+"\n"+"\n".join(f"{k} = {v}" for k,v in stats.items())
    summary+="\n保存结果按前五款号和图片地址有序比较。排名变化不代表准确率。副图权重文件版本尚未独立核验。"
    path=Path("jst_review_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    print(summary)
    path.with_suffix(".txt").write_text(summary,encoding="utf8")
    page=path.with_suffix(".html")
    page.write_text("""<!doctype html><meta charset="utf-8"><title>聚水潭图款复核</title>
<style>body{background:#edf2f6;font:15px sans-serif;margin:3%;color:#183449}
section,.line{display:flex;align-items:center;gap:10px}section,pre{background:white;padding:16px;margin:15px 0}
figure{margin:3px;width:12vw}img{width:100%;height:11vw;object-fit:contain}figcaption{overflow-wrap:anywhere}
b{width:85px}pre{white-space:pre-wrap}</style><h1>聚水潭相似款复核</h1>请逐组勾选前五中至少有一款符合选品要求的组。勾选仅在当前页面有效，刷新清空。<p id="sum"></p><script>
function count(){document.getElementById("sum").textContent=["A","B","C"].map(g=>g+" 命中 "+document.querySelectorAll("input[data-g="+g+"]:checked").length).join(" / ")}
</script>图片从原商品地址加载。<pre>"""+escape(summary)+"</pre>"+html,encoding="utf8")
    print(page.name)
    webbrowser.open(page.resolve().as_uri())

if __name__=="__main__": main()
