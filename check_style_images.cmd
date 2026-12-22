@echo off
rem = r"""
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist "server.py" goto missing
if not exist ".venv\Scripts\python.exe" goto missing
".venv\Scripts\python.exe" -X utf8 -x "%~f0"
pause
exit /b
:missing
echo Place this file beside run.cmd in the installed workbench folder.
pause
exit /b
"""
from pathlib import Path
from datetime import datetime
from urllib.parse import parse_qs,urlsplit
import re
requested=input("聚水潭款号（回车默认 ZH982）：").strip().upper() or "ZH982"
if not re.fullmatch(r"[A-Z0-9-]{1,64}",requested):
    print("请输入字母、数字或短横线组成的款号")
    raise SystemExit(1)
target=requested
aliases=set()
def contains(raw):
    return bool(re.search(r"(?<![A-Z0-9])[A-Z]{0,8}"+re.escape(requested)+r"(?![A-Z0-9])",str(raw or "").upper()))
report=Path(target+"_v2_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".txt")
from html import escape
import webbrowser
cards=[]
seen=set()
def add(label,url):
    url=str(url or "").strip()
    if url.startswith("//"): url="https:"+url
    if not url.lower().startswith(("https://","http://")) or (label,url) in seen: return
    seen.add((label,url))
    u=escape(url,quote=True)
    cards.append(f'<article><b>{escape(label)}</b><img referrerpolicy="no-referrer" src="{u}" onload="this.nextElementSibling.textContent=\'已加载\'" onerror="this.nextElementSibling.textContent=\'加载失败，请检查地址或图片权限\'"><span>加载中</span> · <a target="_blank" rel="noreferrer" href="{u}">查看原图</a></article>')
def preview():
    path=report.with_suffix(".html")
    page="""<!doctype html><meta charset="utf-8"><meta name="referrer" content="no-referrer">
<style>body{background:#f5f6fa;font:16px/1.7 sans-serif;color:#18253a;margin:4%}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(275px,1fr));gap:16px}article,pre{background:white;padding:18px;border-radius:14px;white-space:pre-wrap;overflow-wrap:anywhere}img{width:100%;height:300px;object-fit:contain;display:block}span{color:#476481}</style>
<h1>聚水潭图片核查 · """+escape(requested)+"""</h1>
<p>本地对照图仅供目测，不参与索引排名。可以同时选两张图片，图片不会上传。</p>
<input type=file multiple accept="image/*" onchange="for(const file of this.files){const img=document.createElement('img');img.src=URL.createObjectURL(file);document.getElementById('local').append(img)}">
<main id=local></main><h2>数据库及索引图片</h2><main>"""+("".join(cards) or "未读到可预览的 HTTP 图片地址，请查看下方诊断。")+"</main><h2>诊断记录</h2><pre>"+escape(report.read_text(encoding="utf8"))+"</pre>"
    path.write_text(page,encoding="utf8")
    print("图片预览",path.name)
    webbrowser.open(path.resolve().as_uri())
def log(*args):
    msg=" ".join(map(str,args))
    print(msg)
    with report.open("a",encoding="utf-8") as f:
        print(msg,file=f)

def error(stage,e):
    errno=e.args[0] if e.args and isinstance(e.args[0],int) else ""
    log(stage,"失败",type(e).__name__,errno)

def database():
    c=S._new_conn()
    try:
        with c.cursor() as cur:
            cur.execute("START TRANSACTION READ ONLY")
            cur.execute("""SELECT i_id,COUNT(*) AS n,COUNT(DISTINCT NULLIF(pic,'')) AS pics,
                SUM(CASE WHEN remark LIKE %s AND COALESCE(pic,'')<>'' THEN 1 ELSE 0 END) AS eligible
                FROM wanpan.jst_dwd_mall_item WHERE i_id IN (%s,%s) OR i_id LIKE %s GROUP BY i_id""",
                (S.bra_like(),target,"下架"+target,"%"+target+"%"))
            records=cur.fetchall()
            log("MySQL 匹配记录组数",len(records),"品类筛选",S.bra_like())
            for r in records:
                if contains(r["i_id"]) and code(r["i_id"]): aliases.add(code(r["i_id"]))
            for r in records[:20]:
                kind="精确" if r["i_id"]==target else ("停售" if r["i_id"].startswith("下架") else "含款号")
                log(kind,code(r["i_id"]),"记录数",r["n"],"不同主图",r["pics"],"符合品类且有图",r["eligible"])
            for table,label in [("jst_dwd_mall_item","商品表"),("jst_v_sku","SKU")]:
                try:
                    cur.execute("SELECT DISTINCT i_id,pic FROM wanpan."+table+" WHERE i_id LIKE %s AND pic IS NOT NULL AND pic<>'' LIMIT 60",("%"+requested+"%",))
                    for rec in cur.fetchall():
                        if contains(rec["i_id"]):
                            add(label+" · "+str(rec["i_id"]),rec.get("pic"))
                except Exception as e: error(label+"图片查询",e)
            log("数据库可预览地址数",len(cards))
            cur.execute("""SELECT i_id,COUNT(DISTINCT NULLIF(TRIM(pic),'')) AS n
                FROM wanpan.jst_v_sku WHERE i_id LIKE %s GROUP BY i_id""",("%"+requested+"%",))
            totals={}
            for rec in cur.fetchall():
                key=code(rec["i_id"])
                if key and contains(rec["i_id"]):
                    aliases.add(key)
                    totals[key]=totals.get(key,0)+int(rec["n"])
            for key in sorted(aliases|{requested}):
                log(key,"SKU图片数（按原始编号分别去重后合计）",totals.get(key,0))
    finally:
        c.close()

def code(raw):
    raw=str(raw or "").strip()
    if raw.startswith("下架"): return ""
    return S.clean_style_code(raw).upper()

def ranking(scores,ids,label):
    best={}
    for i in np.argsort(-scores,kind="stable"):
        if ids[i] and np.isfinite(scores[i]):
            best.setdefault(ids[i],float(scores[i]))
    names=list(best)
    for target in sorted(aliases|{requested}):
        if target not in best: continue
        log(label,target,"第",names.index(target)+1,"/",len(names),"分数",round(best[target],5),
            "第5名分数",round(best[names[4]],5) if len(names)>=5 else "不足5款")
    if not set(best).intersection(aliases|{requested}):
        log(label,"无有效目标向量")
        return


def main():
    global target
    log("聚水潭只读诊断",target)
    try: database()
    except Exception as e: error("MySQL",e)
    idx=S.load_index()
    if idx is None:
        log("当前索引不可用，请核对本地工作台启用的索引。")
        return
    keys,V=idx["keys"],idx["vectors"]
    log("索引",Path(S.INDEX_DIR).name,"向量形状",V.shape)
    if requested=="ZH982":
        exact=[k for k in keys if k.get("source_type")=="jst" and str(k.get("image_hash","")).lower()=="3368b76dce1d42afcc90ba2f56b83ba9710d5ffe1b1ae6b7c1241f75794a8277"]
        log("聚水潭平铺图文件指纹精确命中",len(exact),"（压缩或缺少指纹也会导致未命中）")
        for k in exact:
            label=code(k.get("style_code") or k.get("source_key"))
            log("同文件主款号",label)
            add("与上传平铺图文件一致 · "+label,k.get("img_url"))
    J=np.array([i for i,k in enumerate(keys) if k.get("source_type")=="jst"
        and code(k.get("style_code") or k.get("source_key"))],dtype=int)
    ids=[code(keys[i].get("style_code") or keys[i].get("source_key")) for i in J]
    for i,v in zip(J,ids):
        if any(contains(keys[i].get(k)) for k in ("style_code","source_key")):
            aliases.add(v)
    options=sorted((aliases|{requested}) & set(ids))
    log("可匹配主款号",options or "无","数据库或索引别名候选",sorted(aliases)[:20])
    A,R=S.jst_multi_index()
    aid=[code(v[0]) for v in (R or [])]
    for style,url in R or []:
        if contains(style) and code(style): aliases.add(code(style))
    for candidate in sorted(aliases|{requested}):
        log(candidate,"主索引行数",ids.count(candidate),"多图索引图片数",aid.count(candidate))
    log("主索引有效款数",len(set(ids)),"多图索引总图数",len(aid))
    hit=np.array([i for i,v in enumerate(ids) if v in options],dtype=int)
    for j in hit:
        add("主索引 · "+ids[j],keys[J[j]].get("img_url"))
    for style,url in R or []:
        if code(style) in aliases: add("多图索引 · "+code(style),url)
    if not len(hit):
        log("未找到符合编号规则的主索引记录，尚不能计算排名。")
        return
    market=[i for i,k in enumerate(keys) if k.get("source_type") in ("comp","rank","search")]
    matches=[i for i in market if requested=="ZH982" and str(keys[i].get("image_hash","")).lower()=="ea3cd7aaaac44d39c663e6081ea78020986afcf37e9849a2af276200cd7d4a6e"]
    if matches:
        log("已按文件指纹定位红色套装参考图")
    else:
        if requested=="ZH982": log("没有完全相同的文件指纹，图片重新压缩也可能导致此情况。")
        value=input("输入参考图的竞店商品ID或淘宝商品网址，直接回车可跳过排名：").strip()
        if not value:
            log("未提供参考链接，跳过排名。")
            return
        ref=parse_qs(urlsplit(value).query).get("id",[value])[0]
        matches=[i for i,k in enumerate(keys) if k.get("source_type") in ("comp","rank","search")
            and ref in (str(k.get("item_id") or ""),str(k.get("source_key") or ""))]
        if not matches:
            log("参考链接不在当前竞店或榜单索引，无法计算排名。")
            return
    oc=S.CFG.get("opportunity",{})
    penalties=np.zeros(len(J))
    try:
        from jst_pool import load_pools
        clear,fb=load_pools(J,keys)
        if fb is not None and len(clear):
            penalties[~np.isin(J,clear)]=float(oc.get("jst_low_penalty",.02))
        log("目标低清扣分",penalties[hit][:6].tolist())
    except Exception as e: error("清晰池，按无扣分计算",e)
    for pos in matches:
        add("参考图 · "+str(keys[pos].get("source_key")),keys[pos].get("img_url"))
        log("参考来源",keys[pos]["source_type"],"按款去重，以下为本地扫描模拟")
        q=V[pos]
        raw=S.zone_scores(q[None,:],V[J],idx)[0]
        ranking(raw,ids,"结构")
        base=raw.copy()
        C=idx.get("color")
        if C is not None and len(C)==len(keys) and np.any(C[pos]):
            cj=C[J].astype("float32")
            base=np.where(np.any(cj,axis=1),.9*raw+.1*(cj@C[pos].astype("float32")),raw)
        ranking(base,ids,"结构及可用颜色")
        ranking(base-penalties,ids,"加清晰度扣分")
        picked=set()
        for j in np.argsort(-(base-penalties),kind="stable"):
            if ids[j] in picked: continue
            picked.add(ids[j])
            add("模拟第"+str(len(picked))+"名 · "+ids[j],keys[J[j]].get("img_url"))
            if len(picked)==5: break
        if A is not None and A.shape==(len(aid),len(q)):
            by={}
            for key,score in zip(aid,A@q):
                if key and np.isfinite(score): by[key]=max(by.get(key,-np.inf),float(score))
            fused=np.maximum(base,[by.get(v,-np.inf) for v in ids])
            ranking(fused-penalties,ids,"多图实验（未核验模型版本）")
        else: log("多图索引缺失或维度不符")
try:
    import numpy as np
    import server as S
    main()
except Exception as e:
    error("诊断",e)
print("报告文件",report.name)
preview()
