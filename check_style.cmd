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
    return bool(re.search(r"(?<![A-Z0-9])"+re.escape(requested)+r"(?![A-Z0-9])",str(raw or "").upper()))
report=Path(target+"_"+datetime.now().strftime("%Y%m%d_%H%M%S")+".txt")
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
            cur.execute("SELECT COUNT(DISTINCT NULLIF(pic,'')) AS n FROM wanpan.jst_v_sku WHERE i_id=%s",(target,))
            log("精确款号 SKU 图片数",cur.fetchone()["n"])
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
    if target not in best:
        log(label,"无有效目标向量")
        return
    log(label,"第",names.index(target)+1,"/",len(names),"分数",round(best[target],5),
        "第5名分数",round(best[names[4]],5) if len(names)>=5 else "不足5款")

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
    J=np.array([i for i,k in enumerate(keys) if k.get("source_type")=="jst"
        and code(k.get("style_code") or k.get("source_key"))],dtype=int)
    ids=[code(keys[i].get("style_code") or keys[i].get("source_key")) for i in J]
    for i,v in zip(J,ids):
        if any(contains(keys[i].get(k)) for k in ("style_code","source_key")):
            aliases.add(v)
    options=sorted((aliases|{requested}) & set(ids))
    log("可匹配主款号",options or "无","数据库或索引别名候选",sorted(aliases)[:20])
    if len(options)>1:
        for n,v in enumerate(options,1): print(n,v)
        choice=input("多个主款号包含该编号，请输入对应序号，回车退出：").strip()
        if not choice.isdigit() or not 1<=int(choice)<=len(options): return
        target=options[int(choice)-1]
    elif options: target=options[0]
    log("本次核对主款号",target)
    hit=np.array([i for i,v in enumerate(ids) if v==target],dtype=int)
    log("主索引命中行数",len(hit),"有效款数",len(set(ids)))
    if len(hit):
        log("目标向量范数",np.round(np.linalg.norm(V[J[hit]],axis=1)[:6],4).tolist())
    A,R=S.jst_multi_index()
    aid=[code(v[0]) for v in (R or [])]
    log("多图索引图片数",len(aid),"目标图片数",aid.count(target))
    if not len(hit):
        log("主索引缺款。即使副图存在，当前扫描也无法推荐此款。")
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
