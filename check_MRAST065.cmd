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
target="MRAST065"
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
            for r in records[:20]:
                kind="精确" if r["i_id"]==target else ("停售" if r["i_id"].startswith("下架") else "含款号")
                log(kind,"记录数",r["n"],"不同主图",r["pics"],"符合品类且有图",r["eligible"])
            cur.execute("SELECT COUNT(DISTINCT NULLIF(pic,'')) AS n FROM wanpan.jst_v_sku WHERE i_id=%s",(target,))
            log("精确款号 SKU 图片数",cur.fetchone()["n"])
    finally:
        c.close()

def code(raw):
    raw=str(raw or "").strip()
    if raw.startswith("下架"): return ""
    return S.clean_style_code(raw)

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
    value=input("输入图一竞店商品ID或淘宝商品网址，直接回车可跳过排名：").strip()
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
