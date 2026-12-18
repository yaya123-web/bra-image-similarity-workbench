# -*- coding: utf-8 -*-
"""实验：给「我店」款补算 LBP 纹理，看看 竞店×我店 加纹理融合能不能提升匹配 AUC。"""
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

import build_texture as bt  # noqa: E402
import pymysql  # noqa: E402
import server as S  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

idx = S.load_index()
V = idx["vectors"]
keys = idx["keys"]
tex = idx["texture"]
url2pos = {}
for i, k in enumerate(keys):
    u = (k.get("img_url") or "").strip()
    if u and u not in url2pos:
        url2pos[u] = i

my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, market_img_url a, own_img_url b, verdict
                   FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff') AND market_img_url<>'' AND own_img_url<>''
                     AND pair_key NOT LIKE '%|jst:%'""")
    rows = cur.fetchall()
conn.close()

pairs = []
for r in rows:
    a = (r["a"] or "").strip(); b = (r["b"] or "").strip()
    if a.startswith("//"): a = "https:" + a
    if b.startswith("//"): b = "https:" + b
    ia, ib = url2pos.get(a), url2pos.get(b)
    if ia is None or ib is None:
        continue
    pairs.append((ia, ib, r["verdict"]))
print("own pairs in index:", len(pairs), "(of", len(rows), ")", flush=True)

# 我店图补纹理（index 里 ods 行纹理为 0）
own_positions = sorted({ib for _, ib, _ in pairs})
need = [p for p in own_positions if np.abs(tex[p]).sum() == 0]
print("own images", len(own_positions), "need texture", len(need), flush=True)
hists = {}
def work(p):
    try:
        h = bt.one({"img_url": keys[p]["img_url"]})
        return p, h
    except Exception:
        return p, None
if need:
    with ThreadPoolExecutor(max_workers=16) as ex:
        for n, (p, h) in enumerate(ex.map(work, need), 1):
            if h is not None:
                hists[p] = np.asarray(h, dtype="float32")
            if n % 300 == 0:
                print("  texture", n, "/", len(need), flush=True)
print("texture ok:", len(hists), "/", len(need), flush=True)

ia = np.array([p[0] for p in pairs]); ib = np.array([p[1] for p in pairs])
y = np.array([1 if p[2] == "same" else 0 for p in pairs])
s_clip = (V[ia] * V[ib]).sum(axis=1)

def auc(y, s):
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    pos = y.sum(); neg = len(y) - pos
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))

print("结构分 AUC  %.4f" % auc(y, s_clip), flush=True)

# 纹理分（直方图交集），只对能算出纹理的对有效
th_a = tex[ia].astype("float32"); th_b = tex[ib].astype("float32")
have = np.array([(np.abs(th_a[i]).sum() > 0) and (np.abs(th_b[i]).sum() > 0) for i in range(len(pairs))])
# 用补算的覆盖 b 侧
for i in range(len(pairs)):
    if ib[i] in hists:
        th_b[i] = hists[ib[i]]
have = np.array([(np.abs(th_a[i]).sum() > 0) and (np.abs(th_b[i]).sum() > 0) for i in range(len(pairs))])
print("both texture avail:", int(have.sum()), "/", len(pairs), flush=True)
if have.sum() > 50:
    s_tex = np.minimum(th_a, th_b).sum(axis=1)
    yy = y[have]; cc = s_clip[have]; tt = s_tex[have]
    print("(texture-only AUC on subset %.4f)" % auc(yy, tt))
    for wt in (0.2, 0.3, 0.4, 0.5, 0.6):
        bl = (1 - wt) * cc + wt * tt
        print("blend wc=%.1f wt=%.1f  AUC %.4f" % (1 - wt, wt, auc(yy, bl)))
        # 也看边界附近的召回/误报
