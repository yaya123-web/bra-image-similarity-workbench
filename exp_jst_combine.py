# -*- coding: utf-8 -*-
"""聚水潭匹配：主图 blend / 多图 / 组合方式 的对照实验（只读，不改线上）。"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import build_texture as bt  # noqa: E402
import pymysql  # noqa: E402
import server as S  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v3"
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
TEX = np.load(IDX / "texture.npy")
d = np.load(IDX / "jst_multi.npz", allow_pickle=True)
MV = d["vectors"].astype("float32")
MK = [tuple(x) for x in d["keys"].tolist()]

jst_by_style = {}
for i, k in enumerate(keys):
    if k.get("source_type") == "jst":
        jst_by_style.setdefault(str(k.get("style_code")), []).append(i)
    # also map source keys
pos = {}
for i, k in enumerate(keys):
    pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
m_by_style = {}
for i, (st, u) in enumerate(MK):
    m_by_style.setdefault(str(st), []).append(i)

# 多图纹理直方图（缓存）
cache = BASE / "_jst_multi_v3_tex.npy"
if cache.exists():
    MT = np.load(cache)
else:
    t0 = time.time()
    arr = np.zeros((len(MK), 32), dtype="float32")

    def w(i):
        return i, bt.one({"img_url": MK[i][1]})

    with ThreadPoolExecutor(max_workers=12) as ex:
        for n, (i, h) in enumerate(ex.map(w, range(len(MK))), 1):
            if h is not None:
                arr[i] = np.asarray(h, dtype="float32")
            if n % 200 == 0:
                print("tex", n, "/", len(MK), round(time.time() - t0), "s", flush=True)
    np.save(cache, arr)
    MT = arr
print("multi tex nonzero:", int((np.abs(MT).sum(axis=1) > 0).sum()), "/", len(MK))

my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff') AND pair_key LIKE '%|jst:%'""")
    rows = cur.fetchall()
conn.close()
print("jst pairs:", len(rows))


def tsim(ta, tb):
    if ta is None or tb is None:
        return None
    if np.abs(ta).sum() == 0 or np.abs(tb).sum() == 0:
        return None
    return float(np.minimum(ta, tb).sum())


res = {k: [] for k in ("main_clip", "main_blend", "multi_clip", "multi_blend", "cur_max_rawmulti",
                       "full_blend_max", "w50", "w70main", "w30main")}
y = []
for r in rows:
    pk = r["pair_key"]
    st, sk = pk.split("|")[0].split(":", 1)
    style = pk.split("|", 1)[1].split(":", 1)[1]
    mi = pos.get((st, str(sk)))
    if mi is None:
        continue
    mc = jst_by_style.get(style, [])
    mm = m_by_style.get(style, [])
    if not mc and not mm:
        continue
    y.append(1 if r["verdict"] == "same" else 0)
    vm = V[mi]
    main_clip = main_bl = -1.0
    for j in mc:
        c = float(vm @ V[j])
        main_clip = max(main_clip, c)
        b = 0.4 * c + 0.6 * tsim(TEX[mi], TEX[j]) if tsim(TEX[mi], TEX[j]) is not None else c
        main_bl = max(main_bl, b)
    mul_clip = mul_bl = -1.0
    for j in mm:
        c = float(vm @ MV[j])
        mul_clip = max(mul_clip, c)
        b = 0.4 * c + 0.6 * tsim(TEX[mi], MT[j]) if tsim(TEX[mi], MT[j]) is not None else c
        mul_bl = max(mul_bl, b)
    res["main_clip"].append(main_clip if main_clip > -1 else -1)
    res["main_blend"].append(main_bl if main_bl > -1 else -1)
    res["multi_clip"].append(mul_clip if mul_clip > -1 else -1)
    res["multi_blend"].append(mul_bl if mul_bl > -1 else -1)
    cur = max(main_bl, mul_clip)
    res["cur_max_rawmulti"].append(cur)
    res["full_blend_max"].append(max(main_bl, mul_bl))
    if mul_bl > -1 and main_bl > -1:
        res["w50"].append(0.5 * main_bl + 0.5 * mul_bl)
        res["w70main"].append(0.7 * main_bl + 0.3 * mul_bl)
        res["w30main"].append(0.3 * main_bl + 0.7 * mul_bl)
    else:
        res["w50"].append(cur); res["w70main"].append(cur); res["w30main"].append(cur)

y = np.array(y)
print("usable:", len(y), "same:", int(y.sum()), "diff:", int((1 - y).sum()))
for name, arr in res.items():
    s = np.array(arr)
    print("%-18s AUC %.4f | @0.75 rec %.1f%% fpr %.1f%% | @0.78 rec %.1f%% fpr %.1f%%" % (
        name, roc_auc_score(y, s),
        100 * (s[y == 1] >= 0.75).mean(), 100 * (s[y == 0] >= 0.75).mean(),
        100 * (s[y == 1] >= 0.78).mean(), 100 * (s[y == 0] >= 0.78).mean()))
