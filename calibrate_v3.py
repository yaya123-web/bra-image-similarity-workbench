# -*- coding: utf-8 -*-
"""在 v3 索引空间里，用当前同款校准的新判定重新标定阈值。只读，不写库/不比阈值。"""
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import pymysql  # noqa: E402
import server as S  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v3"
import json
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
TEX = np.load(IDX / "texture.npy") if (IDX / "texture.npy").exists() else None
d = np.load(IDX / "jst_multi.npz", allow_pickle=True)
MV = d["vectors"].astype("float32")
MK = [tuple(x) for x in d["keys"].tolist()]
mul_by_style = {}
for i, (st, u) in enumerate(MK):
    mul_by_style.setdefault(str(st), []).append(i)

pos = {}
jst_by_style = {}
for i, k in enumerate(keys):
    pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
    if k.get("source_type") == "jst":
        jst_by_style.setdefault(str(k.get("style_code")), []).append(i)


def tex_sim(a, b):
    if TEX is None:
        return None
    qa, qb = TEX[a].astype("float32"), TEX[b].astype("float32")
    if np.abs(qa).sum() == 0 or np.abs(qb).sum() == 0:
        return None
    return float(np.minimum(qa, qb).sum())


def score(pk):
    left, right = pk.split("|")
    st, sk = left.split(":", 1)
    mi = pos.get((st, str(sk)))
    if mi is None:
        return None
    if right.startswith("jst:"):
        style = right.split(":", 1)[1]
        cands = jst_by_style.get(style)
        if not cands:
            return None
        best = -1.0
        for j in cands:
            clip = float(V[mi] @ V[j])
            ts = tex_sim(mi, j)
            sc = (0.4 * clip + 0.6 * ts) if ts is not None else clip
            best = max(best, sc)
        rows = mul_by_style.get(style)
        if rows:
            best = max(best, float((V[mi] @ MV[rows].T).max()))
        return best
    j = pos.get(("ods", str(right)))
    if j is None:
        return None
    return float(V[mi] @ V[j])


my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3360 if False else my.get("port", 3306))),
                       user=my["user"], password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)
with conn.cursor() as cur:
    cur.execute("""SELECT pair_key, verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IN ('same','diff')""")
    rows = cur.fetchall()
conn.close()

own_s, own_d, jst_s, jst_d = [], [], [], []
miss = 0
for r in rows:
    sc = score(r["pair_key"])
    if sc is None:
        miss += 1
        continue
    if "|jst:" in r["pair_key"]:
        (jst_s if r["verdict"] == "same" else jst_d).append(sc)
    else:
        (own_s if r["verdict"] == "same" else own_d).append(sc)


def rep(name, ss, dd):
    ss, dd = np.array(ss), np.array(dd)
    print(f"== {name}: same {len(ss)} diff {len(dd)}")
    if len(ss) == 0 or len(dd) == 0:
        return
    print("   same p10/med/p90: %.3f / %.3f / %.3f" % (np.percentile(ss, 10), np.median(ss), np.percentile(ss, 90)))
    print("   diff p50/p90/p99: %.3f / %.3f / %.3f" % (np.median(dd), np.percentile(dd, 90), np.percentile(dd, 99)))
    for thr in np.arange(0.40, 0.96, 0.05):
        # recall=同款过线率; fpr=不同款过线率
        print("   thr %.2f: recall %.1f%%  fpr %.1f%%" % (thr, 100 * (ss >= thr).mean(), 100 * (dd >= thr).mean()))


rep("OWN 我店", own_s, own_d)
rep("JST 聚水潭", jst_s, jst_d)
print("missing", miss, "of", len(rows))
