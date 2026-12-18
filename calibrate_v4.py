# -*- coding: utf-8 -*-
"""在 v4 索引空间里，用当前全部同款校准判定重标阈值（只读）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pymysql
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import server as S  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v4"
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
C = np.load(IDX / "color.npy")

pos, jbs = {}, {}
for i, k in enumerate(keys):
    pos.setdefault((k.get("source_type"), str(k.get("source_key"))), i)
    if k.get("source_type") == "jst":
        jbs.setdefault(str(k.get("style_code")), []).append(i)


def score(pk):
    left, right = pk.split("|")
    st, sk = left.split(":", 1)
    mi = pos.get((st, str(sk)))
    if mi is None:
        return None
    if right.startswith("jst:"):
        cands = jbs.get(right.split(":", 1)[1])
        if not cands:
            return None
        best = -1.0
        cm = C[mi]
        cm_ok = np.abs(cm).sum() > 0
        for j in cands:
            dot = float(V[mi] @ V[j])
            if cm_ok and np.abs(C[j]).sum() > 0:
                dot = 0.9 * dot + 0.1 * float(cm @ C[j])
            best = max(best, dot)
        return best
    j = pos.get(("ods", str(right)))
    if j is None:
        return None
    return float(V[mi] @ V[j])


my = S.CFG["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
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


def rep(name, ss, dd, grid):
    ss, dd = np.array(ss), np.array(dd)
    print(f"== {name}: same {len(ss)} diff {len(dd)} AUC {roc_auc_score(np.r_[np.ones(len(ss)), np.zeros(len(dd))], np.r_[ss, dd]):.4f}")
    for t in grid:
        print("  %.2f recall %.1f%% fpr %.1f%%" % (t, 100 * (ss >= t).mean(), 100 * (dd >= t).mean()))


rep("OWN", own_s, own_d, [0.72, 0.74, 0.75, 0.76, 0.77, 0.78, 0.79, 0.80, 0.82])
rep("JST", jst_s, jst_d, [0.58, 0.60, 0.62, 0.63, 0.64, 0.65, 0.66, 0.67, 0.68, 0.70, 0.72])
print("missing", miss, "of", len(rows))
