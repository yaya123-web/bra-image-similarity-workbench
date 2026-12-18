# -*- coding: utf-8 -*-
"""按旧批次的市场款重算新索引 Top1 —— 这才是运营在页面上看到的那些行

上一版 verify_pairs 用标题关键词模糊找配对，找出来的并不是真正配在一起的两条
（「猫人粉底液前扣」配到「浪莎粉底液隐形」显然不对）。这里改成：
拿旧批次 selection_opportunities 里的 market_source_key，在新索引下重算我店 Top1。
"""
from __future__ import annotations

import json

import numpy as np

import yaml
import pymysql

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
my = cfg["mysql"]
conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                       password=my["password"], charset="utf8mb4",
                       cursorclass=pymysql.cursors.DictCursor)

mat = np.load("image_index/vectors.npy")
keys = json.load(open("image_index/keys.json", encoding="utf-8"))
meta = json.load(open("image_index/meta.json", encoding="utf-8"))
print(f"索引 {meta.get('version')}  {mat.shape}")

pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
own_idx = np.array([i for i, k in enumerate(keys) if k.get("source_type") == "ods"], dtype=np.int64)

run = "scan_20261206_120605"
with conn.cursor() as cur:
    cur.execute("""SELECT market_source_type t, market_source_key k, market_title mt,
                          own_best_title ot, own_best_score s, covered_by cb, opportunity_type op
                   FROM yingd.selection_opportunities WHERE run_id=%s""", (run,))
    rows = cur.fetchall()

print(f"旧批次 {run}  {len(rows)} 条\n")


def recompute(t, k):
    i = pos.get((t, str(k)))
    if i is None:
        return None
    sims = mat[own_idx] @ mat[i]
    top = -np.sort(np.partition(-sims, 4)[:5])
    return float(top[0]), float(top[4]), int(np.argmax(sims))


# 挑出旧批次里「图分<0.95 却被判已有同款」的（靠标题推上来的那 16 条）
bad = [r for r in rows if r["op"] == "already_covered" and float(r["s"] or 0) < 0.95]
print(f"旧批次里图分<0.95 却判「已有同款」的：{len(bad)} 条（全是标题路径推上来的）")
for r in bad:
    rc = recompute(r["t"], r["k"])
    if rc is None:
        print(f"  {float(r['s']):.4f} → 不在新索引里  {str(r['mt'])[:34]}")
        continue
    s1, s5, bi = rc
    ok = "✔ 现在判不同款" if s1 < 0.95 else "✘ 新索引下仍是同款"
    print(f"  {float(r['s']):.4f} → {s1:.4f}  {ok}")
    print(f"      市: {str(r['mt'])[:44]}")
    print(f"      新Top1: {str(keys[own_idx[bi]].get('item_name'))[:44]}")

# 旧批次判同款且图分>=0.975 的（真同款），新索引下应该保持
good = [r for r in rows if r["op"] == "already_covered" and float(r["s"] or 0) >= 0.975]
print(f"\n旧批次里图分≥0.975 的「既有同款」：{len(good)} 条（应保持同款）")
for r in good:
    rc = recompute(r["t"], r["k"])
    if rc is None:
        continue
    s1, s5, bi = rc
    ok = "✔ 仍是同款" if s1 >= 0.95 else "✘ 掉到线下了"
    print(f"  {float(r['s']):.4f} → {s1:.4f}  {ok}   {str(r['mt'])[:34]}")
