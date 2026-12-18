# -*- coding: utf-8 -*-
"""在新索引上直接核对运营否掉的那几对，以及它们在真实数据里的对应记录

两种验法：
  甲 运营给的 10 张标注图 —— 已在 calib_square10.py 跑过（方形四区 5/5 全对）
  乙 线上真实批次里被误判的那几对 —— 本脚本负责，因为它们才是运营在页面上看到的

乙的候选（来自旧批次 blend/title 判定，运营明确否掉）：
    草本初色少女内衣纯棉抗菌…  ↔ 猫人少女内衣纯棉抗菌…      （旧 blend 0.9055）
    都市丽人睡眠专用内衣…      ↔ 猫人孕妇内衣…               （旧 blend 0.9168）
    哺乳内衣产后喂奶专用睡觉可穿… ↔ 猫人哺乳内衣…            （旧 blend 0.9106）
    猫人粉底液内衣…  ↔ 浪莎粉底液内衣…                       （真同款对照，标题逐字一致）
    猫人本命年内衣…  ↔ 欧迪芬本命年内衣…                     （真同款换标对照）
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


def find(kw, source_types=("comp", "rank", "search", "ods"), prefer_shop=None):
    """按标题关键词找一条索引记录"""
    hits = []
    for i, k in enumerate(keys):
        if k.get("source_type") not in source_types:
            continue
        t = str(k.get("item_name") or "")
        if all(w in t for w in kw):
            hits.append((i, k))
    if not hits:
        return None
    if prefer_shop:
        for i, k in hits:
            if prefer_shop in str(k.get("shop_name") or ""):
                return (i, k)
    return hits[0]


CASES = [
    ("草本初色少女内衣", ["草本初色", "少女"], "猫人少女内衣", ["猫人", "少女"], "不同款"),
    ("都市丽人睡眠内衣", ["都市丽人", "睡眠"], "猫人孕妇内衣", ["猫人", "孕妇"], "不同款"),
    ("哺乳背心睡觉可穿", ["哺乳", "睡觉"], "猫人哺乳内衣", ["猫人", "哺乳"], "不同款"),
    ("猫人粉底液内衣", ["猫人", "粉底液"], "浪莎粉底液内衣", ["浪莎", "粉底液"], "同款对照"),
    ("猫人本命年内衣", ["猫人", "本命年"], "欧迪芬本命年内衣", ["欧迪芬", "本命年"], "同款对照"),
    ("猫人前开扣妈妈内衣", ["猫人", "前开扣", "妈妈"], "猫人前开扣妈妈内衣", ["猫人", "前开扣", "妈妈"], "同款对照"),
]

print(f"\n{'判定':<10}{'分数':>8}  市场款 / 我店款")
for la, kwa, lb, kwb, truth in CASES:
    a = find(kwa)
    b = find(kwb, source_types=("ods",))
    if a is None or b is None:
        print(f"{truth:<10}{'—':>8}  {la} 或 {lb} 没找到"
              f"（{la}={'有' if a else '无'} / {lb}={'有' if b else '无'}）")
        continue
    s = float(mat[a[0]] @ mat[b[0]])
    flag = ""
    if truth == "不同款":
        flag = "✔ 已压到 0.95 线下" if s < 0.95 else "✘ 仍会判同款"
    else:
        flag = "✔ 仍是同款" if s >= 0.95 else "✘ 被误杀"
    print(f"{truth:<10}{s:>8.4f}  {str(a[1].get('item_name'))[:30]} | {str(b[1].get('item_name'))[:30]}")
    print(f"{'':<10}{flag:>8}")
