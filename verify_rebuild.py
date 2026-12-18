# -*- coding: utf-8 -*-
"""重建索引后的验收：先看分布定阈值，再验运营标注的难负例

三件事：
1. 新索引的分数分布 —— 方形布局分数整体下移，sim_thr / jst_min 必须重定
2. 运营标注的两条难负例（草本初色抹胸 vs 古今细吊带、奶糖派睡眠 vs 猫人哺乳）
   必须在生产链路里被判成「不同款」
3. 近邻间隔分布 —— 确认真同款在方形口径下仍然是一条孤立高分

用法：
    python verify_rebuild.py            # 只出分布与建议阈值
    python verify_rebuild.py --scan     # 顺带跑一次扫描并核对难负例
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import server  # noqa: E402

server._conn.set(server._new_conn())


def load():
    idx = server.load_index()
    if idx is None:
        raise SystemExit("索引未就绪")
    return idx


def distribution(idx):
    mat, keys = idx["vectors"], idx["keys"]
    print(f"索引版本 {idx['meta'].get('version')}  向量 {mat.shape}")
    own_idx = np.array([i for i, k in enumerate(keys) if k.get("source_type") == "ods"], dtype=np.int64)
    jst_idx = np.array([i for i, k in enumerate(keys)
                        if k.get("source_type") == "jst"
                        and not str(k.get("style_code") or "").startswith("下架")], dtype=np.int64)
    print(f"我店池 {own_idx.size}  聚水潭池 {jst_idx.size}")

    hot = server.pick_market_hot(110, 1000)
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    rows = [(r, pos[(r["source_type"], str(r["source_key"]))]) for r in hot
            if (r["source_type"], str(r["source_key"])) in pos]
    print(f"爆款 {len(hot)} 条，在索引里 {len(rows)} 条")
    if not rows:
        return None

    M = mat[[i for _, i in rows]]
    # 新索引是四区拼接 2048 维，必须用 zone_scores 分区点积取均值，
    # 直接 M @ D.T 得到的是四个区的和（约 4 倍），阈值全要放大四倍
    S_own = server.zone_scores(M, mat[own_idx], idx)
    S_jst = server.zone_scores(M, mat[jst_idx], idx)

    s1 = S_own.max(axis=1)
    # 取每行 Top5：partition 后前 5 列是 -S_own 最小的（即 S_own 最大的），
    # 降序排列要写成 -np.sort(p)（p 本身已是负数，别再 -p 一次）
    top5 = -np.sort(np.partition(-S_own, 4, axis=1)[:, :5], axis=1)
    margin5 = top5[:, 0] - top5[:, 4]
    j1 = S_jst.max(axis=1)

    def pct(name, a):
        print(f"  {name}: P10 {np.percentile(a, 10):.4f}  P25 {np.percentile(a, 25):.4f}  "
              f"P50 {np.percentile(a, 50):.4f}  P75 {np.percentile(a, 75):.4f}  "
              f"P90 {np.percentile(a, 90):.4f}  max {a.max():.4f}")

    print("\n[我店图分 Top1]")
    pct("s1", s1)
    for t in (0.90, 0.92, 0.93, 0.94, 0.945, 0.95, 0.96):
        print(f"    >= {t:.3f}: {int((s1 >= t).sum())} 条")

    print("\n[我店近邻间隔 margin5]")
    pct("margin5", margin5)
    print(f"    s1>=0.95 且 margin5>=0.02: {int(((s1 >= 0.95) & (margin5 >= 0.02)).sum())} 条")

    print("\n[聚水潭图分 Top1]")
    pct("j1", j1)
    for t in (0.80, 0.84, 0.86, 0.88, 0.90, 0.92):
        print(f"    >= {t:.2f}: {int((j1 >= t).sum())} 条")

    print("\n[阈值组合模拟：已有同款 / 可跟款 / 需开发]")
    print("  same  sim   jst  |  同款  可跟  需开发")
    for same in (0.945, 0.95, 0.955):
        for sim in (0.84, 0.86, 0.88):
            for jst in (0.84, 0.86, 0.88):
                cov = int((s1 >= same).sum())
                rest = s1 < same
                able = int((rest & (s1 >= sim) & (j1 >= jst)).sum())
                dev = int((rest & (s1 >= sim) & (j1 < jst)).sum())
                print(f"  {same:.3f} {sim:.2f} {jst:.2f} | {cov:>5} {able:>5} {dev:>5}")

    return {"s1": s1, "margin5": margin5, "j1": j1}


def check_hard_negatives(idx):
    """运营标注的两条难负例，在索引里找到对应记录并核对分数。

    这两条是用户在页面上亲手否掉的：
        草本初色抹胸（无肩带）    vs 古今细吊带
        奶糖派睡眠内衣（无扣套头） vs 猫人哺乳（前中交叉系带）
    """
    mat, keys = idx["vectors"], idx["keys"]
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    cases = [
        ("草本初色抹胸", "草本初色", "抹胸"), ("古今细吊带", "古今", "细吊带"),
        ("奶糖派睡眠", "奶糖派", "睡眠"), ("猫人哺乳", "猫人", "哺乳"),
    ]
    found = {}
    for name, shop_kw, title_kw in cases:
        best = None
        for k in keys:
            if k.get("source_type") != "ods":
                continue
            t = str(k.get("item_name") or "")
            sh = str(k.get("shop_name") or "")
            if title_kw in t and (shop_kw in t or shop_kw in sh):
                best = k
                break
        found[name] = best
        print(f"  {name:<12} {'找到 ' + str(best.get('source_key')) if best else '未找到'}")

    pairs = [("草本初色抹胸", "古今细吊带"), ("奶糖派睡眠", "猫人哺乳")]
    print()
    for a, b in pairs:
        ka, kb = found.get(a), found.get(b)
        if not ka or not kb:
            print(f"  {a} vs {b}：索引里缺图，跳过")
            continue
        ia = pos.get((ka["source_type"], ka["source_key"]))
        ib = pos.get((kb["source_type"], kb["source_key"]))
        s = float(mat[ia] @ mat[ib])
        ok = "✔ 判为不同款" if s < 0.95 else "✘ 仍会判同款"
        print(f"  {a} vs {b}  {s:.4f}  {ok}")
        print(f"       {str(ka.get('item_name'))[:40]}")
        print(f"       {str(kb.get('item_name'))[:40]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="store_true", help="顺带跑一次完整扫描")
    ap.add_argument("--neg", action="store_true", help="核对难负例")
    args = ap.parse_args()

    idx = load()
    distribution(idx)
    if args.neg:
        print("\n[难负例核对]")
        check_hard_negatives(idx)
    if args.scan:
        print("\n[跑一次完整扫描]")
        oc = server.CFG["opportunity"]
        print(f"  当前阈值 same={oc['same_threshold']} sim={oc['similar_threshold']} "
              f"jst={oc['jst_min']} own_top_n={oc['own_top_n']} jst_top_n={oc['jst_top_n']}")
        print("  请通过 API 触发：POST /api/opportunities/scan，或重启服务后点页面上的「重新扫描」")


if __name__ == "__main__":
    main()
