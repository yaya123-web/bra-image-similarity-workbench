#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
给 yingd.tb_jingdian_xinpin（竞店新品）回填「预估上架时间」。

算法（产品负责人给定）：
  锚点来自 wanpan.ads_alert_result_di：
    上架日期 = dt - on_sale_days  （同一 product_id 多天记录取最早，实测基本一致）
  对每个竞店新品 item_id X：
    在锚点表里按 ID 排序，取 X 前后各 2 个最近锚点做线性插值
      est = dateA + (X - idA) / (idB - idA) * (dateB - dateA)
  区间：用参与插值的 4 个锚点日期的离散度自适应，至少 ±3 天，最多 ±14 天
  置信度：
    高 — 两侧锚点 ID 间距小（<= 6 亿，约 1 个月内）
    中 — 间距 6~15 亿
    低 — 间距 > 15 亿 或 落在锚点区间外（外推）

口径说明：锚点是「商品创建/实际上架」口径，不是营销发售/开售口径，
因此不做「发售晚于上架 7-11 天」的回修（那只对发售口径锚点才需要）。

用法：
  python backfill_list_date.py --dry-run     # 只预览，不写库
  python backfill_list_date.py --apply       # 正式回填
"""
import argparse
import statistics
import sys
from datetime import date, timedelta

import pymysql
import yaml

BASE = __file__.rsplit("\\", 1)[0] if "\\" in __file__ else __file__.rsplit("/", 1)[0]
CFG = yaml.safe_load(open(BASE + "/config.yaml", encoding="utf-8"))["mysql"]


def conn():
    return pymysql.connect(
        host=CFG["host"], port=int(CFG.get("port", 3306)),
        user=CFG["user"], password=CFG["password"], charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor, autocommit=False,
    )


def load_anchors(c):
    with c.cursor() as cur:
        cur.execute("""
            SELECT product_id, MIN(DATE_SUB(dt, INTERVAL on_sale_days DAY)) AS list_date
            FROM wanpan.ads_alert_result_di
            WHERE on_sale_days > 0 AND product_id REGEXP '^[0-9]+$'
            GROUP BY product_id
        """)
        rows = cur.fetchall()
    pts = sorted((int(r["product_id"]), r["list_date"]) for r in rows if r["list_date"])
    return pts


def estimate(x: int, pts: list):
    """返回 (est_date, early, late, confidence, anchor_kind)。"""
    ids = [p[0] for p in pts]
    import bisect
    pos = bisect.bisect_left(ids, x)

    # 取前后各 2 个最近锚点（排除完全等于 x 的锚点也无所谓，插值退化为自身值）
    lo = max(0, pos - 2)
    hi = min(len(pts), pos + 2)
    near = pts[lo:hi]
    if not near:
        return None
    if len(near) == 1:
        return (near[0][1], near[0][1] - timedelta(days=7), near[0][1] + timedelta(days=7),
                "低", "real")

    # 找包围 x 的一对锚点；若在区间外则用最边缘两点外推
    left = [p for p in near if p[0] <= x]
    right = [p for p in near if p[0] > x]
    extrapolated = False
    if left and right:
        a, b = left[-1], right[0]
    elif left:
        a, b = left[-2], left[-1] if len(left) >= 2 else (left[0], left[0])
        extrapolated = True
    else:
        a, b = right[0], right[1] if len(right) >= 2 else (right[0], right[0])
        extrapolated = True

    id_a, d_a = a
    id_b, d_b = b
    if id_b == id_a:
        return (d_a, d_a - timedelta(days=7), d_a + timedelta(days=7), "低", "real")

    frac = (x - id_a) / (id_b - id_a)
    est_ord = d_a.toordinal() + frac * (d_b.toordinal() - d_a.toordinal())
    est = date.fromordinal(int(round(est_ord)))

    # 区间：参与锚点日期的离散度，至少 ±3 天，最多 ±14 天
    spread = max(p[1].toordinal() for p in near) - min(p[1].toordinal() for p in near)
    half = min(14, max(3, int(spread * 0.35) + 2))
    early, late = est - timedelta(days=half), est + timedelta(days=half)

    # 置信度：两侧锚点 ID 间距（越小越近、越可信）
    gap = id_b - id_a
    if extrapolated:
        conf = "低"
    elif gap <= 6e8:
        conf = "高"
    elif gap <= 15e8:
        conf = "中"
    else:
        conf = "低"
    return (est, early, late, conf, "real")


def backfill_est_dates(apply: bool = False, only_missing: bool = True):
    """供 Web API 复用：回填上架日，返回结构化统计。

    only_missing=True 时只处理 est_list_date 为空的行（页面按钮用这个，
    避免每次把全表重写一遍；老数据的置信结果保留不动）。
    """
    from collections import Counter
    c = conn()
    anchors = load_anchors(c)
    if not anchors:
        c.close()
        raise RuntimeError("锚点表为空，无法估算上架日")
    with c.cursor() as cur:
        sql = "SELECT id, item_id, item_title FROM yingd.tb_jingdian_xinpin"
        if only_missing:
            sql += " WHERE est_list_date IS NULL"
        sql += " ORDER BY id"
        cur.execute(sql)
        items = cur.fetchall()

    results, samples, skipped = [], [], 0
    for r in items:
        try:
            x = int(str(r["item_id"]).strip())
        except (ValueError, TypeError):
            skipped += 1
            continue
        e = estimate(x, anchors)
        if not e:
            skipped += 1
            continue
        est, early, late, conf, kind = e
        results.append((est, early, late, conf, kind, r["id"]))
        samples.append({"item_id": str(r["item_id"]), "est": str(est), "conf": conf})

    conf_c = Counter(r[3] for r in results)
    applied = 0
    if apply and results:
        with c.cursor() as cur:
            cur.executemany("""
                UPDATE yingd.tb_jingdian_xinpin
                SET est_list_date=%s, est_list_early=%s, est_list_late=%s,
                    est_list_confidence=%s, est_list_anchor=%s
                WHERE id=%s
            """, results)
        c.commit()
        applied = len(results)
    c.close()
    return {
        "anchors": len(anchors), "scanned": len(items),
        "estimated": len(results), "skipped": skipped, "applied": applied,
        "confidence": dict(conf_c), "sample": samples[:3],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="正式写库（默认只预览）")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（测试用）")
    args = ap.parse_args()

    c = conn()
    anchors = load_anchors(c)
    print(f"锚点 {len(anchors)} 个，ID {anchors[0][0]}~{anchors[-1][0]}，"
          f"日期 {min(p[1] for p in anchors)}~{max(p[1] for p in anchors)}")

    with c.cursor() as cur:
        cur.execute("SELECT id, item_id, item_title FROM yingd.tb_jingdian_xinpin ORDER BY id")
        items = cur.fetchall()
    if args.limit:
        items = items[:args.limit]

    results = []
    for r in items:
        raw = r["item_id"]
        try:
            x = int(str(raw).strip())
        except (ValueError, TypeError):
            continue
        e = estimate(x, anchors)
        if not e:
            continue
        est, early, late, conf, kind = e
        results.append((est, early, late, conf, kind, r["id"]))

    # 统计
    from collections import Counter
    conf_c = Counter(r[3] for r in results)
    print(f"待回填 {len(results)} 条；置信度 {dict(conf_c)}")
    print("样例：")
    for r in results[:5]:
        print(f"  id={r[5]} est={r[0]} 区间 {r[1]}~{r[2]} 置信 {r[3]}")

    if args.apply:
        with c.cursor() as cur:
            cur.executemany("""
                UPDATE yingd.tb_jingdian_xinpin
                SET est_list_date=%s, est_list_early=%s, est_list_late=%s,
                    est_list_confidence=%s, est_list_anchor=%s
                WHERE id=%s
            """, results)
        c.commit()
        print(f"已回填 {len(results)} 条到数据库")
    else:
        print("[dry-run] 未写库。加 --apply 正式回填。")
    c.close()


if __name__ == "__main__":
    main()
