# -*- coding: utf-8 -*-
"""把人工确认过的「真机会点」推进候选池。

来源：review/verdict_20261204.json 里判为 diff 的记录 —— 这些是运营逐条看过、
确认「我店没有、市场在卖」的款，比未核实的可跟款值钱得多。

做法：
    不自动打潜力分（那是主观判断，机器代打会误导），
    只把客观事实预填进 highlight：市场销量、榜单排名、聚水潭可做款。
    differentiation（差异化）留空等运营填 —— 候选池的硬规则要求它非空才能转跟款。

用法：
    .venv\\Scripts\\python.exe push_candidates.py            # 只看会推什么
    .venv\\Scripts\\python.exe push_candidates.py --commit   # 真的写库
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pymysql
import yaml

ROOT = Path(__file__).resolve().parent
VERDICT = ROOT / "review" / "verdict_20261204.json"
RUN_ID = "scan_20261204_144920"


def conn(db="yingd"):
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["mysql"]
    return pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                           user=cfg["user"], password=cfg["password"], database=db,
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor,
                           autocommit=False)


def short_style(code: str) -> str:
    if not code:
        return ""
    return code.split("产品明细")[0] or code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--owner", default="u_local")
    ap.add_argument("--commit", action="store_true")
    args = ap.parse_args()

    v = json.loads(VERDICT.read_text(encoding="utf-8"))
    diff_ids = v["diff"]
    print(f"待推候选：{len(diff_ids)} 条（人工判「不同款」= 真机会点）")

    cn = conn()
    cur = cn.cursor()
    ph = ",".join(["%s"] * len(diff_ids))
    cur.execute(f"""
        SELECT id, market_source_type, market_source_key, market_item_id, market_shop_name,
               market_title, market_img_url, market_price, market_sales, market_rank_no,
               hot_reason, own_best_score, jst_best_style_code, jst_best_score, priority_score
        FROM yingd.selection_opportunities
        WHERE run_id=%s AND id IN ({ph})
        ORDER BY COALESCE(market_sales,0) DESC, COALESCE(market_rank_no,9999) ASC
    """, [RUN_ID] + diff_ids)
    rows = cur.fetchall()
    print(f"取到 {len(rows)} 条\n")

    # 已存在的先查出来，避免重复插
    cur.execute("""SELECT source_type, source_key FROM yingd.selection_candidates
                   WHERE owner_id=%s""", (args.owner,))
    exist = {(r["source_type"], r["source_key"]) for r in cur.fetchall()}

    todo = []
    for r in rows:
        st, sk = r["market_source_type"], str(r["market_source_key"])
        if (st, sk) in exist:
            print(f"  [已在池中] {r['market_title'][:26]}")
            continue

        facts = []
        if r["market_sales"]:
            facts.append(f"市场销量 {r['market_sales']:,}")
        if r["market_rank_no"]:
            facts.append(f"榜单第 {r['market_rank_no']} 名")
        if r["market_price"] is not None:
            facts.append(f"售价 {r['market_price']} 元")
        facts.append(f"与我最像款相似度 {round(float(r['own_best_score'] or 0) * 100, 1)}%（判定为不同款）")
        if r["jst_best_style_code"]:
            facts.append(f"聚水潭可做款 {short_style(r['jst_best_style_code'])}"
                         + (f"（{round(float(r['jst_best_score']) * 100, 1)}%）"
                            if r["jst_best_score"] is not None else ""))
        highlight = " · ".join(facts)[:490]

        todo.append({
            "source_type": st, "source_key": sk,
            "item_id": r["market_item_id"],
            "product_name": r["market_title"],
            "image_url": r["market_img_url"],
            "highlight": highlight,
            "shop": r["market_shop_name"],
            "sales": r["market_sales"], "rank": r["market_rank_no"],
            "jst": short_style(r["jst_best_style_code"]),
        })

    print(f"\n{'=' * 78}")
    for i, t in enumerate(todo, 1):
        print(f"{i:>2}. {t['shop']} | 销 {t['sales'] or '-'} | 榜 {t['rank'] or '-'} | 聚水潭 {t['jst'] or '无'}")
        print(f"    {t['product_name'][:52]}")
        print(f"    亮点预填：{t['highlight'][:88]}…")
    print("=" * 78)

    if not args.commit:
        print("\n这是预览。确认后加 --commit 真正写入。")
        return

    import uuid
    n = 0
    try:
        for t in todo:
            code = str(uuid.uuid4())
            cur.execute("""
                INSERT INTO yingd.selection_candidates
                  (owner_id, candidate_code, source_type, source_key, item_id, product_name,
                   image_url, highlight, differentiation, similarity_type, is_no_return, status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,0,'pending')
            """, (args.owner, code, t["source_type"], t["source_key"], t["item_id"],
                  t["product_name"], t["image_url"], t["highlight"], "不同款"))
            n += 1
        cn.commit()
        print(f"\n已写入 {n} 条候选，全部状态 pending（等运营补差异化 + 打分）")
    except Exception as exc:
        cn.rollback()
        print(f"\n失败已回滚：{exc}")
        raise


if __name__ == "__main__":
    main()
