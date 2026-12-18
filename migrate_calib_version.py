# -*- coding: utf-8 -*-
"""把旧索引版本的校准判定迁移到当前版本（用当前索引重算分数）。

背景：2026-12-09 重建了 DINOv2 索引（dinov2-pm-20261209），
之前 70 条判定都是旧版本 dinov2-pm-20261208，被 summary 排除。
这些 pair_key 都能在当前索引还原两图，所以可以重算分数、升版本，
让历史判定继续参与阈值校准。

用法：
    python migrate_calib_version.py --dry-run     # 预览
    python migrate_calib_version.py --apply       # 执行
"""
from __future__ import annotations
import argparse, sys
sys.path.insert(0, ".")
import yaml, pymysql
import server

cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    idx = server.load_index()
    cur_ver = idx["meta"].get("version")
    V, keys = idx["vectors"], idx["keys"]
    pos = {(k.get("source_type"), str(k.get("source_key"))): n for n, k in enumerate(keys)}

    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT id, pair_key, verdict, score, index_version
                       FROM yingd.selection_calib_pairs
                       WHERE verdict IS NOT NULL AND (index_version IS NULL OR index_version<>%s)""",
                    (cur_ver,))
        rows = cur.fetchall()
    c.close()

    migrate, skip = [], []
    for r in rows:
        try:
            left, right = str(r["pair_key"]).split("|")
            t, k = left.split(":", 1)
            i, j = pos.get((t, str(k))), pos.get(("ods", str(right)))
            if i is None or j is None:
                skip.append((r["pair_key"], "索引找不到"))
                continue
            sc = round(float(V[i] @ V[j]), 4)
            migrate.append((cur_ver, sc, r["id"], r["pair_key"][:36], r["verdict"]))
        except Exception as e:
            skip.append((r["pair_key"], str(e)[:30]))

    print(f"当前版本 {cur_ver}，旧判定 {len(rows)} 条")
    print(f"可迁移 {len(migrate)}，跳过 {len(skip)}")
    for m in migrate[:5]:
        print(f"  {m[4]:<5} 旧分 {m[1]} → 新分 {m[1]}  {m[3]}")
    if skip:
        print("跳过样例:", skip[:3])

    if a.apply and migrate:
        c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                            user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                            cursorclass=pymysql.cursors.DictCursor, autocommit=False)
        with c.cursor() as cur:
            cur.executemany("""UPDATE yingd.selection_calib_pairs
                               SET index_version=%s, score_at_judge=%s, score=%s, updated_at=NOW()
                               WHERE id=%s""",
                            [(v, s, s, rid) for v, s, rid, _, _ in migrate])
        c.commit(); c.close()
        print(f"已迁移 {len(migrate)} 条到 {cur_ver}")
    else:
        print("[dry-run] 未写库")


if __name__ == "__main__":
    main()
