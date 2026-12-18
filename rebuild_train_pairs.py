# -*- coding: utf-8 -*-
"""从当前同款校准判定重建训练集 pairs_v3.csv（只用现在这轮的判定，不碰旧数据）。

用法：python rebuild_train_pairs.py
输出：pairs_v3.csv（a,b,label）+ 控制台统计。
"""
import csv
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import pymysql  # noqa: E402
import server as S  # noqa: E402


def main() -> None:
    my = S.CFG["mysql"]
    conn = pymysql.connect(host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
                           password=my["password"], charset="utf8mb4",
                           cursorclass=pymysql.cursors.DictCursor)
    with conn.cursor() as cur:
        cur.execute("""SELECT pair_key, market_img_url a, own_img_url b, verdict, index_version
                       FROM yingd.selection_calib_pairs
                       WHERE verdict IN ('same','diff')
                         AND market_img_url IS NOT NULL AND market_img_url <> ''
                         AND own_img_url IS NOT NULL AND own_img_url <> ''""")
        rows = cur.fetchall()
    conn.close()

    seen = set()
    out = []
    for r in rows:
        a = (r["a"] or "").strip()
        b = (r["b"] or "").strip()
        if not a or not b:
            continue
        if a.startswith("//"):
            a = "https:" + a
        if b.startswith("//"):
            b = "https:" + b
        k = (a, b)
        if k in seen:
            continue
        seen.add(k)
        out.append((a, b, r["verdict"]))

    dst = BASE / "pairs_v3.csv"
    with open(dst, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["a", "b", "label"])
        w.writerows(out)
    cnt = Counter(x[2] for x in out)
    print(f"pairs_v3.csv: {len(out)} 对 | same {cnt.get('same', 0)} | diff {cnt.get('diff', 0)}")


if __name__ == "__main__":
    main()
