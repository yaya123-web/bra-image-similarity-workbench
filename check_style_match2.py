# -*- coding: utf-8 -*-
"""对照两边的 MR / LS 款号格式，找出为什么 0.8% 命中。"""
import sys

sys.path.insert(0, '.')
import server  # noqa: E402

server._conn.set(server._new_conn())
rows, clean = server.rows, server.clean_style_code

print("--- JST 清洗后 MR 款号（前 25）---")
j = rows("""SELECT DISTINCT i_id FROM wanpan.jst_dwd_mall_item
            WHERE remark LIKE %s AND i_id LIKE %s LIMIT 300""", ("%文胸%", "MR%"))
for m in list(dict.fromkeys(clean(r["i_id"]) for r in j))[:25]:
    print("   ", m, "  <=  ", j[0]["i_id"][:6])

print("\n--- ODS c_outer_id MR 开头（前 25）---")
for r in rows("""SELECT DISTINCT c_outer_id FROM bi_tmp.ods_bi_product_full_di
                 WHERE c_outer_id LIKE %s LIMIT 25""", ("MR%",)):
    print("   ", r["c_outer_id"])

print("\n--- ODS c_outer_id MR 开头，长度分布 ---")
from collections import Counter
ls = Counter(len(str(r["c_outer_id"])) for r in rows(
    """SELECT DISTINCT c_outer_id FROM bi_tmp.ods_bi_product_full_di
       WHERE c_outer_id LIKE %s""", ("MR%",)))
print("   ", dict(sorted(ls.items())))

print("\n--- JST 清洗后款号，长度分布 ---")
allj = rows("""SELECT DISTINCT i_id FROM wanpan.jst_dwd_mall_item
               WHERE remark LIKE %s AND i_id NOT LIKE %s""", ("%文胸%", "下架%"))
ls2 = Counter(len(clean(r["i_id"])) for r in allj)
print("   ", dict(sorted(ls2.items())))
