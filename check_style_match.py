# -*- coding: utf-8 -*-
"""验证：聚水潭 i_id 清洗成款号后，能不能和我店 ODS 的商家编码 c_outer_id 对上。

三种口径都跑一遍，看命中率：
  A. 原样精确匹配（i_id == c_outer_id）        —— 已知极低
  B. 清洗后精确匹配（clean(i_id) == c_outer_id）
  C. 清洗后 + 大写去分隔符匹配
另外看 c_outer_id 的前缀分布，判断两套编码是不是同一个体系。
"""
import sys
from collections import Counter

sys.path.insert(0, '.')
import server  # noqa: E402

# server.py 的连接挂在 contextvars 上（靠请求中间件 set），脚本里手动挂一条
server._conn.set(server._new_conn())
rows, clean_style_code = server.rows, server.clean_style_code

SEP = set(" -_()（）/\\.")


def norm(s: str) -> str:
    """统一成只留字母数字并大写，用来判断'编码本体'是否相同。"""
    return "".join(ch for ch in str(s or "").upper() if ch.isalnum())


def main():
    # ---------- 聚水潭在售款 ----------
    jst = rows(
        """SELECT i_id, name FROM wanpan.jst_dwd_mall_item
           WHERE remark LIKE %s AND i_id NOT LIKE %s""",
        ("%文胸%", "下架%"),
    )
    jst_seen = {}
    for r in jst:
        c = clean_style_code(r["i_id"])
        if c and c not in jst_seen:
            jst_seen[c] = r["name"]
    print(f"[JST] 原始 i_id 行数 {len(jst)}，清洗后款号 {len(jst_seen)}")

    # ---------- 我店 ODS 商家编码 ----------
    ods = rows(
        """SELECT DISTINCT c_outer_id FROM bi_tmp.ods_bi_product_full_di
           WHERE c_outer_id IS NOT NULL AND c_outer_id <> ''"""
    )
    ods_codes = {str(r["c_outer_id"]).strip() for r in ods}
    print(f"[ODS] c_outer_id 去重 {len(ods_codes)} 个")

    # ---------- A 原样 ----------
    jst_raw = {str(r["i_id"]).strip() for r in jst}
    a = jst_raw & ods_codes
    print(f"\nA 原样精确：{len(a)} 个 {sorted(a)[:5]}")

    # ---------- B 清洗后精确 ----------
    b = set(jst_seen) & ods_codes
    print(f"B 清洗后精确：{len(b)} 个 {sorted(b)[:10]}")

    # ---------- C 规范化后 ----------
    ods_norm = {}
    for c in ods_codes:
        ods_norm.setdefault(norm(c), c)
    c_hit = {}
    for c in jst_seen:
        n = norm(c)
        if n in ods_norm:
            c_hit[c] = ods_norm[n]
    print(f"C 规范化后：{len(c_hit)} 个")
    for k, v in list(c_hit.items())[:10]:
        print(f"    {k}  <->  {v}")

    # ---------- 前缀分布：两套编码是不是同一体系 ----------
    def pref(s: str) -> str:
        s = norm(s)
        return s[:2] if len(s) >= 2 else s

    jp = Counter(pref(k) for k in jst_seen)
    op = Counter(pref(k) for k in ods_codes)
    print("\n[JST 清洗后款号前缀 Top10]", jp.most_common(10))
    print("[ODS c_outer_id 前缀 Top10]", op.most_common(10))
    common = set(jp) & set(op)
    print(f"[共同前缀] {sorted(common)[:20]}")
    print(f"[JST 前缀数] {len(jp)}  [ODS 前缀数] {len(op)}  [交集] {len(common)}")

    # ---------- 交叉覆盖率 ----------
    print(f"\nJST 款号被 ODS 覆盖：{len(b)}/{len(jst_seen)} = "
          f"{len(b) / max(1, len(jst_seen)) * 100:.1f}%")


if __name__ == "__main__":
    main()
