# -*- coding: utf-8 -*-
"""一次性脚本：插入 /api/calib/pending 接口（幂等）。"""
from pathlib import Path
p = Path("server.py")
s = p.read_text(encoding="utf-8")
if "PENDING_CALIB_MARKER" in s:
    print("已存在，跳过")
    raise SystemExit(0)

API = '''

# ============================================================================
# PENDING_CALIB_MARKER  待判定样本批量校准（109条有图未判定的老样本）
# ----------------------------------------------------------------------------
# 为什么单独做：/api/calib/batch 是从机会点实时抽新样本，而这 109 条是历史上
# 已经存了「市场图+我店图+相似分」但没人工判定的样本。它们分数覆盖 0.79-0.99，
# 正是定阈值最需要的边界区。判完立刻能用于 summary 重定阈值（已验证109条都能
# 在当前索引还原两图）。
# ============================================================================
@app.get("/api/calib/pending")
def calib_pending(
    user: User = Depends(current_user),
    only_unjudged: bool = True,
    limit: int = Query(200, ge=1, le=500),
):
    ensure_calib_table()
    where = ["owner_id=%s", "market_img_url IS NOT NULL", "own_img_url IS NOT NULL"]
    args = [user.owner_id]
    if only_unjudged:
        where.append("verdict IS NULL")
    w = " AND ".join(where)
    data = private(
        f"""SELECT id, pair_key, market_title, own_title, market_shop_name,
                   market_img_url, own_img_url, score, verdict, index_version, tag,
                   judged_at
            FROM yingd.selection_calib_pairs
            WHERE {w}
            ORDER BY score DESC LIMIT %s""", args + [limit])
    out = []
    for r in data:
        x = row_out(r)
        # 图片 URL 统一编码（聚水潭/中文 query）
        for k in ("market_img_url", "own_img_url"):
            if x.get(k):
                x[k] = enc_img_url(x[k])
        out.append(x)
    judged_n = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NOT NULL AND market_img_url IS NOT NULL""",
        (user.owner_id,)) or 0
    pending_n = scalar(
        """SELECT COUNT(*) AS c FROM yingd.selection_calib_pairs
           WHERE owner_id=%s AND verdict IS NULL AND market_img_url IS NOT NULL""",
        (user.owner_id,)) or 0
    return {"items": out, "total": len(out), "judged": judged_n, "pending": pending_n,
            "note": "按分数降序；判定后自动进入 summary 重定阈值"}


'''
anchor = '@app.post("/api/calib/judge")'
if anchor not in s:
    raise SystemExit("找不到锚点")
s = s.replace(anchor, API + anchor, 1)
p.write_text(s, encoding="utf-8")
print("插入成功")
