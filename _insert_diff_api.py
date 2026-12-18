# -*- coding: utf-8 -*-
"""一次性脚本：把生意参谋差异池接口插入 server.py（幂等，重复运行不会重复插入）。"""
from pathlib import Path

p = Path("server.py")
s = p.read_text(encoding="utf-8")

if "RANK_DIFF_API_MARKER" in s:
    print("接口已存在，跳过")
    raise SystemExit(0)

API = '''

# ============================================================================
# RANK_DIFF_API_MARKER  生意参谋近7天差异池
# ----------------------------------------------------------------------------
# 为什么需要：生意参谋每期抓的是类目 Top300 快照，商品 item_id 是加密串、
# 每次采集都变（实测同一商品两期 item_id 不同）。如果用 item_id 判断"新增"
# 会得出"整期都是新增"的错结论。所以用标题归一化做商品唯一标识。
# 口径：只保留"上期没有、本期新出现"的；剔除支付买家数 1-6 个的噪音。
# ============================================================================

import re as _re_diff


def norm_title(t) -> str:
    """标题归一化：只留中英文数字，去掉符号/空格/大小写差异。"""
    return _re_diff.sub(r"[^0-9A-Za-z\\u4e00-\\u9fa5]", "", str(t or "")).lower()


@app.post("/api/rank-diff/snapshot")
def rank_diff_snapshot(user: User = Depends(current_user)):
    """把生意参谋最新一期与上期对比，写入差异池（幂等，按 owner+标题+本期日期去重）。"""
    bra = bra_like()
    dates = [d["stat_date"] for d in rows(
        "SELECT DISTINCT stat_date FROM yingd.sc_market_rank ORDER BY stat_date")]
    if len(dates) < 2:
        raise api_error(409, "NOT_ENOUGH_DATES",
                        "生意参谋至少需要两期快照才能算差异（当前 "
                        f"{len(dates)} 期：{[str(d) for d in dates]}）")
    cur_d, prev_d = dates[-1], dates[-2]

    # 只取文胸类目；每期同一标题取支付买家数最大的那条为代表
    def load(date):
        out = {}
        for r in rows(
            """SELECT item_title, shop_name, img_url, item_url, pay_buyers,
                      pay_buyers_raw, rank_no
               FROM yingd.sc_market_rank
               WHERE stat_date=%s AND category_name LIKE %s""", (date, bra)):
            k = norm_title(r["item_title"])
            if not k:
                continue
            old = out.get(k)
            if old is None or int(r["pay_buyers"] or 0) > int(old["pay_buyers"] or 0):
                out[k] = r
        return out

    cur_map, prev_map = load(cur_d), load(prev_d)
    new_keys = set(cur_map) - set(prev_map)
    back_keys = set(prev_map) & set(cur_map)   # 只在两期都有的款里，后续可扩展回流判定

    inserted = skipped = 0
    payloads = []
    for k in new_keys:
        r = cur_map[k]
        pb = int(r["pay_buyers"] or 0)
        # 剔除支付买家数 1-6 的噪音；0 也剔除（没成交不算机会）
        if 1 <= pb <= 6 or pb <= 0:
            skipped += 1
            continue
        payloads.append((
            user.owner_id, k, r["item_title"], r["shop_name"],
            enc_img_url(r.get("img_url")), r.get("item_url"),
            cur_d, prev_d, pb, r.get("pay_buyers_raw"), r.get("rank_no"), "new",
        ))

    if payloads:
        with tx() as c, c.cursor() as cur:
            cur.executemany(
                """INSERT INTO yingd.selection_rank_diff
                   (owner_id, title_key, item_title, shop_name, img_url, item_url,
                    cur_stat_date, prev_stat_date, pay_buyers, pay_buyers_raw, rank_no, diff_kind)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON DUPLICATE KEY UPDATE
                     pay_buyers=VALUES(pay_buyers), pay_buyers_raw=VALUES(pay_buyers_raw),
                     rank_no=VALUES(rank_no), updated_at=NOW()""",
                payloads)
        inserted = len(payloads)

    log_action(user, "snapshot", "rank_diff", str(cur_d),
               detail={"new": len(new_keys), "inserted": inserted, "skipped": skipped})
    return {"ok": True, "cur_date": str(cur_d), "prev_date": str(prev_d),
            "new_found": len(new_keys), "inserted": inserted, "skipped_noise": skipped,
            "note": "剔除支付买家数 1-6 的噪音款；item_id 每期变，用标题归一化识别商品"}


@app.get("/api/rank-diff")
def rank_diff_list(
    user: User = Depends(current_user),
    cur_date: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    status: Optional[str] = None,
    sort: str = "pay_desc",
    page: int = 1,
    page_size: int = 20,
):
    """差异池列表：支持按本期统计日/日期区间/状态筛选。"""
    page, page_size = page_args(page, page_size)
    where, args = ["owner_id=%s"], [user.owner_id]
    if cur_date:
        where.append("cur_stat_date=%s"); args.append(date.fromisoformat(cur_date))
    if date_from:
        where.append("cur_stat_date>=%s"); args.append(date.fromisoformat(date_from))
    if date_to:
        where.append("cur_stat_date<=%s"); args.append(date.fromisoformat(date_to))
    if status:
        where.append("status=%s"); args.append(status)
    w = " AND ".join(where)

    order_map = {
        "pay_desc": "pay_buyers DESC",
        "pay_asc": "pay_buyers ASC",
        "date_desc": "cur_stat_date DESC, pay_buyers DESC",
        "date_asc": "cur_stat_date ASC, pay_buyers DESC",
        "rank_asc": "COALESCE(rank_no,9999) ASC",
    }
    order = order_map.get(sort, order_map["pay_desc"])
    total = scalar(f"SELECT COUNT(*) AS c FROM yingd.selection_rank_diff WHERE {w}", args) or 0
    data = private(
        f"""SELECT * FROM yingd.selection_rank_diff WHERE {w}
            ORDER BY {order} LIMIT %s OFFSET %s""", args + [page_size, (page - 1) * page_size])
    dates = [str(d["d"]) for d in rows(
        """SELECT DISTINCT cur_stat_date AS d FROM yingd.selection_rank_diff
           WHERE owner_id=%s ORDER BY d DESC""", (user.owner_id,))]
    status_counts = {r["status"]: r["c"] for r in rows(
        f"""SELECT status, COUNT(*) AS c FROM yingd.selection_rank_diff
            WHERE {w} GROUP BY status""", args)}
    return {"items": [row_out(r) for r in data], "total": total, "page": page,
            "page_size": page_size, "dates": dates, "status_counts": status_counts}


@app.patch("/api/rank-diff/{did}")
def rank_diff_patch(did: int, body: dict, user: User = Depends(current_user)):
    """标记差异池条目状态（忽略/跟进中/已处理）。"""
    new_status = body.get("status")
    if new_status not in ("new", "ignored", "following", "done"):
        raise api_error(400, "BAD_STATUS", "status 只能是 new/ignored/following/done")
    n = run("""UPDATE yingd.selection_rank_diff SET status=%s WHERE owner_id=%s AND id=%s""",
            (new_status, user.owner_id, did))
    log_action(user, "status", "rank_diff", str(did), to_value=new_status)
    return {"ok": True, "changed": n}


'''

anchor = '@app.get("/api/market/shop-gap")'
if anchor not in s:
    raise SystemExit("找不到插入锚点")
s = s.replace(anchor, API + anchor, 1)
p.write_text(s, encoding="utf-8")
print("差异池接口已插入")
