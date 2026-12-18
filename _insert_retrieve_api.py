# -*- coding: utf-8 -*-
"""插入检索式校准接口（幂等）。"""
from pathlib import Path
p = Path("server.py")
s = p.read_text(encoding="utf-8")
if "RETRIEVE_CALIB_MARKER" in s:
    print("已存在"); raise SystemExit(0)

API = r'''

# ============================================================================
# RETRIEVE_CALIB_MARKER  检索式校准：给一个市场款，列出最像的候选，运营点哪个对
# ----------------------------------------------------------------------------
# 运营诉求：问卷式「同款/不同款」太抽象；改成「这5个里哪个是真同款」符合肉眼习惯。
# 反馈直接写入 selection_calib_pairs（选中的 same、其余 diff），喂给经验模型训练。
# ============================================================================
@app.get("/api/calib/retrieve-sources")
def calib_retrieve_sources(user: User = Depends(current_user), limit: int = Query(60, ge=1, le=200)):
    """给出可校准的市场款（有图、在当前索引、未判过优先）。"""
    ensure_calib_table()
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    keys = idx["keys"]
    pm = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    # 从机会点取市场款
    rows_ = private("""SELECT market_source_type st, market_source_key sk, market_title title,
                              market_img_url img, market_shop_name shop
                       FROM yingd.selection_opportunities
                       WHERE run_id=(SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1)
                         AND market_img_url IS NOT NULL
                       GROUP BY market_source_type, market_source_key LIMIT %s""", (limit,))
    judged = {str(r["pair_key"]).split("|")[0] for r in private(
        "SELECT pair_key FROM yingd.selection_calib_pairs WHERE owner_id=%s AND verdict IS NOT NULL",
        (user.owner_id,))}
    out = []
    for r in rows_:
        st, sk = r["st"], str(r["sk"])
        pfx = f"{st}:{sk}"
        if (st, sk) not in pm:
            continue
        out.append({"source_type": st, "source_key": sk, "title": r["title"],
                    "shop": r["shop"],
                    "img_url": enc_img_url(r["img"]) if r["img"] else "",
                    "judged": pfx in judged})
    out.sort(key=lambda x: (x["judged"], x["source_type"]))
    return {"items": out, "total": len(out),
            "note": "未判过的排前面；点一个款看它的最像候选"}


@app.post("/api/calib/retrieve")
def calib_retrieve(body: SearchBody, user: User = Depends(current_user)):
    """给定款 → 返回我店 Top5 + 聚水潭 Top5（带图带分），供运营点选真同款。"""
    idx = load_index()
    if idx is None:
        raise api_error(503, "INDEX_NOT_READY", "索引未就绪")
    keys = idx["keys"]
    pm = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(keys)}
    pos = pm.get((body.query.source_type, str(body.query.source_key)))
    if pos is None:
        raise api_error(409, "NOT_IN_INDEX", "该款不在当前索引")
    V = idx["vectors"]
    q = V[pos]
    sims = (V @ q).astype("float64")   # 与建库同尺度（已 L2 归一化）
    out = {}
    for tag, st in (("own", "ods"), ("jst", "jst")):
        cand = [i for i, k in enumerate(keys) if k.get("source_type") == st and i != pos]
        # 聚水潭分级池：低质图扣分
        if st == "jst":
            try:
                from jst_pool import load_pools
                ji = np.array(cand, dtype=np.int64)
                clear_idx, fb = load_pools(ji, keys)
                if fb is not None:
                    clear_set = set(clear_idx.tolist())
                    low = np.array([p for p in range(len(ji)) if ji[p] not in clear_set], dtype=np.int64)
                    sims[ji[low]] -= 0.02
            except Exception:
                pass
        top = sorted(cand, key=lambda i: -float(sims[i]))[:5]
        out[tag] = [{"source_type": st, "source_key": str(keys[i].get("source_key")),
                     "style_code": keys[i].get("style_code"), "title": keys[i].get("item_name"),
                     "img_url": enc_img_url(keys[i].get("img_url")) if keys[i].get("img_url") else "",
                     "score": round(float(sims[i] + (0.02 if st == "jst" else 0)), 4)}
                    for i in top]
    return {"query": {"source_type": body.query.source_type, "source_key": body.query.source_key},
            "own": out["own"], "jst": out["jst"],
            "note": "点「是同款」写入 same，其余候选自动记 diff，供经验模型学习"}


class RetrieveJudgeBody(Strict):
    query_source_type: str
    query_source_key: str
    picked_source_type: str
    picked_source_key: str
    picked_score: float


@app.post("/api/calib/retrieve-judge")
def calib_retrieve_judge(body: RetrieveJudgeBody, user: User = Depends(current_user)):
    """运营点选「这个对」：选中的写 same，其余 Top5 写 diff（一条反馈变多条训练数据）。"""
    ensure_calib_table()
    idx = load_index()
    ver = (idx or {}).get("meta", {}).get("version")
    pm = {(k.get("source_type"), str(k.get("source_key"))): k for k in (idx or {}).get("keys", [])}
    qk = pm.get((body.query_source_type, str(body.query_source_key)), {})
    picked = pm.get((body.picked_source_type, str(body.picked_source_key)), {})
    pair_key = f"{body.query_source_type}:{body.query_source_key}|{body.picked_source_key}"
    with tx() as c, c.cursor() as cur:
        cur.execute("""INSERT INTO yingd.selection_calib_pairs
                         (owner_id, pair_key, verdict, note, tag, index_version,
                          score_at_judge, score, market_title, own_title, market_img_url, own_img_url,
                          judged_at, updated_at)
                       VALUES (%s,%s,'same',%s,'retrieve',%s,%s,%s,%s,%s,%s,%s,NOW(),NOW())
                       ON DUPLICATE KEY UPDATE verdict='same', tag='retrieve',
                         index_version=VALUES(index_version), score_at_judge=VALUES(score_at_judge),
                         judged_at=NOW(), updated_at=NOW()""",
                    (user.owner_id, pair_key, "检索式校准选中", ver,
                     body.picked_score, body.picked_score,
                     qk.get("item_name"), picked.get("item_name"),
                     qk.get("img_url"), picked.get("img_url")))
    log_action(user, "status", "calib", pair_key, to_value="same(retrieve)")
    return {"ok": True, "pair_key": pair_key}


'''
anchor = '@app.get("/api/calib/pending")'
if anchor not in s:
    raise SystemExit("锚点不存在")
s = s.replace(anchor, API + anchor, 1)
p.write_text(s, encoding="utf-8")
print("检索式校准接口已插入")
