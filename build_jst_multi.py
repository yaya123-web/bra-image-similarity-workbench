# -*- coding: utf-8 -*-
"""聚水潭多图索引：给「一个款多张图」算最佳相似分。

为什么需要
----------
竞店一个款只有一张图，聚水潭同一个款常有多张（不同颜色/不同角度）。
只拿聚水潭的第一张去比，颜色不对就掉分，明明是同款也找不到。
所以把这个款的多张图都编码进来，取最高分排序——这是运营 2026-12-14 的要求。

不碰主索引
----------
主索引 image_index_dinov3 仍是「一款一图」，这个脚本只额外产出
image_index_dinov3/jst_multi.npz，键是 (款号, 图片URL)。

用法
----
    python build_jst_multi.py            # 增量构建（已有分块跳过）
    python build_jst_multi.py --limit 20 # 小批量试跑
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, ".")
import build_index as bi            # noqa: E402  复用下载/闸门
import server as S                  # noqa: E402  复用数据库与索引读取
from build_index_dinov3 import DinoV3Encoder  # noqa: E402

BASE = Path(__file__).resolve().parent
OUT = BASE / "image_index_dinov3" / "jst_multi.npz"
MAX_PICS_PER_STYLE = 5


def _db():
    """脚本自己的连接：server.conn() 是请求级的，脚本里拿不到。"""
    import pymysql
    my = S.CFG["mysql"]
    return pymysql.connect(host=my["host"], port=int(my.get("port", 3306)),
                           user=my["user"], password=my["password"],
                           charset="utf8mb4", cursorclass=pymysql.cursors.DictCursor)


def _rows(sql: str, args) -> list[dict]:
    c = _db()
    try:
        with c.cursor() as cur:
            cur.execute(sql, tuple(args))
            return cur.fetchall()
    finally:
        c.close()


def _style_prefix(sc: str) -> str:
    """款号前缀：'GJ2049迪雅特产品明细...' -> 'GJ2049'；短码原样返回。"""
    import re
    m = re.match(r"^([A-Za-z0-9-]+(?:红色|红品)?)", str(sc or ""))
    return m.group(1) if m else str(sc or "")


def collect() -> list[dict]:
    """索引里的聚水潭款 -> 它除主图外的额外图片。

    匹配键（2026-12-16 修）：主索引 style_code 有长码（'GJ2049迪雅特产品明细…'）
    也有短码（'GJ2377'），而 jst_v_sku.i_id 是 SKU 级长串，两者对不上，旧逻辑
    只能撞上 82 个款。改成按款号前缀关联：style_code 前缀 <-> pic URL 里
    ?name= 后面的款号前缀（如 MRZH281）。
    """
    import re
    idx = S.load_index()
    if idx is None:
        raise SystemExit("索引未就绪")
    jst = [k for k in idx["keys"] if k.get("source_type") == "jst"]
    prefix2styles: dict = {}
    main_by_prefix: dict = {}
    for k in jst:
        sc = str(k.get("style_code") or "")
        if not sc:
            continue
        p = _style_prefix(sc)
        if len(p) < 3:
            continue          # 'MR'/'GJ' 这类短前缀会撞上"MR分-016"等噪声
        lst = prefix2styles.setdefault(p, [])
        if sc not in lst:
            lst.append(sc)
        main_by_prefix.setdefault(p, k.get("img_url") or "")
    print(f"索引内聚水潭款 {len(jst)} 个 / 前缀 {len(prefix2styles)} 个", flush=True)

    pics: dict = {}
    for r in _rows("SELECT i_id, pic FROM wanpan.jst_v_sku "
                   "WHERE pic IS NOT NULL AND pic LIKE '%%?name=%%'", ()):
        url = str(r["pic"] or "")
        m = re.search(r"name=([A-Za-z0-9-]+)", url)
        if not m:
            continue
        p = m.group(1)
        variant = _style_prefix(r.get("i_id"))
        if variant.endswith(("红色", "红品")):
            p = variant
        if p not in prefix2styles:
            continue
        lst = pics.setdefault(p, [])
        if url not in lst:
            lst.append(url)

    # 2026-12-22: item_json 回退图（SKU 的 item_json.pic / 商品的 skus[].pic）
    # 并入多图索引。只按 ?name= 前缀挂到已在主索引里的款，source_key 语义不动。
    fb_added = 0
    try:
        import jst_fallback_collect as jfc
        fb_by_prefix, fb_stats = jfc.collect_fallback_urls()
        for p, recs in fb_by_prefix.items():
            if p not in prefix2styles:
                continue
            lst = pics.setdefault(p, [])
            for rec in recs:
                u = rec["img_url"]
                if u not in lst:
                    lst.append(u)
                    fb_added += 1
        print(f"其中 item_json 回退图 {fb_added} 张（候选 {fb_stats['urls']} 张 / {fb_stats['mall_rows']} 商品行）", flush=True)
    except Exception as e:
        print(f"[warn] item_json 回退图采集失败（不影响原有 SKU 图）: {e}", flush=True)

    out = []
    n_style = 0
    for p, urls in pics.items():
        # 2026-12-22: 去掉 len(urls)<2 的短路。只有一个回退图、且它不等于主图时，
        # 也可以作为额外颜色/角度图参与多图最高分，不该被跳过。
        main = main_by_prefix.get(p) or ""
        extra = [u for u in urls if u != main][: MAX_PICS_PER_STYLE - 1]
        if not extra:
            continue
        n_style += 1
        for sc in prefix2styles.get(p) or []:
            for u in extra:
                out.append({"style_code": sc, "img_url": u})
    # 记录一次，便于脚本内/手工排查时直接读到并入了几张回退图
    collect.last_fallback_added = fb_added
    print(f"需要补编码的额外图片 {len(out)} 张（涉及 {n_style} 个多图款）", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ckpt", default="", help="微调权重（finetuned_*_best.pt）；不传=原模型")
    ap.add_argument("--force", action="store_true", help="忽略已有 jst_multi.npz，全量重编（换模型时必用）")
    ap.add_argument("--out", default=str(BASE / "image_index_dinov3" / "jst_multi.npz"), help="输出路径；切新索引时指向新索引目录，别覆盖正在用的")
    args = ap.parse_args()

    items = collect()
    if args.limit:
        items = items[: args.limit]

    # 断点续传：已有的键跳过
    done: set[tuple[str, str]] = set()
    old_v, old_k = [], []
    OUT = Path(args.out)          # 局部覆盖全局，避免写到正在用的旧索引
    if OUT.exists() and not args.force:
        try:
            d = np.load(OUT, allow_pickle=True)
            old_v = [d["vectors"]]
            for row in d["keys"].tolist():
                old_k.append(tuple(row))
                done.add(tuple(row))
            print(f"已有 {len(old_k)} 条，续跑", flush=True)
        except Exception:
            old_v, old_k, done = [], [], set()

    pending = [it for it in items if (it["style_code"], it["img_url"]) not in done]
    print(f"待编码 {len(pending)} 张", flush=True)
    if not pending:
        print("没有新图需要编码")
        return

    enc = DinoV3Encoder("cpu", args.threads)
    if args.ckpt:
        # 2026-12-15：微调后重编码，多图向量也必须用同一个微调模型，否则与主索引不同空间
        import torch
        ck = torch.load(args.ckpt, map_location="cpu")
        state = ck.get("state", ck) if isinstance(ck, dict) else ck
        # transformers 4.56（云端训练）key 是 layer.X.*；5.x 本地是 model.layer.X.*，做前缀映射
        ms = enc.model.state_dict()
        if state and not any(k.startswith("model.layer.") for k in list(state)[:50]):
            state = {(("model." + k) if k.startswith("layer.") else k): v for k, v in state.items()}
        miss = enc.model.load_state_dict(state, strict=False)
        print(f"已载入微调权重 {args.ckpt}（missing={len(miss[0])} unexpected={len(miss[1])}）", flush=True)
    vecs, keys = list(old_v), list(old_k)
    buf_v, buf_k = [], []
    t0 = time.time()
    ok = fail = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(bi.fetch_and_gate, it): it for it in pending}
        imgs, metas = [], []

        def flush() -> None:
            nonlocal imgs, metas
            if not imgs:
                return
            arr = enc.encode(imgs)
            buf_v.append(arr)
            buf_k.extend(metas)
            imgs, metas = [], []

        for n, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            try:
                data, _dig, _size, _why = fut.result()
            except Exception:
                data = None
            if data is None:
                fail += 1
            else:
                try:
                    imgs.append(Image.open(__import__("io").BytesIO(data)).convert("RGB"))
                    metas.append((it["style_code"], it["img_url"]))
                    ok += 1
                except Exception:
                    fail += 1
            if len(imgs) >= args.batch:
                flush()
            if n % 40 == 0:
                el = time.time() - t0
                print(f"  {n}/{len(pending)}  ok={ok} fail={fail}  "
                      f"{el/max(1,n):.2f}s/张", flush=True)
        flush()

    if buf_v:
        vecs.append(np.vstack(buf_v).astype("float32"))
    keys_all = keys + buf_k
    if not vecs:
        print("没有任何可用图片")
        return
    V = np.vstack(vecs).astype("float32")
    np.savez_compressed(OUT, vectors=V, keys=np.array([list(k) for k in keys_all], dtype=object))
    print(f"完成：{V.shape[0]} 条 × {V.shape[1]} 维 -> {OUT}")
    print(f"耗时 {(time.time()-t0)/60:.1f} 分钟，失败 {fail} 张")


if __name__ == "__main__":
    main()
