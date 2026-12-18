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
MAX_PICS_PER_STYLE = 3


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


def collect() -> list[dict]:
    """索引里的聚水潭款 -> 它除主图外的额外图片。

    主图已经在主索引里，这里只补没编过的，避免重复计算。
    """
    idx = S.load_index()
    if idx is None:
        raise SystemExit("索引未就绪")
    jst = [k for k in idx["keys"] if k.get("source_type") == "jst"]
    by_style = {str(k.get("style_code")): k.get("img_url") for k in jst if k.get("style_code")}
    print(f"索引内聚水潭款 {len(by_style)} 个", flush=True)

    pics: dict[str, list[str]] = {}
    styles = list(by_style)
    for i in range(0, len(styles), 500):
        chunk = styles[i:i + 500]
        ph = ",".join(["%s"] * len(chunk))
        for r in _rows(
            f"""SELECT i_id, pic, COUNT(*) OVER (PARTITION BY i_id) c
                FROM (
                  SELECT i_id, pic, ROW_NUMBER() OVER (PARTITION BY i_id, pic ORDER BY sku_id) rn
                  FROM wanpan.jst_v_sku
                  WHERE i_id IN ({ph}) AND pic IS NOT NULL AND pic <> ''
                ) t WHERE rn = 1""", chunk):
            pics.setdefault(str(r["i_id"]), []).append(r["pic"])

    out = []
    for style, urls in pics.items():
        if len(urls) < 2:
            continue
        main = str(by_style.get(style) or "")
        extra = [u for u in urls if u and u != main][: MAX_PICS_PER_STYLE - 1]
        for u in extra:
            out.append({"style_code": style, "img_url": u})
    print(f"需要补编码的额外图片 {len(out)} 张（涉及 "
          f"{len({o['style_code'] for o in out})} 个款）", flush=True)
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
