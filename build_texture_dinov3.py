# -*- coding: utf-8 -*-
"""给 D3 索引补纹理表：只算「市场款 + 聚水潭款」。

为什么只算这两类
----------------
运营 2026-12-14：聚水潭可做款（③）要跟市场款（①）比相似度，现在整图压成一个
向量，肩带/蕾丝这类局部细节被平均掉了，想加一层「纹理」信号。
代码里本来就有 LBP 纹理融合通路（server.blend_scores + tex_hist_scores），
但 D3 索引没有 texture.npy。为了不改动「我店匹配」这条线，**只给市场款和
聚水潭款算**，其余位置留零（零向量 = 没算过，blend 时会退回纯结构分）。

输出与 keys.json 同序：image_index_dinov3/texture.npy  (n, 32) float32

用法
----
    python build_texture_dinov3.py --workers 16
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import build_texture as bt

BASE = Path(__file__).resolve().parent
INDEX_DIR = BASE / "image_index_dinov3"
TEXTURE = INDEX_DIR / "texture.npy"
META = INDEX_DIR / "texture.meta.json"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    keys = json.loads((INDEX_DIR / "keys.json").read_text(encoding="utf-8"))
    n = len(keys)
    targets = [i for i, k in enumerate(keys)
               if k.get("source_type") in ("rank", "search", "comp", "jst")
               and k.get("img_url")]
    if args.limit:
        targets = targets[: args.limit]
    print(f"索引 {n} 条，本次要算纹理 {len(targets)} 条（市场款+聚水潭）", flush=True)

    out = np.zeros((n, bt.LBP_BINS), dtype="float32")
    done = 0
    ok = fail = 0
    t0 = time.time()

    def work(i: int):
        try:
            return i, bt.one(keys[i])
        except Exception:
            return i, None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(work, i) for i in targets]
        for fut in as_completed(futs):
            i, h = fut.result()
            done += 1
            if h is None:
                fail += 1
            else:
                out[i] = h
                ok += 1
            if done % 500 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(targets)}  ok={ok} fail={fail}  {el/done:.2f}s/张", flush=True)

    np.save(TEXTURE, out)
    META.write_text(json.dumps({
        "kind": "lbp-uniform-32",
        "scope": ["rank", "search", "comp", "jst"],
        "computed": int(ok), "failed": int(fail), "total": n,
    }, ensure_ascii=False), encoding="utf-8")
    print(f"完成：texture.npy {out.shape} 成功 {ok} 失败 {fail} 耗时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
