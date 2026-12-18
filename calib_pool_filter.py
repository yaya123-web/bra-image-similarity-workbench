# -*- coding: utf-8 -*-
"""小样本测试：限定候选池能否提升聚水潭 Top1 区分度。

对比两个候选池：
  A 全部 jst 候选（1647 条，混着大量 GJ 小图）
  B 仅 MR 清晰款（style_code 以 MR 开头 + 图片 >=400px，约 834 条）

指标：每条市场款的 Top1-Top2 分差（越大越能分清哪个候选最像）、Top1 均分。
不改模型、不改阈值——只换候选池。若 B 明显优于 A，就把默认比对池限定到清晰款。
"""
from __future__ import annotations
import sys, json, io, os, time, urllib.parse, urllib.request
sys.path.insert(0, ".")
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

CACHE = "calibration/pool_filter_cache"
os.makedirs(CACHE, exist_ok=True)


def img_size(url):
    key = str(abs(hash(str(url)))) + ".jpg"
    p = os.path.join(CACHE, key)
    if os.path.exists(p):
        try:
            return Image.open(p).size
        except Exception:
            pass
    try:
        u = urllib.parse.quote(str(url).strip(), safe=":/?&=%#+@!$'()*,;~")
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as r:
            data = r.read()
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.save(p, quality=85)
        return im.size
    except Exception:
        return (0, 0)


def main():
    idx_json = json.load(open("image_index/keys.json", encoding="utf-8"))
    V = np.load("image_index/vectors.npy").astype("float32")
    pos = {(k.get("source_type"), str(k.get("source_key"))): i for i, k in enumerate(idx_json)}

    jst_idx = [i for i, k in enumerate(idx_json) if k.get("source_type") == "jst" and k.get("img_url")]
    mr_idx = [i for i in jst_idx if str(idx_json[i].get("style_code") or "").startswith("MR")]
    print(f"全部jst候选 {len(jst_idx)}，MR候选 {len(mr_idx)}")

    # 测 MR 候选的分辨率，筛 >=400px
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        sizes = list(ex.map(lambda i: img_size(idx_json[i]["img_url"]), mr_idx))
    clear_idx = [i for i, s in zip(mr_idx, sizes) if max(s) >= 400]
    print(f"MR且>=400px 清晰候选 {len(clear_idx)}（测分辨率 {time.time()-t0:.0f}s）")

    # 取市场款（最新批次，有市场图且在索引里）
    import yaml, pymysql
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_source_type, market_source_key, market_title
                       FROM yingd.selection_opportunities
                       WHERE run_id=(SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1)
                         AND market_img_url IS NOT NULL LIMIT 60""")
        mkt = cur.fetchall()
    c.close()

    queries = []
    for r in mkt:
        i = pos.get((r["market_source_type"], str(r["market_source_key"])))
        if i is not None:
            queries.append((i, r["market_title"]))
    print(f"可用市场款 query {len(queries)}")

    def eval_pool(cand_idx, label):
        gaps, t1s, t1t5 = [], [], []
        ci = np.array(cand_idx, dtype=np.int64)
        CD = V[ci]
        for qi, _ in queries:
            s = V[qi] @ CD.T
            top = np.sort(s)[::-1][:5]
            if len(top) < 2:
                continue
            gaps.append(float(top[0] - top[1]))
            t1s.append(float(top[0]))
            t1t5.append(float(top[0] - top[-1]))
        print(f"{label}: Top1均分={np.mean(t1s):.4f} Top1-Top2差中位={np.median(gaps):.4f} "
              f"差<0.01占比={np.mean([g<0.01 for g in gaps]):.2f} "
              f"Top1-Top5差中位={np.median(t1t5):.4f} (n={len(gaps)})")
        return {"label": label, "top1_mean": round(float(np.mean(t1s)), 4),
                "gap12_median": round(float(np.median(gaps)), 4),
                "gap12_lt001": round(float(np.mean([g < 0.01 for g in gaps])), 3),
                "gap15_median": round(float(np.median(t1t5)), 4)}

    a = eval_pool(jst_idx, "A 全部jst候选")
    b = eval_pool(clear_idx, "B MR清晰款候选")
    json.dump({"n_queries": len(queries), "results": [a, b]},
              open("calibration/pool_filter.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("已写 calibration/pool_filter.json")


if __name__ == "__main__":
    main()
