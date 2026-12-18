# -*- coding: utf-8 -*-
"""验证：聚水潭小图放大能否提升相似度区分度。

问题：聚水潭图 73% 是 <300px 小图，Top1-Top2 分差中位数 0（分不出哪个最像）。
建库时所有图统一 resize 到 256px，小图信息量本就不足。

验证方法（客观指标，不需要人工标注）：
  对同一批 (市场款, 聚水潭Top5候选)，用三种放大策略编码，比较
  「Top1 与 Top2 的分差」——分差越大，说明模型越能分清哪个候选最像。

策略：
  A baseline : 原图直接 resize 256（当前线上口径）
  B lanczos2x: 先 Lanczos 放大 2 倍，再缩到 256
  C sharpen  : Lanczos 放大 2 倍 + 锐化（unsharp mask），再缩到 256
  若 C 明显优于 A，再考虑上 Real-ESRGAN；否则放大无用，不做。
"""
from __future__ import annotations
import sys, json, io, urllib.parse, urllib.request, time
sys.path.insert(0, ".")
import numpy as np, torch, cv2
from PIL import Image, ImageFilter
from transformers import AutoImageProcessor, Dinov2Model
from concurrent.futures import ThreadPoolExecutor

CACHE = "calibration/upscale_cache"
import os
os.makedirs(CACHE, exist_ok=True)


def fetch(url):
    key = str(abs(hash(str(url)))) + ".jpg"
    p = os.path.join(CACHE, key)
    if os.path.exists(p):
        return Image.open(p).convert("RGB")
    u = urllib.parse.quote(str(url).strip(), safe=":/?&=%#+@!$'()*,;~")
    req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = r.read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.save(p, quality=90)
    return im


def preprocess(im, mode):
    if mode == "A":
        return im.resize((256, 256), Image.LANCZOS)
    up = im.resize((im.width * 2, im.height * 2), Image.LANCZOS)
    if mode == "C":
        up = up.filter(ImageFilter.UnsharpMask(radius=2, percent=150, threshold=3))
    return up.resize((256, 256), Image.LANCZOS)


def main():
    d = json.load(open("calibration/cluster_quality.json", encoding="utf-8")) if False else None
    # 从最新扫描取 25 条有 jst_top_json 的机会点
    import yaml, pymysql
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url, jst_top_json FROM yingd.selection_opportunities
                       WHERE run_id=(SELECT run_id FROM yingd.selection_opportunities ORDER BY id DESC LIMIT 1)
                         AND jst_top_json IS NOT NULL AND market_img_url IS NOT NULL LIMIT 25""")
        rows = cur.fetchall()
    c.close()

    # 下载图
    jobs = []
    for r in rows:
        try:
            top = json.loads(r["jst_top_json"])[:5]
        except Exception:
            continue
        jobs.append((r["market_img_url"], [t.get("img_url") for t in top if t.get("img_url")]))
    print(f"样本 {len(jobs)} 组（每组 1 市场图 + ≤5 聚水潭图）")

    urls = list(set([a for a, _ in jobs] + [u for _, lst in jobs for u in lst]))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        list(ex.map(fetch, urls))
    print(f"下载完成 {time.time()-t0:.0f}s")

    model = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    def encode(imgs):
        with torch.no_grad():
            x = proc(images=imgs, return_tensors="pt")["pixel_values"]
            f = model(x).last_hidden_state[:, 1:, :].mean(dim=1)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.numpy().astype("float32")

    for mode in ("A", "B", "C"):
        gaps, top1s = [], []
        for m_url, j_urls in jobs:
            if len(j_urls) < 2:
                continue
            try:
                mi = preprocess(fetch(m_url), mode)
                ji = [preprocess(fetch(u), mode) for u in j_urls]
                vm = encode([mi])[0]
                vj = encode(ji)
                s = vj @ vm
                s_sorted = sorted(s, reverse=True)
                gaps.append(s_sorted[0] - s_sorted[1])
                top1s.append(s_sorted[0])
            except Exception as e:
                print(f"  {mode} 样本跳过: {type(e).__name__} {str(e)[:60]}")
                continue
        if not gaps:
            print(f"  {mode} 无有效样本")
            continue
        print(f"{mode}: Top1均分={np.mean(top1s):.4f} "
              f"Top1-Top2差中位={np.median(gaps):.4f} "
              f"差<0.01占比={np.mean([g<0.01 for g in gaps]):.2f} (n={len(gaps)})")


if __name__ == "__main__":
    main()
