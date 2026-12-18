# -*- coding: utf-8 -*-
"""模型对撞：DINOv2(当前线上) vs C-RADIOv4-SO400M

金标准：运营亲手判定的 70 条（当前 dinov2-pm 索引尺度）：
  same 24 / diff 46，图片 URL 都在 selection_calib_pairs 里。

两个模型都在 CPU 上跑，先缓存图片，避免重复下载。
指标：AUC / 同款最低分 / 不同款最高分 / 间隔 / 分开阈值时的准确率。
"""
from __future__ import annotations

import io
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

sys.path.insert(0, ".")
import torch
from transformers import AutoImageProcessor, Dinov2Model

CACHE = Path("calibration/model_cache")
CACHE.mkdir(parents=True, exist_ok=True)


def fetch(url: str) -> Image.Image:
    key = re.sub(r"[^A-Za-z0-9]+", "_", str(url))[-100:] + ".jpg"
    p = CACHE / key
    if p.exists():
        try:
            return Image.open(p).convert("RGB")
        except Exception:
            pass
    u = urllib.request.Request(
        urllib.parse.quote(url.strip(), safe=":/?&=%#+@!$'()*,;~"),
        headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(u, timeout=25) as r:
        data = r.read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((512, 512), Image.LANCZOS)
    im.save(p, quality=88)
    return im


def auc(scores, labels):
    pos = [s for s, l in zip(scores, labels) if l == 1]
    neg = [s for s, l in zip(scores, labels) if l == 0]
    if not pos or not neg:
        return 0.5
    from itertools import product
    return sum(1 for a, b in product(pos, neg) if a > b) / (len(pos) * len(neg))


def report(name, scores, labels):
    s = np.array(scores)
    y = np.array(labels)
    a = auc(scores, labels)
    pos_min = float(s[y == 1].min()) if (y == 1).any() else None
    neg_max = float(s[y == 0].max()) if (y == 0).any() else None
    # 最优阈值（最大化 Youden J）
    best = (0, -1)
    for t in np.linspace(0.5, 0.99, 200):
        acc = ((s >= t) == y).mean()
        if acc > best[1]:
            best = (float(t), float(acc))
    print(f"{name:<28} AUC={a:.4f}  同款min={pos_min}  不同款max={neg_max}  "
          f"最优阈值={best[0]:.3f} 准确率={best[1]*100:.1f}%")
    return {"name": name, "auc": round(a, 4), "pos_min": pos_min, "neg_max": neg_max,
            "best_thr": best[0], "best_acc": round(best[1], 4)}


def main():
    import yaml
    import pymysql
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url, own_img_url, verdict
                       FROM yingd.selection_calib_pairs
                       WHERE index_version='dinov2-pm-20261208' AND verdict IN ('same','diff')
                         AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
        rows = cur.fetchall()
    c.close()
    print(f"金标准 {len(rows)} 条：same {sum(r['verdict']=='same' for r in rows)} / "
          f"diff {sum(r['verdict']=='diff' for r in rows)}")

    # 先把图都取回来
    pairs = []
    for n, r in enumerate(rows):
        try:
            a = fetch(r["market_img_url"])
            b = fetch(r["own_img_url"])
            pairs.append((a, b, 1 if r["verdict"] == "same" else 0))
        except Exception as e:
            print(f"  跳过第{n+1}条：{str(e)[:60]}")
    labels = [p[2] for p in pairs]
    print(f"可用 {len(pairs)} 对")

    results = []

    # ---- DINOv2 当前线上：patch mean ----
    print("\n加载 DINOv2-base ...")
    dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    proc = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    def enc_dino(imgs):
        with torch.no_grad():
            inp = proc(images=imgs, return_tensors="pt")
            out = dino(**inp)
            f = out.last_hidden_state[:, 1:, :].mean(dim=1)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.numpy().astype("float32")

    ds = []
    for a, b, _ in pairs:
        va, vb = enc_dino([a])[0], enc_dino([b])[0]
        ds.append(float(va @ vb))
    results.append(report("DINOv2-base patch-mean (当前线上)", ds, labels))
    del dino
    torch.cuda.empty_cache()

    # ---- C-RADIOv4-SO400M ----
    print("\n加载 C-RADIOv4-SO400M ...")
    from transformers import AutoModel
    radio_dir = "models"
    # 本地文件已拆成 cradio_*，重组成临时目录供 from_pretrained 读取
    tmp = Path("models/C-RADIOv4-SO400M")
    tmp.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "preprocessor_config.json", "model.safetensors"):
        src = Path("models") / ("cradio_" + f)
        dst = tmp / f
        if src.exists() and not dst.exists():
            dst.write_bytes(src.read_bytes())
    from transformers import CLIPImageProcessor
    rproc = CLIPImageProcessor.from_pretrained(str(tmp))
    rmodel = AutoModel.from_pretrained(str(tmp), trust_remote_code=True).eval()

    def enc_radio(imgs):
        with torch.no_grad():
            x = rproc(images=imgs, return_tensors="pt", do_resize=True)["pixel_values"]
            out = rmodel(x)
            summary, spatial = out[0], out[1]
            # summary: (B,2304) = [SigLIP2-g CLS(1152), DINOv3 CLS(1152)]
            summ = summary.reshape(summary.shape[0], -1)
            summ = summ / summ.norm(p=2, dim=-1, keepdim=True)
            # patch mean: (B,196,1152) → 全局池化（对齐 DINOv2 patch-mean 口径）
            pm = spatial.mean(dim=1)
            pm = pm / pm.norm(p=2, dim=-1, keepdim=True)
        return summ.numpy().astype("float32"), pm.numpy().astype("float32")

    # 一次前向同时算 summary / patch-mean 两组向量
    enc_a_s, enc_a_p, enc_b_s, enc_b_p = [], [], [], []
    for a, b, _ in pairs:
        sa, pa = enc_radio([a])
        sb, pb = enc_radio([b])
        enc_a_s.append(sa[0]); enc_b_s.append(sb[0])
        enc_a_p.append(pa[0]); enc_b_p.append(pb[0])

    rs = [float(x @ y) for x, y in zip(enc_a_s, enc_b_s)]
    results.append(report("C-RADIOv4 summary(CLS)", rs, labels))

    rp = [float(x @ y) for x, y in zip(enc_a_p, enc_b_p)]
    results.append(report("C-RADIOv4 patch-mean", rp, labels))

    # 融合：summary + patch mean 各半
    rf = [(s + p) / 2 for s, p in zip(rs, rp)]
    results.append(report("C-RADIOv4 summary+patch", rf, labels))

    json.dump({"n": len(pairs), "results": results},
              open("calibration/cradio_compare.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n已写入 calibration/cradio_compare.json")


if __name__ == "__main__":
    main()
