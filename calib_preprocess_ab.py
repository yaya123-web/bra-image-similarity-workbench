# -*- coding: utf-8 -*-
"""A/B 测试：去文字+主体裁剪到底能不能提升同款识别。

四组对撞（同一批 70 条金标准）：
  A DINOv2 原图                    （当前线上基线）
  B DINOv2 去字+裁剪
  C C-RADIOv4 原图                 （当前融合口径）
  D C-RADIOv4 去字+裁剪

指标：AUC / 同款最低分 / 不同款最高分 / 最优F1 / 业务阈值下的误判数。
只有 B>A 或 D>C 明显提升，才值得把预处理接进线上建库。
"""
from __future__ import annotations
import os, sys, json, time
os.environ["HF_HUB_OFFLINE"] = "1"
sys.path.insert(0, ".")
import numpy as np, torch, yaml, pymysql
from PIL import Image
from transformers import AutoImageProcessor, Dinov2Model, CLIPImageProcessor, AutoModel
import torch.nn.functional as F
import calib_cradio as cc
from image_preprocess import erase_text, crop_subject


def norm(v):
    v = np.asarray(v, dtype="float32")
    return v / max(1e-9, np.linalg.norm(v))


def auc(s, y):
    p = [a for a, l in zip(s, y) if l == 1]
    n = [a for a, l in zip(s, y) if l == 0]
    return sum(1 for a in p for b in n if a > b) / max(1, len(p) * len(n))


def best_f1(s, y):
    s = np.array(s); y = np.array(y)
    best = (0, 0, 0)
    for t in np.linspace(0.50, 0.995, 200):
        pred = s >= t
        tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
        prec = tp / max(1, tp + fp); rec = tp / max(1, (y == 1).sum())
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        if f1 > best[1]:
            best = (float(t), float(f1), tp, fp)
    return best


def report(name, s, y):
    pos = [a for a, l in zip(s, y) if l == 1]
    neg = [a for a, l in zip(s, y) if l == 0]
    t, f1, tp, fp = best_f1(s, y)
    print(f"{name:<28} AUC={auc(s,y):.4f} 同款min={min(pos):.3f} 不同款max={max(neg):.3f} "
          f"最优F1={f1:.3f}@阈值{t:.3f} (TP{tp}/FP{fp})", flush=True)
    return {"name": name, "auc": round(auc(s, y), 4), "pos_min": round(min(pos), 4),
            "neg_max": round(max(neg), 4), "best_thr": t, "best_f1": round(f1, 4),
            "tp": tp, "fp": fp}


def main():
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["mysql"]
    c = pymysql.connect(host=cfg["host"], port=int(cfg.get("port", 3306)),
                        user=cfg["user"], password=cfg["password"], charset="utf8mb4",
                        cursorclass=pymysql.cursors.DictCursor)
    with c.cursor() as cur:
        cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                       WHERE index_version='dinov2-pm-20261208' AND verdict IN ('same','diff')
                         AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
        rows = cur.fetchall()
    c.close()

    print("取图 + 预处理…", flush=True)
    orig, proc = [], []
    from pathlib import Path
    cache_dir = Path("calibration/ab_proc_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for i, r in enumerate(rows):
        try:
            a = cc.fetch(r["market_img_url"])
            b = cc.fetch(r["own_img_url"])
            pa, pb = cache_dir / f"{i}a.jpg", cache_dir / f"{i}b.jpg"
            if pa.exists() and pb.exists():
                ca, cb = Image.open(pa).convert("RGB"), Image.open(pb).convert("RGB")
            else:
                ca, na = erase_text(a)
                cb, nb = erase_text(b)
                ca, cb = crop_subject(ca), crop_subject(cb)
                ca.save(pa, quality=90); cb.save(pb, quality=90)
            orig.append((a, b)); proc.append((ca, cb))
        except Exception as e:
            print(f"  跳过 {i}: {str(e)[:50]}")
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(rows)} 用时 {time.time()-t0:.0f}s", flush=True)
    y = [1 if r["verdict"] == "same" else 0 for r in rows][:len(orig)]
    print(f"可用 {len(orig)} 对，预处理用时 {time.time()-t0:.0f}s", flush=True)

    results = []

    # DINOv2 patch-mean（当前线上口径）
    print("\n加载 DINOv2…", flush=True)
    dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval()
    dp = AutoImageProcessor.from_pretrained("facebook/dinov2-base")

    def enc_dino(imgs):
        with torch.no_grad():
            o = dino(**dp(images=imgs, return_tensors="pt"))
            f = o.last_hidden_state[:, 1:, :].mean(dim=1)
            f = f / f.norm(p=2, dim=-1, keepdim=True)
        return f.numpy().astype("float32")

    def pair_scores(pairs):
        return [float(norm(enc_dino([a])[0]) @ norm(enc_dino([b])[0])) for a, b in pairs]

    results.append(report("A DINOv2 原图", pair_scores(orig), y))
    results.append(report("B DINOv2 去字+裁剪", pair_scores(proc), y))
    del dino; torch.cuda.empty_cache()

    # C-RADIOv4 当前融合口径
    print("\n加载 C-RADIOv4…", flush=True)
    radio = AutoModel.from_pretrained("models/C-RADIOv4-SO400M", trust_remote_code=True).eval()
    rp = CLIPImageProcessor.from_pretrained("models/C-RADIOv4-SO400M")

    def enc_radio(im):
        # 裁剪后可能非正方形(如515x512)，C-RADIOv4要求边长是16倍数，统一到512
        if im.size != (512, 512):
            im = im.resize((512, 512), Image.LANCZOS)
        with torch.no_grad():
            x = rp(images=[im], return_tensors="pt", do_resize=True)["pixel_values"]
            s = radio(x)[0]
        sig = F.normalize(s[:, :1152], p=2, dim=-1)
        vis = F.normalize(s[:, 1152:], p=2, dim=-1)
        return F.normalize(0.25 * sig + 0.75 * vis, p=2, dim=-1).numpy()[0].astype("float32")

    def radio_scores(pairs):
        return [float(enc_radio(a) @ enc_radio(b)) for a, b in pairs]

    results.append(report("C C-RADIOv4 原图", radio_scores(orig), y))
    results.append(report("D C-RADIOv4 去字+裁剪", radio_scores(proc), y))

    json.dump({"n": len(orig), "results": results},
              open("calibration/preprocess_ab.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("\n已写 calibration/preprocess_ab.json", flush=True)


if __name__ == "__main__":
    main()
