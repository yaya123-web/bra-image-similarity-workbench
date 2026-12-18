# -*- coding: utf-8 -*-
"""对照外部方案的三个论点，用 1131 对人工判定 + v4 线上打分做检验（只读）。

1) 颜色抑制：同款对里「跨色」的是不是召回明显更低？
2) 促销横幅：带红色横幅的图是否让不同款得分偏高（制造误判）？
3) 分层阈值：按 拍摄形态 / 分辨率 / 横幅 分桶后，同误判率下召回能提多少（样本内，上限估计）。
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import exp_p2_roi as E  # noqa: E402

IDX = BASE / "image_index_dinov3_ft_v4"
OUT = BASE / "p2_work"
THR = {"own": 0.77, "jst": 0.68}
PERSON = {2, 9, 10, 11, 12, 13, 14, 15}


def log(*a):
    print(*a, flush=True)


def img_info(im: Image.Image, seg) -> dict:
    sq = im.resize((224, 224))
    x = E.torch.from_numpy(np.asarray(sq.resize((512, 512)), dtype=np.uint8).copy()).permute(2, 0, 1)[None].float() / 255
    with E.torch.no_grad():
        lab = seg(pixel_values=(x - SEG_MEAN) / SEG_STD).logits.argmax(1)[0].numpy().astype(np.uint8)
    lab224 = np.asarray(Image.fromarray(lab).resize((224, 224), Image.NEAREST))
    person = float(np.isin(lab224, list(PERSON)).mean())
    hsv = np.asarray(sq.convert("HSV")).astype(np.int16)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = (((h <= 10) | (h >= 170)) & (s >= 110) & (v >= 90))
    cov = red.mean(axis=1)                       # 每行红色占比
    # 底部 35% 区域内，是否存在 ≥8 行连续、每行红色过半的横带
    top = int(224 * 0.65)
    band = cov[top:] >= 0.5
    run = best = 0
    for b in band:
        run = run + 1 if b else 0
        best = max(best, run)
    return {"res": min(im.size), "person": person, "banner": int(best >= 8), "red_frac": float(red[top:].mean())}


from transformers import SegformerForSemanticSegmentation
SEG = SegformerForSemanticSegmentation.from_pretrained(str(E.SEGF)).eval()
SEG_MEAN = E.torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
SEG_STD = E.torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

pairs, urls = E.load_pairs_and_images()
info_path = OUT / "img_info.json"
info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
for i, u in enumerate(urls):
    if str(i) in info:
        continue
    im = E.get_img(u)
    info[str(i)] = img_info(im, SEG) if im is not None else None
    if i % 300 == 0:
        log("detect", i, "/", len(urls))
info_path.write_text(json.dumps(info), encoding="utf-8")
ok = [info.get(str(i)) is not None for i in range(len(urls))]
log(f"图片 {len(urls)}，可用 {sum(ok)}；模特上身 {sum(1 for v in info.values() if v and v['person'] > 0.02)}，"
    f"底部红横幅 {sum(1 for v in info.values() if v and v['banner'])}")

keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
V = np.load(IDX / "vectors.npy")
C = np.load(IDX / "color.npy")
urlrow = {}
for i, k in enumerate(keys):
    if k.get("img_url"):
        urlrow.setdefault(k["img_url"], i)
V = V / np.linalg.norm(V, axis=1, keepdims=True)


def pair_score(p):
    if not (ok[p["a"]] and any(ok[b] for b in p["b"])):
        return None
    ra = urlrow.get(urls[p["a"]])
    if ra is None:
        return None
    best = None
    for b in p["b"]:
        if not ok[b]:
            continue
        rb = urlrow.get(urls[b])
        if rb is None:
            continue
        g = float(V[ra] @ V[rb]); c = float(C[ra] @ C[rb]) if (np.abs(C[ra]).sum() > 0 and np.abs(C[rb]).sum() > 0) else np.nan
        s = 0.9 * g + 0.1 * c if (p["dom"] == "jst" and c == c) else g
        if best is None or s > best["s"]:
            best = {"s": s, "g": g, "c": c, "b": b}
    return best


rows = {"own": [], "jst": []}
for p in pairs:
    r = pair_score(p)
    if r is None:
        continue
    ia, ib = info[str(p["a"])], info[str(r["b"])]
    rows[p["dom"]].append({**r, "y": p["y"], "key": p["key"],
                           "ma_model": ia["person"] > 0.02, "mb_model": ib["person"] > 0.02,
                           "ma_ban": bool(ia["banner"]), "mb_ban": bool(ib["banner"]),
                           "res": ia["res"]})
for dom, thr in THR.items():
    R = rows[dom]
    y = np.array([r["y"] for r in R]); s = np.array([r["s"] for r in R]); c = np.array([r["c"] for r in R])
    S, D = s[y == 1], s[y == 0]
    cS = c[y == 1]; cD = c[y == 0]
    log(f"\n===== {dom.upper()}  same {int(y.sum())} / diff {int((1 - y).sum())}  线上阈值 {thr} =====")
    log(f"整体：召回 {100*(S>=thr).mean():.1f}%  误判 {100*(D>=thr).mean():.1f}%")
    # 1) 颜色
    log(f"颜色余弦：同款对 中位 {np.nanmedian(cS):.3f}（10%分位 {np.nanpercentile(cS,10):.3f}） | 不同款对 中位 {np.nanmedian(cD):.3f}")
    qs = np.nanquantile(cS, [1 / 3, 2 / 3])
    log("同款对按颜色相似度三等分 → 各组召回（同色 → 跨色）：")
    for lo, hi, nm in ((-2, qs[0], "跨色"), (qs[0], qs[1], "中间"), (qs[1], 2, "同色")):
        m = (cS >= lo) & (cS < hi)
        log(f"  {nm} 颜色余弦[{lo:.2f},{hi:.2f})  n={int(m.sum())}  召回 {100*(S[m]>=thr).mean():.1f}%  同款分中位 {np.median(S[m]):.3f}")
    for t in (0.6, 0.7, 0.8, 0.9):
        m = cS < t
        if m.sum():
            log(f"  颜色余弦<{t}: n={int(m.sum())}（占同款 {100*m.mean():.0f}%） 召回 {100*(S[m]>=thr).mean():.1f}% vs 其余 {100*(S[~m]>=thr).mean():.1f}%")
    # 2) 横幅
    ba = np.array([r["ma_ban"] or r["mb_ban"] for r in R])
    for nm, m in (("任一侧带红横幅", ba), ("两侧都不带", ~ba)):
        if m.sum():
            log(f"{nm}: 共 {int(m.sum())} 对（同款 {int(y[m].sum())}）  不同款分中位 {np.median(s[m][y[m]==0]) if (y[m]==0).any() else float('nan'):.3f} 误判 {100*(s[m][y[m]==0]>=thr).mean() if (y[m]==0).any() else float('nan'):.1f}%  | 同款召回 {100*(s[m][y[m]==1]>=thr).mean() if (y[m]==1).any() else float('nan'):.1f}%")
    miss = (y == 1) & (s < thr)
    log(f"漏掉的同款 {int(miss.sum())} 对里：跨色(颜色余弦<0.7) 占 {100*np.nanmean(c[miss] < 0.7) if miss.any() else 0:.0f}%；"
        f"全部同款里跨色占 {100*np.nanmean(cS < 0.7):.0f}%")
    # 3) 分层阈值（样本内上限）
    f0 = (D >= thr).mean()
    def bucket_recall(bk):
        tp = 0
        for v in np.unique(bk):
            m = bk == v
            if (y[m] == 0).sum() < 5:
                continue
            t = np.quantile(s[m][y[m] == 0], 1 - f0)
            tp += int(((s >= t) & m & (y == 1)).sum())
        return 100 * tp / y.sum()
    form = np.array([f"{'模特' if r['ma_model'] else '平铺'}→{'模特' if r['mb_model'] else '平铺'}" for r in R])
    res = np.digitize(s * 0 + np.array([r["res"] for r in R]), [500, 801])
    for nm, bk in (("拍摄形态", form), ("分辨率", res.astype(str)), ("形态+横幅", np.array([f"{a}|{'横幅' if b else ''}" for a, b in zip(form, ba)]))):
        vals, cnt = np.unique(bk, return_counts=True)
        log(f"按 {nm} 分桶、各桶同误判率：召回 {bucket_recall(bk):.1f}%（全局单阈值 {100*(S>=thr).mean():.1f}%）  桶：{dict(zip(vals.tolist(), cnt.tolist()))}")
    for v in np.unique(form):
        m = form == v
        log(f"  {v}: n={int(m.sum())} 同款 {int(y[m].sum())}  召回 {100*(s[m][y[m]==1]>=thr).mean() if (y[m]==1).any() else float('nan'):.1f}%  误判 {100*(s[m][y[m]==0]>=thr).mean() if (y[m]==0).any() else float('nan'):.1f}%")
    with open(OUT / f"gap_{dom}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(R[0].keys()) + ["form"])
        w.writeheader()
        for r, f in zip(R, form):
            w.writerow({**r, "form": f})
