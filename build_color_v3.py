# -*- coding: utf-8 -*-
"""为 v3 索引预计算颜色特征（与 exp_jst_color.py 同一套 HSV 19 维），存 color.npy。"""
import io
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
IDX = BASE / "image_index_dinov3_ft_v3"
keys = json.loads((IDX / "keys.json").read_text(encoding="utf-8"))
N = len(keys)


def fetch(url):
    u = url.strip()
    if u.startswith("//"):
        u = "https:" + u
    req = urllib.request.Request(quote(u, safe=":/?&=%#+@!$'()*,;~"),
                                 headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.taobao.com/"})
    for _ in range(2):
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.read()
        except Exception:
            time.sleep(0.2)
    return None


def color_feat(url):
    data = fetch(url)
    if not data:
        return None
    im = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return None
    h, w = im.shape[:2]
    im = im[int(h * 0.1):max(int(h * 0.9), int(h * 0.1) + 1), int(w * 0.1):max(int(w * 0.9), int(w * 0.1) + 1)]
    im = cv2.resize(im, (96, 96))
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(np.float32)
    H, Sat, Val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (Sat > 50) & (Val > 40)
    if mask.sum() == 0:
        return None
    hh = np.histogram(H[mask], bins=12, range=(0, 180), weights=Sat[mask])[0]
    hh = hh / (hh.sum() + 1e-6)
    ss = np.histogram(Sat[mask], bins=3, range=(0, 256))[0]
    ss = ss / (ss.sum() + 1e-6)
    gray = float((~mask).mean())
    feat = np.concatenate([hh, ss, [gray, float(mask.mean()), float(Val.mean() / 255.0)]]).astype("float32")
    n = np.linalg.norm(feat)
    return feat / (n + 1e-6)


def main():
    out = IDX / "color.npy"
    arr = np.zeros((N, 18), dtype="float32")
    if out.exists():
        try:
            old = np.load(out)
            if old.shape == arr.shape:
                arr = old
                print("resume: existing color.npy loaded", flush=True)
        except Exception:
            pass
    todo = [i for i, k in enumerate(keys) if np.abs(arr[i]).sum() == 0 and (k.get("img_url") or "").strip()]
    print(f"keys {N}, todo {len(todo)}", flush=True)
    t0 = time.time()
    ok = 0
    with ThreadPoolExecutor(max_workers=16) as ex:
        for n, (i, f) in enumerate(zip(todo, ex.map(lambda i: color_feat(keys[i]["img_url"]), todo)), 1):
            if f is not None:
                arr[i] = f
                ok += 1
            if n % 1000 == 0:
                print(f"  {n}/{len(todo)} ok={ok} {(time.time()-t0)/n:.3f}s/img", flush=True)
                np.save(out, arr)
    np.save(out, arr)
    meta = {"dim": 18, "count": N, "nonzero": int((np.abs(arr).sum(axis=1) > 0).sum()),
            "feature": "HSV center-crop 10% each side, hue12*S + sat3 + gray/mask/Vmean, L2",
            "built_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    (IDX / "color.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print("done ok", ok, "nonzero", meta["nonzero"], "in %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
