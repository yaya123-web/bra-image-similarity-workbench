# -*- coding: utf-8 -*-
"""Append item_json fallback images to the JST SKU product-crop feature index."""
from __future__ import annotations
import hashlib, time, cv2, numpy as np, pandas as pd
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import quote
from PIL import Image
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor, as_completed
import extract_e2a_features as ef

BASE = Path(__file__).resolve().parent
OLD = BASE / "offline_e2a/experiments/jst_sku_color_crop_index_v1"
NEW = BASE / "offline_e2a/experiments/jst_item_json_image_fallback_v1"
CROPS = NEW / "crops"; CROPS.mkdir(parents=True, exist_ok=True)
CACHE = BASE / "p2_cache"


def fetch(url: str) -> bytes | None:
    p = CACHE / (hashlib.sha1(url.encode("utf-8")).hexdigest() + ".img")
    if p.exists() and p.stat().st_size > 100:
        return p.read_bytes()
    try:
        req = Request(quote(url, safe=":/?&=%#+@!$'()*,;~"), headers={"User-Agent": "Mozilla/5.0"})
        data = urlopen(req, timeout=12).read(2000000)
        if len(data) > 100:
            p.write_bytes(data)
            return data
    except Exception:
        return None
    return None


def crop_product(data: bytes):
    try:
        im = Image.open(BytesIO(data)).convert("RGB")
        a = np.asarray(im); h, w = a.shape[:2]
        border = np.concatenate([a[:3].reshape(-1,3), a[-3:].reshape(-1,3),
                                 a[:,:3].reshape(-1,3), a[:,-3:].reshape(-1,3)], 0)
        bg = np.median(border, 0)
        diff = np.linalg.norm(a.astype(np.float32) - bg, axis=2)
        mask = (diff > 28).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15,15), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7,7), np.uint8))
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return im
        i = 1 + np.argmax(st[1:,4]); x,y,ww,hh,area = st[i]
        if area/(w*h) < 0.03 or area/(w*h) > 0.97:
            return im
        pad = 8
        return im.crop((max(0,x-pad), max(0,y-pad), min(w,x+ww+pad), min(h,y+hh+pad)))
    except Exception:
        return None


def main():
    old_keys = pd.read_csv(OLD / "crop_keys.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    old_feats = np.load(OLD / "features.npy").astype("float32")
    new = pd.read_csv(NEW / "new_fallback_images.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
    print("old", old_keys.shape, old_feats.shape, "new", new.shape, flush=True)

    def work(item):
        idx, row = item
        data = fetch(row["image_url"])
        if not data:
            return None
        im = crop_product(data)
        if im is None:
            return None
        p = CROPS / f"fb_{idx:05d}.jpg"
        im.save(p, quality=90)
        return idx, str(p)

    recs = []
    with ThreadPoolExecutor(max_workers=12) as ex:
        for f in as_completed([ex.submit(work, z) for z in new.iterrows()]):
            v = f.result()
            if v:
                recs.append(v)
    recs.sort()
    print("downloaded/cropped", len(recs), flush=True)

    torch, model = ef.load_model()
    feats = []
    for s in range(0, len(recs), 32):
        ch = recs[s:s+32]
        feats.append(ef.encode_batch(torch, model, [p for _, p in ch]))
    add = np.vstack(feats).astype("float32") if feats else np.zeros((0, old_feats.shape[1]), dtype="float32")
    feats_v2 = np.vstack([old_feats, add])
    np.save(OLD / "features_v2.npy", feats_v2)

    add_keys = []
    for idx, p in recs:
        r = new.iloc[idx]
        add_keys.append({"crop_idx": f"fb_{idx:05d}", "crop_path": p, "i_id": r.i_id,
                         "pic": r.image_url, "properties_value": r.properties_value,
                         "name": r["name"], "category": r.category, "source": r.source})
    keys_v2 = pd.concat([old_keys, pd.DataFrame(add_keys)], ignore_index=True)
    keys_v2.to_csv(OLD / "crop_keys_v2.csv", index=False, encoding="utf-8-sig")
    print("features_v2", feats_v2.shape, "keys_v2", keys_v2.shape, flush=True)


if __name__ == "__main__":
    main()
