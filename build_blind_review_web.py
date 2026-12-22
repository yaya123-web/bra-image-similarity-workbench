# -*- coding: utf-8 -*-
"""Build local web review assets for competitor-own blind review."""
from __future__ import annotations
import hashlib, json, time
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd
from PIL import Image

import server

BASE = Path(__file__).resolve().parent
SRC = BASE / "offline_e2a/experiments/competitor_own_blind_review_v1/blind_review_pairs.csv"
WEB = BASE / "offline_e2a/experiments/competitor_own_blind_review_v1/web_review"
IMG = WEB / "images"
IMG.mkdir(parents=True, exist_ok=True)
CACHE = BASE / "p2_cache"


def h(u):
    return hashlib.sha1(str(u or "").encode("utf-8")).hexdigest()


def get_image_bytes(url):
    if not url:
        return None
    p = CACHE / (h(url) + ".img")
    if p.exists() and p.stat().st_size > 100:
        return p.read_bytes()
    for attempt in range(2):
        try:
            req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Referer": "https://detail.1688.com/"})
            with urlopen(req, timeout=20) as r:
                data = r.read()
            if len(data) > 100:
                p.write_bytes(data)
                return data
        except Exception:
            time.sleep(0.5)
    return None


def save_jpg(data, path):
    if not data:
        Image.new("RGB", (600, 600), (225, 225, 225)).save(path, quality=88)
        return False
    try:
        from io import BytesIO
        im = Image.open(BytesIO(data)).convert("RGB")
        im.thumbnail((900, 900), Image.Resampling.LANCZOS)
        im.save(path, quality=88)
        return True
    except Exception:
        Image.new("RGB", (600, 600), (225, 225, 225)).save(path, quality=88)
        return False


def main():
    d = pd.read_csv(SRC, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    idx = server.load_index()
    pos = {(k.get("source_type"), str(k.get("source_key"))): k for k in idx["keys"]}
    out = []
    missing = []
    for _, r in d.iterrows():
        mk = pos.get((r.source_type, str(r.source_key))) or {}
        ok = pos.get(("ods", str(r.own_source_key))) or {}
        murl = (r.market_img_url or mk.get("img_url") or "").strip()
        ourl = (r.own_best_img_url or ok.get("img_url") or "").strip()
        rid = r.review_id
        mfile = IMG / f"{rid}_market.jpg"
        ofile = IMG / f"{rid}_own.jpg"
        mok = save_jpg(get_image_bytes(murl), mfile)
        ook = save_jpg(get_image_bytes(ourl), ofile)
        if not (mok and ook):
            missing.append(rid)
        out.append({"id": rid, "score": float(r.score), "market_img": f"images/{mfile.name}", "own_img": f"images/{ofile.name}"})
    (WEB / "data.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("items", len(out), "missing", missing)


if __name__ == "__main__":
    main()
