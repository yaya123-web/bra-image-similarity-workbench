# -*- coding: utf-8 -*-
"""Collect JST item_json fallback image URLs for the daily image-index sync.

Why
---
Some JST products have no usable ``pic`` column but do carry images inside
``item_json`` (SKU-level ``pic``, or product-level ``skus[].pic``).  Those
images were previously invisible to both the main index and the JST
multi-image index.  This module is the shared collector used by:

  * ``build_jst_multi.collect()``   -> extra images for styles already indexed
  * ``build_index.collect_sources()`` -> primary image for styles with no pic

It deliberately returns **URLs grouped by style prefix**, not index entries,
so callers keep full control over ``source_type`` / ``source_key`` semantics.
In particular the main index keeps ``source_key = original i_id``; nothing
here invents a hash key that would break the server's state/候选池 lookups.

Priority mirrors ``jst_image_fallback.iter_image_urls``:
    pic -> pic_big -> item_json.pic -> item_json.pics -> item_json.skus[].pic
"""
from __future__ import annotations

import re
from pathlib import Path

import jst_image_fallback as jf

BASE = Path(__file__).resolve().parent


def _conn():
    """Own DB connection (script context, server.conn() is request-scoped)."""
    import yaml
    import pymysql

    cfg = yaml.safe_load((BASE / "config.yaml").read_text(encoding="utf-8"))
    my = cfg["mysql"]
    return pymysql.connect(
        host=my["host"], port=int(my.get("port", 3306)), user=my["user"],
        password=my["password"], charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor, connect_timeout=15,
    )


def url_prefix(url: str) -> str:
    """Extract the style prefix from a JST image URL's ``?name=`` parameter.

    Matches build_jst_multi.collect() exactly: ``name=([A-Za-z0-9-]+)``.
    """
    m = re.search(r"name=([A-Za-z0-9-]+)", str(url or ""))
    return m.group(1) if m else ""


def _add(by_prefix: dict, url: str, source: str, i_id: str, stats: dict) -> None:
    p = url_prefix(url)
    variant = re.match(r"^([A-Za-z0-9-]+(?:红色|红品))", str(i_id or ""))
    if variant:
        p = variant.group(1)
    elif not p and source.startswith("jst_dwd_mall_item."):
        match = re.match(r"^([A-Za-z0-9-]+)", str(i_id or ""))
        p = match.group(1) if match else ""
    if not p or len(p) < 3:
        stats["skipped_no_prefix"] += 1
        return
    bucket = by_prefix.setdefault(p, [])
    if any(r["img_url"] == url for r in bucket):
        stats["dup_url"] += 1
        return
    bucket.append({"img_url": url, "source": source, "i_id": str(i_id or "")})
    stats["urls"] += 1


def collect_fallback_urls(bra_keyword: str = "文胸") -> tuple[dict[str, list[dict]], dict]:
    """Return ``({style_prefix: [{img_url, source, i_id}, ...]}, stats)``.

    Only reads; never writes business tables.  Two sources:

      1. ``wanpan.jst_v_sku.item_json.pic`` (SKU-level JSON, no ``skus`` array)
         -- restricted to rows whose own ``pic`` column is empty, since rows
         with a real ``pic`` are already covered by build_jst_multi's SKU scan.
      2. ``wanpan.jst_dwd_mall_item.item_json`` (product-level JSON, has
         ``skus[].pic`` / ``pics`` / ``pic``) -- all bra rows, both with and
         without a top-level pic; URL de-dup happens in the caller.
    """
    by_prefix: dict[str, list[dict]] = {}
    stats = {"v_sku_rows": 0, "mall_rows": 0, "urls": 0,
             "dup_url": 0, "skipped_no_prefix": 0}
    conn = _conn()
    try:
        with conn.cursor() as cur:
            # 1) SKU-level item_json.pic, only where the flat pic column is empty
            cur.execute(
                """SELECT i_id, item_json FROM wanpan.jst_v_sku
                   WHERE name LIKE %s AND i_id NOT LIKE '下架%%'
                     AND (pic IS NULL OR LOWER(TRIM(pic)) IN ('', 'null'))
                     AND item_json IS NOT NULL""",
                (f"%{bra_keyword}%",),
            )
            for r in cur.fetchall():
                stats["v_sku_rows"] += 1
                for url, src in jf.iter_image_urls(None, None, r.get("item_json")):
                    _add(by_prefix, url, f"jst_v_sku.{src}", r.get("i_id"), stats)

            # 2) product-level item_json (skus[].pic / pics / pic)
            cur.execute(
                """SELECT i_id, item_json FROM wanpan.jst_dwd_mall_item
                   WHERE (remark LIKE %s OR name LIKE %s) AND i_id NOT LIKE '下架%%'
                     AND item_json IS NOT NULL""",
                (f"%{bra_keyword}%", f"%{bra_keyword}%"),
            )
            for r in cur.fetchall():
                stats["mall_rows"] += 1
                for url, src in jf.iter_image_urls(None, None, r.get("item_json")):
                    _add(by_prefix, url, ("jst_v_sku." + src[4:] if src.startswith("sku.") else f"jst_dwd_mall_item.{src}"), r.get("i_id"), stats)
    finally:
        conn.close()
    return by_prefix, stats


def collect_primary_for_missing(main_index_iids: set[str],
                                bra_keyword: str = "文胸") -> list[dict]:
    """Primary fallback image for bra styles that have **no** entry in main index.

    ``source_key`` stays the original i_id (caller sets it verbatim), so the
    server's state table / 候选池 association is untouched.  Styles already
    present in the index are skipped -- adding their fallback image as a
    second entry with the same key would just be dropped by ``key_of()``.
    """
    conn = _conn()
    out: list[dict] = []
    try:
        with conn.cursor() as cur:
            cur.execute(
                """SELECT i_id, brand, remark AS category, pic, item_json
                   FROM wanpan.jst_dwd_mall_item
                   WHERE (remark LIKE %s OR name LIKE %s) AND i_id NOT LIKE '下架%%'
                   ORDER BY i_id, modified DESC""",
                (f"%{bra_keyword}%", f"%{bra_keyword}%"),
            )
            # Inspect each row. A lexical MAX(item_json) can discard the only picture.
            missing = {}
            chosen = {}
            for r in cur.fetchall():
                iid = str(r.get("i_id") or "")
                if not iid or iid in main_index_iids:
                    continue
                missing.setdefault(iid, r)
                url, src = jf.primary_image_url(r.get("pic"), None, r.get("item_json"))
                if not url:
                    continue
                if iid not in chosen or (src == "pic" and chosen[iid][2] != "pic"):
                    chosen[iid] = (r, url, src)
            # Only exact raw IDs here: avoid assigning a SKU to a different variant.
            pending = sorted(set(missing) - set(chosen))
            for start in range(0, len(pending), 500):
                batch = pending[start:start + 500]
                try:
                    cur.execute("SELECT i_id, pic, item_json FROM wanpan.jst_v_sku WHERE i_id IN ("
                                + ",".join(["%s"] * len(batch)) + ")", tuple(batch))
                    for sku in cur.fetchall():
                        iid = str(sku.get("i_id") or "")
                        if iid not in missing or iid in chosen:
                            continue
                        url, src = jf.primary_image_url(sku.get("pic"), None, sku.get("item_json"))
                        if url:
                            chosen[iid] = (missing[iid], url, "sku." + src)
                except Exception as exc:
                    print("[warn] SKU fallback unavailable:", type(exc).__name__)
                    break
            for iid, (r, url, src) in chosen.items():
                out.append({
                    "source_type": "jst", "source_key": iid,
                    "img_url": url, "shop_name": r.get("brand"),
                    "style_code": iid, "item_id": iid,
                    "item_name": r.get("brand") or iid,
                    "category": r.get("category"),
                    "fallback_source": ("jst_v_sku." + src[4:] if src.startswith("sku.") else f"jst_dwd_mall_item.{src}"),
                })
    finally:
        conn.close()
    return out


if __name__ == "__main__":
    by_prefix, stats = collect_fallback_urls()
    print("stats:", stats)
    print("prefixes:", len(by_prefix), "urls:", sum(len(v) for v in by_prefix.values()))
    for p in list(by_prefix)[:8]:
        print(" ", p, "->", len(by_prefix[p]), by_prefix[p][0]["img_url"][:90])
