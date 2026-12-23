# -*- coding: utf-8 -*-
"""Resolve JST product images from both flat columns and item_json fallbacks.

Priority:
  1. pic
  2. pic_big
  3. item_json.pic
  4. item_json.pics (string or list)
  5. item_json.skus[].pic
"""
from __future__ import annotations
import json
from urllib.parse import urlsplit
from typing import Any, Iterable

SOURCES = (
    "pic",
    "pic_big",
    "item_json.pic",
    "item_json.pics",
    "item_json.skus[].pic",
)


def load_item_json(value: Any) -> dict:
    if not value:
        return {}
    if isinstance(value, dict):
        return value
    try:
        obj = json.loads(value)
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def _clean_url(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("//"):
            value = "https:" + value
        try:
            parts = urlsplit(value)
            if parts.scheme in ("http", "https") and parts.hostname:
                return value
        except ValueError:
            pass
    return None


def iter_image_urls(pic: Any = None, pic_big: Any = None, item_json: Any = None) -> Iterable[tuple[str, str]]:
    """Yield (image_url, source) in priority order, de-duplicated."""
    seen: set[str] = set()

    def emit(url: Any, source: str) -> Iterable[tuple[str, str]]:
        u = _clean_url(url)
        if u and u not in seen:
            seen.add(u)
            yield u, source

    for u, s in emit(pic, "pic"):
        yield u, s
    for u, s in emit(pic_big, "pic_big"):
        yield u, s

    obj = load_item_json(item_json)
    if not obj:
        return

    def values(record, key):
        for name, value in record.items():
            if str(name).casefold() == key:
                yield value

    for key in ("pic", "pic_big", "pics"):
        for value in values(obj, key):
            for candidate in value if isinstance(value, (list, tuple)) else [value]:
                yield from emit(candidate, "item_json." + key)
    for skus in values(obj, "skus"):
        if not isinstance(skus, list):
            continue
        for sku in skus:
            if isinstance(sku, dict):
                for key in ("pic", "pic_big"):
                    for value in values(sku, key):
                        yield from emit(value, "item_json.skus[]." + key)


def primary_image_url(pic: Any = None, pic_big: Any = None, item_json: Any = None) -> tuple[str | None, str | None]:
    for url, source in iter_image_urls(pic, pic_big, item_json):
        return url, source
    return None, None
