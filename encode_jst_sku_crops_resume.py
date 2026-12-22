# -*- coding: utf-8 -*-
"""Resume-friendly DINO feature extraction for JST SKU color product crops."""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import extract_e2a_features as ef

BASE = Path(__file__).resolve().parent
OUT = BASE / "offline_e2a/experiments/jst_sku_color_crop_index_v1"
CROPS = OUT / "crops"
FEAT = OUT / "features.npy"
DONE = OUT / "encoded_files.json"
BATCH = 32

def main():
    paths = sorted(str(p) for p in CROPS.glob("*.jpg"))
    done = json.loads(DONE.read_text(encoding="utf-8")) if DONE.exists() else []
    done_set = set(done)
    todo = [p for p in paths if p not in done_set]
    print(f"total={len(paths)} done={len(done)} todo={len(todo)}", flush=True)
    if not todo:
        return
    torch, model = ef.load_model()
    feats = np.load(FEAT).astype("float32") if FEAT.exists() and done else np.zeros((0, ef.DIM), dtype=np.float32)
    # Add placeholder rows if array size mismatch
    if feats.shape[0] != len(done):
        print(f"warning: feat rows {feats.shape[0]} != done {len(done)}; restarting from scratch", flush=True)
        done = []; done_set = set(); todo = paths; feats = np.zeros((0, ef.DIM), dtype=np.float32)
    t0 = time.time(); buf_paths = []; buf_feats = []
    for s in range(0, len(todo), BATCH):
        batch = todo[s:s+BATCH]
        arr = ef.encode_batch(torch, model, batch).astype("float32")
        buf_paths.extend(batch); buf_feats.append(arr)
        if len(buf_paths) >= 256 or s + BATCH >= len(todo):
            feats = np.vstack([feats] + buf_feats) if feats.size else np.vstack(buf_feats)
            done.extend(buf_paths); done_set.update(buf_paths)
            np.save(FEAT, feats)
            DONE.write_text(json.dumps(done, ensure_ascii=False), encoding="utf-8")
            print(f"saved rows={len(done)}/{len(paths)} sec={time.time()-t0:.1f}", flush=True)
            buf_paths = []; buf_feats = []
    print("DONE", len(done), flush=True)

if __name__ == "__main__":
    main()
