# -*- coding: utf-8 -*-
"""v4 权重全量重编码：v3 索引(25477) → image_index_dinov3_ft_v4 + 聚水潭多图 + 校验（不自动切换）。"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
PY = sys.executable
LOG = BASE / "v4_reencode.log"
SRC = BASE / "image_index_dinov3_ft_v3"
OUT = BASE / "image_index_dinov3_ft_v4"
CKPT = BASE / "finetuned_gpu_best_v4.pt"
VER = "dinov3-ftv4-20261218"


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def main():
    if OUT.exists():
        for f in OUT.glob("*"):
            if f.name not in ("_part_vectors.npy", "_part_done.npy") and f.is_file():
                f.unlink()
    log("step1: reencode main index -> " + OUT.name)
    r = subprocess.run([PY, "-u", str(BASE / "reencode_index.py"),
                        "--src", str(SRC), "--out", str(OUT), "--ckpt", str(CKPT),
                        "--device", "cpu", "--batch", "4", "--workers", "6"],
                       cwd=str(BASE), stdout=open(BASE / "v4_reencode_main.log", "w", encoding="utf-8"),
                       stderr=subprocess.STDOUT)
    log(f"step1 exit {r.returncode}")
    if r.returncode != 0 or not (OUT / "vectors.npy").exists():
        try:
            for l in (BASE / "v4_reencode_main.log").read_text(encoding="utf-8", errors="ignore").splitlines()[-5:]:
                log("  " + l[:180])
        except Exception:
            pass
        sys.exit(1)

    mp = OUT / "meta.json"
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["version"] = VER
    meta["model"] = "dinov3-vitl16 + finetuned_gpu_best_v4.pt"
    meta["source_ckpt"] = "finetuned_gpu_best_v4.pt"
    meta["note"] = "v4 微调模型重编码（v3→v4）；颜色/纹理与模型无关已复制"
    mp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log("step2: meta version -> " + VER)

    # 颜色/纹理与模型无关：复制 v3 的
    for fn in ("color.npy", "color.meta.json"):
        if (SRC / fn).exists():
            shutil.copyfile(SRC / fn, OUT / fn)
    log("step2b: color.npy copied")

    log("step3: rebuild jst_multi with v4")
    r = subprocess.run([PY, "-u", str(BASE / "build_jst_multi.py"),
                        "--ckpt", str(CKPT), "--force",
                        "--out", str(OUT / "jst_multi.npz")],
                       cwd=str(BASE), stdout=open(BASE / "v4_reencode_jst.log", "w", encoding="utf-8"),
                       stderr=subprocess.STDOUT)
    log(f"step3 exit {r.returncode}")

    import numpy as np
    keys = json.loads((OUT / "keys.json").read_text(encoding="utf-8"))
    vecs = np.load(OUT / "vectors.npy", mmap_mode="r")
    norms = np.linalg.norm(np.asarray(vecs[:100], dtype="float32"), axis=1)
    ready = {
        "ok": bool(len(keys) == vecs.shape[0] and vecs.shape[1] == 1024 and np.isfinite(norms).all()),
        "keys": len(keys), "shape": list(vecs.shape), "version": VER,
        "jst_multi": (OUT / "jst_multi.npz").exists(),
        "texture": (OUT / "texture.npy").exists(),
        "color": (OUT / "color.npy").exists(),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (BASE / "v4_ready.json").write_text(json.dumps(ready, ensure_ascii=False, indent=1), encoding="utf-8")
    log("done: " + json.dumps(ready, ensure_ascii=False))
    if not ready["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
