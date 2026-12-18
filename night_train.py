# -*- coding: utf-8 -*-
"""夜间 CPU 续训启动器：读 pairs_v3.csv，内存不够自动降配重试，逐轮保存防丢。

用法：python night_train.py [pairs_v3.csv]
产物：finetuned_gpu_best_v3.pt（只有比初始权重好才会写）+ night_train.log
"""
import subprocess
import sys
import time
from pathlib import Path

import psutil

BASE = Path(__file__).resolve().parent
LOG = BASE / "night_train.log"
PY = sys.executable


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def wait_mem(need_gb: float, max_wait_s: int = 600) -> float:
    """等可用内存到 need_gb，最多等 max_wait_s 秒；返回最后看到的可用内存。"""
    t0 = time.time()
    while True:
        avail = psutil.virtual_memory().available / 1e9
        if avail >= need_gb or time.time() - t0 > max_wait_s:
            return avail
        time.sleep(20)


def main() -> None:
    pairs = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE / "pairs_v3.csv"
    if not pairs.exists():
        print(f"缺训练集：{pairs}（先跑 rebuild_train_pairs.py）")
        sys.exit(2)
    with open(pairs, encoding="utf-8") as f:
        n = max(0, sum(1 for _ in f) - 1)
    if n < 20:
        print(f"训练集只有 {n} 对，太少，放弃（至少 20 对）")
        sys.exit(2)

    out_name = "finetuned_gpu_best_v3.pt"
    out_path = BASE / out_name
    if out_path.exists():
        out_path.unlink()  # 旧的 v3 不算数

    # 从大到小试三档；内存不够就降层数/批大小（batch 至少 2，InfoNCE 需要批内负样本）
    configs = [
        {"k": 4, "batch": 2, "threads": 8, "need_gb": 3.5},
        {"k": 2, "batch": 2, "threads": 6, "need_gb": 2.8},
        {"k": 1, "batch": 2, "threads": 4, "need_gb": 2.2},
    ]
    for i, cfg in enumerate(configs):
        avail = wait_mem(cfg["need_gb"])
        log(f"尝试第 {i+1} 档：k={cfg['k']} batch={cfg['batch']} threads={cfg['threads']} | 可用内存 {avail:.2f}GB | 训练对 {n}")
        if avail < cfg["need_gb"]:
            log(f"  可用内存不足（需 {cfg['need_gb']}GB），跳过这一档")
            continue
        run_log = BASE / f"night_train_try{i+1}.log"
        cmd = [PY, "-u", str(BASE / "finetune_gpu.py"),
               "--data", str(pairs),
               "--init-ckpt", str(BASE / "finetuned_gpu_best.pt"),
               "--device", "cpu", "--threads", str(cfg["threads"]),
               "--epochs", "4", "--batch", str(cfg["batch"]), "--k", str(cfg["k"]),
               "--lr", "5e-6", "--patience", "1", "--out", out_name]
        log("  cmd: " + " ".join(cmd))
        with open(run_log, "w", encoding="utf-8") as f:
            p = subprocess.run(cmd, cwd=str(BASE), stdout=f, stderr=subprocess.STDOUT)
        rc = p.returncode
        log(f"  exit code {rc}")
        if rc == 0 and out_path.exists():
            log(f"成功 -> {out_name}")
            return
        # 失败时打印最后几行便于排查
        try:
            lines = (BASE / run_log).read_text(encoding="utf-8", errors="ignore").splitlines()
            for l in lines[-4:]:
                log("    " + l[:160])
        except Exception:
            pass
        if rc == 0 and not out_path.exists():
            log("  跑完了但没有产出 v3（验证 AUC 没超过训练前），视为结束，不再重试")
            return
        time.sleep(5)
    log("所有档位都失败（多半是内存不足）——建议关掉钉钉/浏览器后手动再跑一次")


if __name__ == "__main__":
    main()
