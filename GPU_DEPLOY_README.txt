GPU 微调包 · 使用说明
======================

包内文件
  finetune_gpu.py    GPU 版 DINOv3 对比学习微调（InfoNCE，全模型可解冻）
  gpu_pairs.csv      1063 对人工判定（a=市场图 b=我店图 label=same/diff）
  run_gpu.sh         一键安装依赖 + 运行

云端操作（Ubuntu 22.04 + 自动 GPU 驱动，A10 24G）
  1. 上传本目录到 /root/work/ 并解压
  2. cd /root/work && bash run_gpu.sh
  3. 约 5~15 分钟跑完（取图 2~3 分钟 + 每轮几十秒）
  4. 结果看最后一行 "训前 X -> 最佳 Y"，权重存 finetuned_gpu_best.pt
  5. 把 finetuned_gpu_best.pt 下载回本地
  6. 释放实例（阿里云控制台 → 实例 → 释放设置 → 立即释放，否则继续计费）

可调参数
  --epochs 8        轮数
  --batch 64        批大小（显存不足改 32）
  --k 24            解冻最后 k 层；24=全模型；只训最后几层用 --k 4
  --lr 1e-5         学习率（全模型 1e-5；只训最后几层可 3e-5）
  --limit 0         限制样本数（调试用）

模型从哪来
  优先用本地 ~/.cache/modelscope/.../facebook--dinov3-vitl16-pretrain-lvd1689m，
  没有则从 ModelScope 自动下载（facebook/dinov3-vitl16-pretrain-lvd1689m）。

注意
  - 图片从 URL 现下（淘宝图床），云端需要外网。
  - 1063 对里只有 225 对同款；全模型微调容易过拟合，建议看验证 AUC 早停。
  - 现有本地 CPU 跑一轮 InfoNCE 的结果也会同步给你，先对比再决定是否上云。
