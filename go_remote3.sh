#!/bin/bash
cd /home/ecs-user/work
echo "[1/3] torch==2.5.1+cu121 from pytorch.org $(date +%T)"
python3 -m pip install --index-url https://download.pytorch.org/whl/cu121 --extra-index-url https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com torch==2.5.1+cu121 2>&1 | tail -3
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | tail -1
echo "[2/3] wheels from /home/ecs-user/wheels $(date +%T)"
python3 -m pip install --no-index --find-links=/home/ecs-user/wheels transformers pillow numpy modelscope 2>&1 | tail -2
echo "[3/3] finetune $(date +%T)"
python3 -u finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
echo "ALL DONE $(date +%T)"
