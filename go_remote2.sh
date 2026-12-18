#!/bin/bash
cd /home/ecs-user/work
echo "[1/4] torch from pytorch.org $(date +%T)"
python3 -m pip install -q --index-url https://download.pytorch.org/whl/cu121 torch 2>&1 | tail -2
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "[2/4] other deps $(date +%T)"
python3 -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com transformers pillow numpy modelscope 2>&1 | tail -2
echo "[3/4] start finetune $(date +%T)"
python3 -u finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
echo "ALL DONE $(date +%T)"
