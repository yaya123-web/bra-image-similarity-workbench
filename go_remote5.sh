#!/bin/bash
cd /home/ecs-user/work
IDX="-i https://mirrors.aliyun.com/pytorch-wheels/cu121/ --trusted-host mirrors.aliyun.com --extra-index-url http://mirrors.cloud.aliyuncs.com/pypi/simple/ --trusted-host mirrors.cloud.aliyuncs.com"
echo "[1/3] install torch cu121 $(date +%T)"
python3 -m pip install $IDX torch==2.5.1 2>&1 | tail -2
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" 2>&1 | tail -1
echo "[2/3] finetune $(date +%T)"
python3 -u finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
echo "ALL DONE $(date +%T)"
