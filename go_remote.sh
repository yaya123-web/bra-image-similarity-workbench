#!/bin/bash
cd /home/ecs-user/work
echo "[1/3] pip install (aliyun mirror) $(date +%T)"
python3 -m pip install -q -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com torch transformers pillow numpy modelscope 2>&1 | tail -3
python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "[2/3] waiting for gpu driver $(date +%T)"
for i in $(seq 1 180); do command -v nvidia-smi >/dev/null 2>&1 && break; sleep 10; done
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "[3/3] start finetune $(date +%T)"
python3 -u finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
echo "ALL DONE $(date +%T)"
