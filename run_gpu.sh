#!/bin/bash
set -e
pip install -q torch --index-url https://download.pytorch.org/whl/cu121 2>/dev/null || pip install -q torch
pip install -q transformers pillow numpy modelscope
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python finetune_gpu.py --epochs 8 --batch 64 --k 24 --lr 1e-5
