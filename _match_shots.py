# -*- coding: utf-8 -*-
"""把用户给的 6 张截图编码，在索引里找最近的款（确认对应哪两条记录）。"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import server as S  # noqa: E402

imgs = {
    "A1_都市丽人": r"C:\Users\HZ\.workbuddy\clipboard-images\clipboard-2026-12-16T08-23-15-073Z-fa28dcd7.jpg",
    "A2_猫人": r"C:\Users\HZ\AppData\Roaming\DingTalk\84d8f1379cca72236951_v3\ImageFiles\97\lQLPKcyaYv54jD3NBQDNA8CwQppkPPObqqUK8RXtloe3AA_960_1280.png",
    "B1_都市丽人": r"C:\Users\HZ\.workbuddy\clipboard-images\clipboard-2026-12-16T08-23-15-081Z-c80d17df.jpg",
    "B2_猫人": r"C:\Users\HZ\AppData\Roaming\DingTalk\84d8f1379cca72236951_v3\ImageFiles\42\lQLPKG0Qy56Joz3NBQDNA8CwqRk8L7A17D0K8RZsySfjAA_960_1280.png",
    "C1_SecretWorld": r"C:\Users\HZ\.workbuddy\clipboard-images\clipboard-2026-12-16T08-23-15-083Z-27150755.jpg",
    "C2_猫人": r"C:\Users\HZ\AppData\Roaming\DingTalk\84d8f1379cca72236951_v3\ImageFiles\55\lQLPKHoFuOU8yJ3NA-jNAu6wI9_HMv1C_oUK8RrLfhA7AA_750_1000.png",
}

from build_index_dinov3 import DinoV3Encoder  # noqa: E402

enc = DinoV3Encoder("cpu", 8)
idx = S.load_index()
V = idx["vectors"]; keys = idx["keys"]

for name, path in imgs.items():
    im = Image.open(path).convert("RGB").resize((224, 224))
    v = enc.encode([im])[0]
    sims = V @ v
    top = np.argsort(-sims)[:5]
    print("==", name)
    for i in top:
        k = keys[i]
        print("   %.3f %-8s %s | %s" % (sims[i], k.get("source_type"), str(k.get("source_key"))[:26], (k.get("item_name") or k.get("style_code") or "")[:34]))
