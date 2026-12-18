# -*- coding: utf-8 -*-
"""按文档的「文胸判别区=罩杯纹理区 60%宽×55%高，中央锚定」重测。

之前 B 方案按上/中/下三带分区失败（AUC 0.803→0.784）。
文档说明文胸的判别点是「罩杯纹理区」——60%宽 × 55%高，中央锚定。
这次按文档方法裁判别区，对撞整图。
"""
from __future__ import annotations
import os,sys,json,random
os.environ["HF_HUB_OFFLINE"]="1"
sys.path.insert(0,".")
import numpy as np,torch
from PIL import Image
from transformers import AutoImageProcessor,Dinov2Model
import calib_cradio as cc

cfg=__import__('yaml').safe_load(open('config.yaml',encoding='utf-8'))['mysql']
import pymysql
c=pymysql.connect(host=cfg['host'],port=int(cfg.get('port',3306)),user=cfg['user'],password=cfg['password'],charset='utf8mb4',cursorclass=pymysql.cursors.DictCursor)
with c.cursor() as cur:
    cur.execute("""SELECT market_img_url,own_img_url,verdict FROM yingd.selection_calib_pairs
                   WHERE verdict IS NOT NULL AND market_img_url IS NOT NULL AND own_img_url IS NOT NULL""")
    rows=cur.fetchall()
c.close()
random.seed(42);random.shuffle(rows);rows=rows[:80]
y=np.array([1 if r['verdict']=='same' else 0 for r in rows])

model=Dinov2Model.from_pretrained('facebook/dinov2-base').eval()
proc=AutoImageProcessor.from_pretrained('facebook/dinov2-base')
def enc(im):
    with torch.no_grad():
        x=proc(images=[im.resize((256,256))],return_tensors='pt')['pixel_values']
        f=model(x).last_hidden_state[:,1:,:].mean(dim=1)
        return (f/f.norm(p=2,dim=-1,keepdim=True)).numpy()[0].astype('float32')
def cup_zone(im):
    """文档方法：60%宽 × 55%高，中央锚定（从顶部起算）"""
    w,h=im.size
    cw,ch=int(w*0.60),int(h*0.55)
    x1=(w-cw)//2; y1=0  # 中央锚定，纵向从顶部起
    return im.crop((x1,y1,x1+cw,y1+ch))
def auc(s,yy):
    p=[a for a,l in zip(s,yy) if l==1];n=[a for a,l in zip(s,yy) if l==0]
    return sum(1 for a in p for b in n if a>b)/max(1,len(p)*len(n))

s_full=[];s_cup=[]
for i,r in enumerate(rows):
    try:
        m=cc.fetch(r['market_img_url']);o=cc.fetch(r['own_img_url'])
        s_full.append(float(enc(m)@enc(o)))
        s_cup.append(float(enc(cup_zone(m))@enc(cup_zone(o))))
    except: pass
yy=y[:len(s_full)]
print(f'样本 {len(yy)}')
print(f'整图      AUC={auc(s_full,yy):.4f}')
print(f'罩杯判别区 AUC={auc(s_cup,yy):.4f}')
