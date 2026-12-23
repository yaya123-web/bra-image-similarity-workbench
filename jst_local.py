"""Optional local retrieval. Build features offline, never fetch images in an API call."""
from pathlib import Path
from hashlib import sha256
import io
import numpy as np
from PIL import Image, ImageDraw


def silhouettes(data):
    """Find isolated, contrasting flat-lay tops with two straps on light backgrounds."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((320, 320))
    a = np.asarray(im)
    mask = (a.min(2) < 179) & (a.mean(2) < 198)
    h, w = mask.shape
    canvas = Image.fromarray(mask.astype("uint8"))
    result = []
    # Pillow floodfill avoids adding OpenCV or scipy to Windows installations.
    for y,x in zip(*np.where(mask & ~np.roll(mask,1,0) & ~np.roll(mask,1,1))):
        if canvas.getpixel((int(x),int(y))) != 1:
            continue
        ImageDraw.floodfill(canvas,(int(x),int(y)),2)
        part = np.asarray(canvas)==2
        canvas.paste(0,mask=Image.fromarray(part))
        yy,xx=np.where(part)
        if len(xx)<max(100,h*w*.003): continue
        l,r,t,b=xx.min(),xx.max()+1,yy.min(),yy.max()+1
        if min(l,t,w-r,h-b)<1 or not .64<(r-l)/(b-t)<1.65: continue
        m=np.asarray(Image.fromarray(part[t:b,l:r].astype("uint8")*255).resize((32,32)))>127
        if not (.34<m.mean()<.88 and m[18:27].mean()>.61): continue
        if m[1:7,13:19].mean()>.22 or min(m[1:7,:13].mean(),m[1:7,19:].mean())<.09: continue
        result.append((len(xx),m.flatten()))
    return np.array([m for _,m in sorted(result,key=lambda p:-p[0])[:3]],dtype=bool).reshape(-1,1024)


def path(root,url,kind):
    return Path(root)/"local_v1"/kind/(sha256(url.encode()).hexdigest()+".npy")


def read(root,url,kind):
    if not url: return None
    p=path(root,url,kind)
    if not p.exists(): return None
    try: return np.load(p,allow_pickle=False)
    except (ValueError,OSError): return None


def gallery(root, urls):
    masks, refs=[], []
    for url in dict.fromkeys(urls):
        m=read(root,url,"shape")
        if m is not None and len(m):
            masks.extend(m)
            refs.extend([url]*len(m))
    return np.asarray(masks,dtype=np.float32).reshape(-1,1024),refs


def shape_hits(root,url,bank):
    q=read(root,url,"shape")
    masks,refs=bank
    if q is None or not len(q) or not len(refs): return {}
    inter=q.astype("float32")@masks.T
    iou=(inter/np.maximum(1,q.sum(1)[:,None]+masks.sum(1)-inter)).max(0)
    hits={}
    for i in np.flatnonzero(iou>=.92):
        hits[refs[i]]=max(hits.get(refs[i],0),float(iou[i]))
    return hits


class Ranker:
    """Use raw styles to attach images; collapse shop aliases only in the final ranking."""
    def __init__(self,root,keys,indices,extras):
        self.root=root
        self.base=[keys[i].get("img_url") or "" for i in indices]
        bystyle={}
        self.mapping={}
        for c,i in enumerate(indices):
            k=keys[i]
            bystyle.setdefault(str(k.get("style_code") or k.get("source_key") or "").strip(),[]).append(c)
            if self.base[c]: self.mapping.setdefault(self.base[c],[]).append(c)
        for style,url in extras or []:
            if url and str(style).strip() in bystyle:
                self.mapping.setdefault(url,[]).extend(bystyle[str(style).strip()])
        self.bank=gallery(root,self.mapping)

    def rank(self,query,a,b,alt,ids,select,prepare=None):
        # Limit the influence of a single incidental high-scoring secondary image.
        scores=a.copy()
        urls={}
        for c,url in alt.items():
            if b[c]>a[c]:
                scores[c]=.35*a[c]+.65*b[c]
                urls[c]=url
        hits=shape_hits(self.root,query,self.bank)
        strong={}
        for url,overlap in hits.items():
            for c in self.mapping[url]:
                if overlap>strong.get(c,0):
                    strong[c]=overlap
                    urls[c]=url
                    scores[c]=a[c]
        # A strong contour can introduce candidates beyond the global shortlist.
        pool=select(scores,ids,24)
        pool=list(dict.fromkeys(pool+sorted(strong,key=strong.get,reverse=True)[:8]))
        if prepare: prepare([query]+[urls.get(c,self.base[c]) for c in pool])
        local={}
        q=read(self.root,query,"patch")
        if q is not None:
            from patch_match import mutual_ratio
            q=q.astype("float32")
            for c in pool:
                v=read(self.root,urls.get(c,self.base[c]),"patch")
                if v is not None and v.shape==q.shape:
                    local[c]=mutual_ratio(q,v.astype("float32"))
        if len(local)>=5:
            median=float(np.median(list(local.values())))
            for c,value in local.items():
                scores[c]+=np.clip((value-median)*.45,-.06,.06)
        for c in pool:
            if c in strong:
                scores[c]+=min(.14,(strong[c]-.92)*2)
        return np.minimum(scores,1.),urls,local,strong
