"""Prepare reversible local features for a saved run; business records stay read-only."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import os
import numpy as np
from jst_local import path, silhouettes


class Builder:
    def __init__(self,root):
        self.root=root
        self.stats=Counter()
        self.failed=set()

    def prepare(self,urls,kind="patch"):
        import patch_match as pm
        pending=[]
        for url in dict.fromkeys(urls):
            if not url or url in self.failed: continue
            f=path(self.root,url,kind)
            if not f.exists(): pending.append(url)
        if not pending: return
        if kind=="patch":
            pm._encoder()
        path(self.root,pending[0],kind).parent.mkdir(parents=True,exist_ok=True)
        with ThreadPoolExecutor(max_workers=6) as ex:
            for i in range(0,len(pending),24):
                batch=pending[i:i+24]
                for url,data in zip(batch,ex.map(pm.fetch_image,batch)):
                    if not data:
                        self.failed.add(url)
                        self.stats["下载失败"]+=1
                        continue
                    try:
                        v=silhouettes(data) if kind=="shape" else pm.tokens_from_bytes(data)
                    except (ValueError,OSError):
                        v=None
                    if v is None:
                        self.stats["特征失败"]+=1
                        continue
                    f=path(self.root,url,kind)
                    tmp=f.with_suffix(".%d.tmp"%os.getpid())
                    with tmp.open("wb") as out:
                        np.save(out,v if kind=="shape" else v.astype("float16"),allow_pickle=False)
                    tmp.replace(f)
                    self.stats[kind]+=1
                if len(pending)>100 and i%240==0:
                    print(kind,min(i+24,len(pending)), "/",len(pending),flush=True)
