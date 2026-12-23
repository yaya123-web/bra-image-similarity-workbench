import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from io import BytesIO
from PIL import Image, ImageDraw
import numpy as np
import jst_local as L


class LocalTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root=Path(d.name)
        self.keys=[dict(style_code=str(i),img_url=str(i)) for i in range(30)]
        self.ids=[str(i) for i in range(30)]
        self.scores=np.linspace(.8,.7,30)
        self.select=lambda scores,ids,n:np.argsort(-scores)[:n].tolist()

    def store(self,url,kind,array):
        p=L.path(self.root,url,kind)
        p.parent.mkdir(parents=True,exist_ok=True)
        np.save(p,array)

    def test_small_inset(self):
        im=Image.new("RGB",(320,320),"white")
        d=ImageDraw.Draw(im)
        d.rectangle((20,70,70,99),fill="maroon")
        for x in (26,54):
            d.rectangle((x,49,x+8,75),fill="maroon")
        b=BytesIO()
        im.save(b,"PNG")
        masks=L.silhouettes(b.getvalue())
        self.assertEqual(len(masks),1)
        for url in ("q","alt"): self.store(url,"shape",masks)
        r=L.Ranker(self.root,self.keys,range(30),[("29","alt")])
        result,urls,_,strong=r.rank("q",self.scores,self.scores,{},self.ids,self.select)
        self.assertEqual(result.argmax(),29)
        self.assertEqual(urls[29],"alt")
        self.assertEqual(strong[29],1)

    def test_cached_details(self):
        r=L.Ranker(self.root,self.keys,range(30),[])
        self.assertFalse(r.rank("q",self.scores,self.scores,{},self.ids,self.select)[2])
        for i in ["q"]+self.ids[:12]:
            self.store(i,"patch",np.array([[.7 if i=="7" else .5]]))
        with patch.dict("sys.modules",{"patch_match":SimpleNamespace(mutual_ratio=lambda q,v:v.item())}):
            out,_,local,_=r.rank("q",self.scores,self.scores,{},self.ids,self.select)
        self.assertEqual(len(local),12)
        self.assertEqual(out.argmax(),7)
