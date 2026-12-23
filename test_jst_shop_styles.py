"""Exercise retrieval using a temporary configuration, no database or remote calls."""
import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import numpy as np


class ShopStyles(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        shutil.copy(Path(__file__).with_name("server.py"), root / "server.py")
        (root / "config.yaml").write_text("mysql: {host: invalid}\n", encoding="utf8")
        spec = importlib.util.spec_from_file_location("shop_test_server", root / "server.py")
        s = self.s = importlib.util.module_from_spec(spec)
        mods = patch.dict(sys.modules, {"shop_test_server": s, "pymysql": MagicMock(),
            "patch_match": None, "radio_rerank": None, "metric_judge": None,
            "same_predict": None, "jst_pool": None})
        mods.start()
        self.addCleanup(mods.stop)
        spec.loader.exec_module(s)
        s.tx = MagicMock()
        s.log_action = MagicMock()
        s.own_shop_list = lambda: []
        s.load_opp_verdicts = lambda user: {}
        s.jst_pics = lambda: {}
        s.jst_multi_index = lambda: (None, None)
        keys = [dict(source_type="comp", source_key="q", img_url="")]
        for st, codes in (("ods", list("AABCDE")), ("jst",
             ["MRZH982"]*22 + ["GJZH982", "LSZH982", "ZH982红色", "LSZH982红品", "ZH982A", "ZH982-2"])):
            for i,code in enumerate(codes):
                keys.append(dict(source_type=st, source_key=code+str(i), item_id=code,
                    style_code=code if st=="jst" else None, item_name="test", shop_name="shop",
                    img_url="https://example.org/"+str(i)))
        scores = np.array([1.] + [.5]*6 + [.87]*22 + [.89,.95,.8,.79,.7,.6])
        vec = np.stack([scores, np.sqrt(1-scores**2)], axis=1)
        s.load_index = lambda: dict(keys=keys, vectors=vec, meta={})
        s.pick_market_hot = lambda *args: [dict(source_type="comp", source_key="q", item_id="q",
            shop_name="ref", title="sample", img_url="", price=10, sales=100, rank_no=1, hot_reason="test")]

    def test_prefix(self):
        for suffix in ("", "红色", "红品", "-1", "A", "1"):
            for prefix in ("", "MR", "GJ", "LS"):
                self.assertEqual(self.s.jst_identity(dict(style_code=prefix+"ZH982"+suffix)), "ZH982"+suffix)
        self.assertEqual(self.s.jst_identity(dict(style_code="XXZH982")), "XXZH982")
        self.assertEqual(self.s.jst_identity(dict(style_code="下架LSZH982")), "")

    def test_scan(self):
        s = self.s
        s.scan_opportunities(s.ScanBody(own_shops=[]),SimpleNamespace(owner_id="x"))
        payload = s.tx.return_value.__enter__.return_value.cursor.return_value.__enter__.return_value.executemany.call_args.args[1][0]
        self.assertEqual(len(json.loads(payload[20])),5)
        self.check_result(json.loads(payload[28]))

    def check_result(self, hits):
        self.assertEqual([h["style_code"] for h in hits],["ZH982","ZH982红色","ZH982红品","ZH982A","ZH982-2"])
        self.assertEqual(hits[0]["raw_style_code"],"LSZH982")
        self.assertTrue(hits[0]["img_url"].endswith("/23"))

    def test_retrieve(self):
        q = SimpleNamespace(source_type="comp", source_key="q")
        result = self.s.calib_retrieve(SimpleNamespace(query=q), None)
        self.check_result(result["jst"])
        self.assertEqual(len(result["own"]),5)

    def test_refresh(self):
        root = Path(self.s.__file__).parent
        src = Path(__file__).with_name("daily_update.py")
        spec = importlib.util.spec_from_file_location("test_update",src)
        d = importlib.util.module_from_spec(spec)
        bi = MagicMock()
        with patch.dict(sys.modules, {"build_index":bi, "build_texture":MagicMock()}):
            spec.loader.exec_module(d)
        d.active_index_dir = lambda: root
        def item(code,url):
            return dict(source_type="jst",source_key=code,img_url=url)
        bi.key_of = lambda k:k["source_key"]
        bi.collect_sources.return_value = [item("MR1","new"),item("GJ2","missing"),item("LS3","added")]
        bi.fetch_and_gate.side_effect = lambda it: (None if it["img_url"]=="missing" else b"x","digest",(2,2),"")
        d.load_ft_encoder = lambda _: SimpleNamespace(encode=lambda images:np.ones((len(images),2)))
        d.color_feat = lambda _: np.ones(18)
        d.bt.LBP_BINS=3
        d.bt.one=lambda _:np.ones(3)
        (root/"keys.json").write_text(json.dumps([item("MR1","old"),item("GJ2","keep")]))
        (root/"meta.json").write_text("{}")
        for f,n in [("vectors",2),("texture",3),("color",18)]:
            np.save(root/(f+".npy"), np.zeros((2,n)))
        d.step_index("",["jst"],0)
        self.assertEqual([k["img_url"] for k in json.loads((root/"keys.json").read_text())],["new","keep","added"])
        for f in ("vectors","texture","color"):
            self.assertEqual(np.load(root/(f+".npy"))[:,0].tolist(),[1,0,1])
