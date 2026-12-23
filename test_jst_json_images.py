import unittest
from unittest.mock import MagicMock, patch
import jst_image_fallback as jf
import jst_fallback_collect as jc

A, B = "https://cdn.example/a.jpg", "https://cdn.example/b.jpg"

class TestImages(unittest.TestCase):
    def test_precedence(self):
        self.assertEqual(jf.primary_image_url(A, None, {"PIC": B}), (A, "pic"))

    def test_json(self):
        for empty in (None, "", "  ", "null", "NULL"):
            self.assertEqual(jf.primary_image_url(empty, None, '{"PIC":"https://cdn.example/b.jpg"}'), (B,"item_json.pic"))

    def test_empty(self):
        for obj in ('{"pic":null}', '{"pic":"null"}', "broken", {"skus":3}):
            self.assertEqual(jf.primary_image_url(None, None, obj), (None,None))

    def test_nested(self):
        self.assertEqual(list(jf.iter_image_urls(None,None,{"pic":None,"SKUS":[{"PIC":A},{"pic":A}]})), [(A,"item_json.skus[].pic")])

    @patch.object(jc, "_conn")
    def test_rows(self, connect):
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchall.return_value = [
            dict(i_id="MRZH982",item_json={"pic":None}),
            dict(i_id="MRZH982",item_json={"PIC":A}),
            dict(i_id="GJZH982",item_json={"pic":A}),
            dict(i_id="GJZH982",pic=B),
            dict(i_id="existing",item_json={"pic":A}),
        ]
        data = jc.collect_primary_for_missing({"existing"})
        self.assertEqual([(x["source_key"],x["img_url"]) for x in data],[("MRZH982",A),("GJZH982",B)])
        self.assertNotIn("item_json LIKE",cur.execute.call_args.args[0])

    @patch.object(jc, "_conn")
    def test_extra(self,connect):
        cur = connect.return_value.cursor.return_value.__enter__.return_value
        cur.fetchall.side_effect = [[],[dict(i_id="MRZH982文胸",item_json={"PIC":A})]]
        data,_ = jc.collect_fallback_urls()
        self.assertEqual(data["MRZH982"][0]["img_url"],A)

if __name__=="__main__":
    unittest.main()
