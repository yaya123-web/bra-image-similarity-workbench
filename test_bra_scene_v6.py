import unittest
import numpy as np
from bra_scene_v6 import search, ranks, unit


class TestRetrieval(unittest.TestCase):
    def test_winning_view_and_duplicate_styles(self):
        rows = search([1, 0], [[0, 1], [1, 1], [-1, 0]], ["a", "a", "b"],
                      [[2, 0]], [0], np.eye(2))
        self.assertEqual(rows, [("a", 1., 0, 0), ("b", -1., 2, -1)])

    def test_tied_styles(self):
        r = ranks(np.array([[.9, .9, .7, .7]]), np.array(list("aabc")),
                  np.array([[False, False, False, True]]))
        self.assertEqual(r.tolist(), [2])

    def test_corrupt_embeddings(self):
        for x in ([[0, 0]], [[np.nan, 1]]):
            with self.assertRaises(ValueError):
                unit(x)

    def test_bad_owner(self):
        with self.assertRaises(ValueError):
            search([1, 0], [[0, 1]], ["a"], [[1, 0]], [-1], np.eye(2))


if __name__ == "__main__":
    unittest.main()
