import unittest

import numpy as np

from src.dl_retrieval.hybrid import (
    minmax_normalize,
    weighted_fusion,
    scores_to_ranks,
    reciprocal_rank_fusion,
)
from src.dl_retrieval.hybrid_extended import aggregate_pages


class HybridTests(unittest.TestCase):

    def setUp(self):
        self.bm25 = np.array([[15., 8., 2.]])
        self.bge = np.array([[0.65, 0.92, 0.40]])

    def test_minmax_normalization(self):
        scores = np.array([
            [0., 5., 10.],
            [10., 20., 30.],
        ])

        expected = np.array([
            [0., 0.5, 1.],
            [0., 0.5, 1.],
        ])

        np.testing.assert_allclose(
            minmax_normalize(scores),
            expected,
        )

    def test_constant_scores(self):
        scores = np.array([[5., 5., 5.]])

        np.testing.assert_allclose(
            minmax_normalize(scores),
            np.zeros_like(scores),
        )

    def test_weighted_fusion_endpoints(self):
        np.testing.assert_allclose(
            weighted_fusion(self.bm25, self.bge, 0),
            minmax_normalize(self.bm25),
        )

        np.testing.assert_allclose(
            weighted_fusion(self.bm25, self.bge, 1),
            minmax_normalize(self.bge),
        )

    def test_weighted_fusion(self):
        expected = [[0.7403846154, 0.7307692308, 0.]]

        np.testing.assert_allclose(
            weighted_fusion(self.bm25, self.bge, 0.5),
            expected,
        )

    def test_invalid_alpha(self):
        for alpha in [-0.1, 1.1]:
            with self.assertRaises(ValueError):
                weighted_fusion(self.bm25, self.bge, alpha)

    def test_shape_mismatch(self):
        with self.assertRaises(ValueError):
            weighted_fusion(self.bm25, self.bge[:, :2])

    def test_ranks(self):
        np.testing.assert_allclose(
            scores_to_ranks(self.bge),
            [[2., 1., 3.]],
        )

    def test_tied_ranks(self):
        np.testing.assert_allclose(
            scores_to_ranks(np.array([[5., 5., 1.]])),
            [[1.5, 1.5, 3.]],
        )

    def test_rrf(self):
        expected = [[
            1 / 61 + 1 / 62,
            1 / 62 + 1 / 61,
            2 / 63,
        ]]

        np.testing.assert_allclose(
            reciprocal_rank_fusion(
                self.bm25, self.bge, k=60
            ),
            expected,
        )

    def test_invalid_k(self):
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion(
                self.bm25, self.bge, k=0
            )

    def test_page_aggregation(self):
        scores = np.array([
            [0.2, 0.9, 0.5, 0.7],
            [0.8, 0.1, 0.3, 0.4],
        ])

        inverse = np.array([0, 0, 1, 1])

        expected = np.array([
            [0.9, 0.7],
            [0.8, 0.4],
        ])

        np.testing.assert_allclose(
            aggregate_pages(scores, inverse, 2),
            expected,
        )


if __name__ == "__main__":
    unittest.main()
