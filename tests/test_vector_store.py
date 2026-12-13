import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from vector_store import VectorStore, VectorStoreError, l2_normalize  # noqa: E402

DIM = 8


def vectors(n, seed=0):
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal((n, DIM)).astype(np.float32))


class TestVectorStore(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.store = VectorStore(Path(self.tmp.name) / "embeddings.f32", dim=DIM)

    def test_append_hands_out_contiguous_blocks(self) -> None:
        """Row numbers are a database column, so they must never shift."""
        first = self.store.append(vectors(3, seed=1))
        second = self.store.append(vectors(2, seed=2))

        self.assertEqual(first, (0, 3))
        self.assertEqual(second, (3, 5))
        self.assertEqual(self.store.rows, 5)

    def test_roundtrip_preserves_vectors(self) -> None:
        data = vectors(4, seed=3)
        self.store.append(data)

        np.testing.assert_allclose(self.store.read(2), data[2], rtol=1e-6)
        np.testing.assert_allclose(self.store.read([0, 3]), data[[0, 3]], rtol=1e-6)

    def test_search_finds_the_stored_vector_first(self) -> None:
        data = vectors(50, seed=4)
        self.store.append(data)

        hits = self.store.search(data[17], top_k=3)

        self.assertEqual(hits[0][0], 17)
        self.assertAlmostEqual(hits[0][1], 1.0, places=5)
        self.assertGreater(hits[0][1], hits[1][1])

    def test_search_within_a_block_returns_real_row_numbers(self) -> None:
        data = vectors(30, seed=5)
        self.store.append(data)

        hits = self.store.search(data[20], top_k=2, rows=(15, 25))

        self.assertEqual(hits[0][0], 20)
        self.assertTrue(all(15 <= row < 25 for row, _ in hits))

    def test_search_by_explicit_rows(self) -> None:
        data = vectors(20, seed=6)
        self.store.append(data)

        hits = self.store.search(data[7], top_k=5, rows=[3, 7, 11])

        self.assertEqual(hits[0][0], 7)
        self.assertEqual({row for row, _ in hits}, {3, 7, 11})

    def test_several_queries_become_one_centroid(self) -> None:
        """A visitor's handful of selfies is one query, not several."""
        data = vectors(10, seed=7)
        self.store.append(data)
        pair = data[[2, 3]]

        hits = self.store.search(pair, top_k=2)

        self.assertEqual({row for row, _ in hits}, {2, 3})

    def test_unnormalized_input_is_normalized_on_the_way_in(self) -> None:
        self.store.append(vectors(1, seed=8) * 17.0)

        self.assertAlmostEqual(float(np.linalg.norm(self.store.read(0))), 1.0, places=5)

    def test_truncate_drops_the_orphan_tail(self) -> None:
        """Recovery after a scan died between writing vectors and committing rows."""
        self.store.append(vectors(5, seed=9))

        dropped = self.store.truncate(3)

        self.assertEqual(dropped, 2)
        self.assertEqual(self.store.rows, 3)
        self.assertEqual(self.store.meta()["rows"], 3)

    def test_truncate_cannot_grow(self) -> None:
        self.store.append(vectors(2, seed=10))
        with self.assertRaises(VectorStoreError):
            self.store.truncate(5)

    def test_wrong_dimension_is_refused(self) -> None:
        with self.assertRaises(VectorStoreError):
            self.store.append(np.ones((1, DIM + 1), dtype=np.float32))

    def test_model_name_cannot_change_under_existing_vectors(self) -> None:
        """Embeddings from two models are not comparable; mixing them is silent nonsense."""
        self.store.set_model("buffalo_l")
        self.store.append(vectors(2, seed=11))

        with self.assertRaises(VectorStoreError):
            self.store.set_model("antelopev2")

    def test_empty_store_searches_without_error(self) -> None:
        self.assertEqual(self.store.search(vectors(1)[0]), [])
        self.assertEqual(self.store.rows, 0)

    def test_a_reopened_store_sees_what_was_written(self) -> None:
        self.store.append(vectors(4, seed=12))

        reopened = VectorStore(self.store.path, dim=DIM)

        self.assertEqual(reopened.rows, 4)
        self.assertTrue(reopened.verify()["consistent"])


if __name__ == "__main__":
    unittest.main()
