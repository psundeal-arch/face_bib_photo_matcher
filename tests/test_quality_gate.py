"""Clustering on the faces worth clustering, and hanging the rest on."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import build_person_index as bpi  # noqa: E402


def _unit(vec):
    vec = np.asarray(vec, dtype=np.float32)
    return vec / np.linalg.norm(vec)


# Embeddings are 512-dimensional in life. The dimension matters to these
# tests: in a low one, two directions drawn at random are close by accident,
# and a stranger would look like a match.
DIM = 128


def _person(seed, n, jitter=0.05):
    """n faces of one person: nearly the same direction, slightly apart."""
    rng = np.random.default_rng(seed)
    base = _unit(rng.normal(size=DIM))
    return [_unit(base + rng.normal(scale=jitter, size=DIM)) for _ in range(n)]


class TestTheQualityGate(unittest.TestCase):
    def build(self, vectors, sharpness_values, **kw):
        faces = [
            {"source_url": f"u{i}", "face_hash": f"h{i}", "det_score": 0.9}
            for i in range(len(vectors))
        ]
        sharpness = {
            (f["source_url"], f["face_hash"]): value
            for f, value in zip(faces, sharpness_values)
            if value is not None
        }
        labels, stats = bpi.cluster_with_quality_gate(
            faces, np.vstack(vectors), cosine_min=kw.get("cosine_min", 0.5),
            min_samples=kw.get("min_samples", 2), sharpness=sharpness,
            min_sharpness=kw.get("min_sharpness", 10.0),
            attach_min=kw.get("attach_min", 0.55),
        )
        return faces, labels, stats

    def test_weak_faces_cannot_gather_into_a_person_of_their_own(self) -> None:
        """The failure this was built for: faces on a projection screen are
        weak, weak vectors resemble one another, and they had gathered into
        one 1,674-face 'person' who was nobody."""
        good = _person(1, 6)
        screen = _person(2, 8)  # alike enough to cluster, if they were let to
        _, labels, stats = self.build(good + screen, [120.0] * 6 + [2.0] * 8)

        self.assertEqual(stats["strong"], 6)
        self.assertEqual(stats["weak"], 8)
        self.assertEqual(len(set(int(v) for v in labels[:6])), 1)
        self.assertTrue(all(int(v) == -1 for v in labels[6:]),
                        "the weak faces must not have become a person")

    def test_a_weak_face_still_joins_the_person_it_plainly_is(self) -> None:
        person = _person(3, 5)
        theirs_but_blurred = _unit(person[0] + np.random.default_rng(9).normal(scale=0.09, size=DIM))
        _, labels, stats = self.build(
            person + [theirs_but_blurred], [120.0] * 5 + [1.0])
        self.assertEqual(stats["attached"], 1)
        self.assertEqual(int(labels[-1]), int(labels[0]))

    def test_a_weak_face_that_belongs_to_nobody_is_left_out(self) -> None:
        person = _person(4, 5)
        stranger = _person(55, 1)[0]
        _, labels, stats = self.build(person + [stranger], [120.0] * 5 + [1.0])
        self.assertEqual(stats["left_out"], 1)
        self.assertEqual(int(labels[-1]), -1)

    def test_a_face_nobody_measured_clusters_as_it_always_did(self) -> None:
        """Every other event's faces have no measurement, and must behave
        exactly as they did before the gate existed."""
        person = _person(6, 5)
        _, labels, stats = self.build(person, [None] * 5)
        self.assertEqual(stats["weak"], 0)
        self.assertEqual(len(set(int(v) for v in labels)), 1)

    def test_with_nothing_strong_enough_nobody_is_invented(self) -> None:
        _, labels, stats = self.build(_person(7, 6), [1.0] * 6)
        self.assertEqual(stats["strong"], 0)
        self.assertTrue(all(int(v) == -1 for v in labels))


class TestWhatTheGateIsToldAboutEachFace(unittest.TestCase):
    def test_the_measurements_are_read_back_keyed_by_photograph_and_face(self) -> None:
        import sqlite3
        import tempfile

        import index_db

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "index.db"
            conn = index_db.open_db(db_path)
            _event, album_id = index_db.ensure_scan_album(conn, "Gala", "reports/g.json")
            conn.execute(
                "INSERT INTO photo (album_id, source_url, file_name) VALUES (?, ?, ?)",
                (album_id, "https://lh3/pw/one", "one.jpg"))
            photo_id = conn.execute("SELECT photo_id FROM photo").fetchone()[0]
            conn.executemany(
                "INSERT INTO face (photo_id, face_hash, det_score, sharpness) VALUES (?, ?, ?, ?)",
                [(photo_id, "aaa", 0.9, 140.0), (photo_id, "bbb", 0.9, 2.5),
                 (photo_id, "ccc", 0.9, None)])
            conn.commit()
            conn.close()

            found = bpi.load_sharpness(db_path)

        self.assertEqual(found[("https://lh3/pw/one", "aaa")], 140.0)
        self.assertEqual(found[("https://lh3/pw/one", "bbb")], 2.5)
        self.assertNotIn(("https://lh3/pw/one", "ccc"), found,
                         "a face nobody measured must not be reported as weak")
