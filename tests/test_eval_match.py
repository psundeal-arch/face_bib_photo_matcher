"""The evaluation harness, on a database where we know the right answer.

Two runners, photographed several times each, with their numbers read under
their faces: a face of one runner must bring back that runner.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import eval_match
import gallery_db
import index_db
from vector_store import VectorStore


def face(tag: str, angle: float) -> dict:
    """A face whose embedding sits at `angle` radians: near ones look alike."""
    vec = np.zeros(512, dtype=np.float32)
    vec[0] = float(np.cos(angle))
    vec[1] = float(np.sin(angle))
    return {
        "face_hash": f"hash-{tag}",
        "det_score": 0.9,
        "bbox": [10, 10, 60, 70],
        "embedding": vec.tolist(),
    }


class EvalFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        self.store = VectorStore(root / "embeddings.f32")

        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        self.event_id = index_db.upsert_event(conn, "Race Day")
        conn.execute(
            """INSERT INTO album (event_id, title, source_url, provider, report_file,
                                  scan_state)
               VALUES (?, 'A', 'u', 'google_photos', 'a.json', 'ready')""",
            (self.event_id,),
        )
        album_id = int(conn.execute("SELECT album_id FROM album").fetchone()[0])

        images = []
        # Runner 101 clusters near angle 0; runner 202 near angle 1.5 rad.
        for i, angle in enumerate((0.0, 0.05, 0.1, 0.08)):
            images.append(
                {
                    "source_url": f"https://x/a{i}",
                    "file_name": f"a{i}.jpg",
                    "width": 100,
                    "height": 100,
                    "faces": [dict(face(f"a{i}", angle), bib_numbers=[])],
                    "bib_numbers": [{"number": "101", "confidence": 0.9}],
                }
            )
        for i, angle in enumerate((1.5, 1.55, 1.52)):
            images.append(
                {
                    "source_url": f"https://x/b{i}",
                    "file_name": f"b{i}.jpg",
                    "width": 100,
                    "height": 100,
                    "faces": [dict(face(f"b{i}", angle), bib_numbers=[])],
                    "bib_numbers": [{"number": "202", "confidence": 0.9}],
                }
            )
        index_db.write_images(conn, self.store, album_id, images)

        # The number read under each face, which is the answer key.
        for row in conn.execute(
            """SELECT f.face_id, p.file_name FROM face f
                 JOIN photo p ON p.photo_id = f.photo_id"""
        ).fetchall():
            number = "101" if str(row["file_name"]).startswith("a") else "202"
            conn.execute(
                "INSERT INTO face_bib (face_id, number, confidence) VALUES (?, ?, 0.9)",
                (int(row["face_id"]), number),
            )
        conn.commit()
        self.conn = gallery_db.connect(self.db_path)
        self.addCleanup(self.conn.close)

    def run_eval(self, **kwargs):
        options = dict(
            top_k=20,
            threshold=1.0,
            min_support=2,
            min_confidence=0.5,
            limit=10,
            queries_per_number=1,
        )
        options.update(kwargs)
        return eval_match.evaluate(self.conn, self.store, self.event_id, **options)


class TestLabels(EvalFixture):
    def test_every_face_gets_the_number_read_under_it(self) -> None:
        labels = eval_match.face_labels(self.conn, self.event_id, 0.5)
        self.assertEqual(len(labels), 7)
        self.assertEqual({n for n, _ in labels.values()}, {"101", "202"})

    def test_a_weak_reading_leaves_the_face_unlabelled(self) -> None:
        self.assertEqual(eval_match.face_labels(self.conn, self.event_id, 0.95), {})

    def test_faces_group_by_number(self) -> None:
        groups = eval_match.group_by_number(
            eval_match.face_labels(self.conn, self.event_id, 0.5)
        )
        self.assertEqual({n: len(f) for n, f in groups.items()}, {"101": 4, "202": 3})


class TestScoring(EvalFixture):
    def test_a_runner_finds_their_own_photos(self) -> None:
        report = self.run_eval()
        self.assertEqual(report["summary"]["queries"], 2)
        self.assertEqual(report["summary"]["recall"], 1.0)
        self.assertEqual(report["summary"]["precision_at_20"], 1.0)
        self.assertEqual(report["summary"]["found_in_first_place"], 1.0)

    def test_a_strict_threshold_costs_recall_not_precision(self) -> None:
        report = self.run_eval(threshold=0.06)
        self.assertLess(report["summary"]["recall"], 1.0)
        self.assertEqual(report["summary"]["precision_at_20"], 1.0)

    def test_a_number_too_rare_to_check_is_skipped(self) -> None:
        report = self.run_eval(min_support=5)
        self.assertEqual(report["summary"]["numbers"], 0)
        self.assertEqual(report["summary"]["queries"], 0)

    def test_every_query_reports_what_it_did(self) -> None:
        row = self.run_eval()["queries"][0]
        for key in ("number", "positives", "retrieved", "recall", "precision_at_k",
                    "first_hit_rank", "search_ms"):
            self.assertIn(key, row)


class TestEventWithoutNumbers(unittest.TestCase):
    def test_such_an_event_is_refused_rather_than_scored(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = Path(tmp.name) / "index.db"
        conn = index_db.open_db(db_path)
        conn.execute(
            "INSERT INTO event (slug, label, bib_ocr_enabled) VALUES ('p', 'Picnic', 0)"
        )
        conn.commit()
        conn.close()

        code = eval_match.main(
            ["--event", "Picnic", "--db", str(db_path), "--vectors", str(Path(tmp.name) / "e.f32")]
        )
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
