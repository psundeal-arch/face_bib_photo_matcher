import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import index_db  # noqa: E402
from vector_store import VectorStore  # noqa: E402

DIM = 8


def embedding(seed: int):
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [round(float(v), 6) for v in vec]


def face(seed: int, bbox=(10, 20, 60, 80), bibs=None):
    entry = {
        "face_id": f"face_{seed:04d}",
        "face_hash": f"hash{seed}",
        "det_score": 0.9,
        "bbox": list(bbox),
        "embedding": embedding(seed),
    }
    if bibs:
        entry["bib_numbers_near_face"] = bibs
    return entry


def report(album_title="Album", images=None):
    return {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "album": {"album_title": album_title, "album_url": "https://photos.app.goo.gl/x"},
        "images": images or [],
    }


def image(index: int, faces=None, bibs=None, name=None):
    return {
        "status": "ok",
        "source_url": f"https://lh3.googleusercontent.com/pw/AP1Gcz{index}",
        "file_name": name or f"IMG_{index}.JPG",
        "width": 2400,
        "height": 1600,
        "media_index": index,
        "faces": faces or [],
        "bib_numbers": bibs or [],
    }


class IndexDbTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reports = self.root / "reports_test_race"
        self.reports.mkdir()
        self.conn = index_db.open_db(self.root / "index.db")
        self.addCleanup(self.conn.close)
        self.store = VectorStore(self.root / "embeddings.f32", dim=DIM)

    def write_report(self, name: str, payload) -> Path:
        path = self.reports / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def ingest(self, **kwargs):
        return index_db.ingest_dir(
            self.conn, self.store, self.reports, event_label="Test Race", verbose=False, **kwargs
        )

    def scalar(self, sql, *params):
        return self.conn.execute(sql, params).fetchone()[0]


class TestIngest(IndexDbTestCase):
    def test_imports_photos_faces_and_bib_reads(self) -> None:
        self.write_report(
            "race.json",
            report(
                images=[
                    image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8,
                                                   "label": "MASTER", "dx": -0.3}])]),
                    image(2, faces=[face(2), face(3)], bibs=[{"number": "122", "confidence": 0.7}]),
                ]
            ),
        )

        totals = self.ingest()

        self.assertEqual((totals["photos_new"], totals["faces_new"]), (2, 3))
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo"), 2)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face"), 3)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face_bib"), 1)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo_bib"), 1)
        self.assertEqual(self.store.rows, 3)

    def test_face_rows_point_at_their_own_embedding(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(11), face(12)])]))
        self.ingest()

        for row in self.conn.execute("SELECT face_hash, emb_row FROM face"):
            seed = int(str(row["face_hash"]).removeprefix("hash"))
            stored = self.store.read(int(row["emb_row"]))
            np.testing.assert_allclose(stored, np.array(embedding(seed)), atol=1e-6)

    def test_reingest_changes_nothing(self) -> None:
        """A re-scan must not duplicate rows or move embedding row numbers."""
        self.write_report("race.json", report(images=[image(1, faces=[face(1), face(2)])]))
        self.ingest()
        before = self.conn.execute("SELECT face_hash, emb_row FROM face ORDER BY face_id").fetchall()

        totals = self.ingest()

        after = self.conn.execute("SELECT face_hash, emb_row FROM face ORDER BY face_id").fetchall()
        self.assertEqual((totals["photos_new"], totals["faces_new"]), (0, 0))
        self.assertEqual([tuple(r) for r in before], [tuple(r) for r in after])
        self.assertEqual(self.store.rows, 2)

    def test_reingest_adds_only_the_new_faces(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))
        self.ingest()

        self.write_report("race.json", report(images=[image(1, faces=[face(1), face(2)])]))
        totals = self.ingest()

        self.assertEqual(totals["faces_new"], 1)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face"), 2)
        self.assertEqual(self.store.rows, 2)

    def test_album_records_its_contiguous_block(self) -> None:
        self.write_report("a.json", report(images=[image(1, faces=[face(1), face(2)])]))
        self.write_report("b.json", report(images=[image(2, faces=[face(3)])]))
        self.ingest()

        rows = {
            r["report_file"]: (r["emb_row_start"], r["emb_row_end"])
            for r in self.conn.execute("SELECT report_file, emb_row_start, emb_row_end FROM album")
        }

        self.assertEqual(rows["reports_test_race/a.json"], (0, 2))
        self.assertEqual(rows["reports_test_race/b.json"], (2, 3))

    def test_a_broken_block_is_cleared_rather_than_wrong(self) -> None:
        """After a re-scan appends at the end, the album's rows are no longer a slice."""
        self.write_report("a.json", report(images=[image(1, faces=[face(1)])]))
        self.write_report("b.json", report(images=[image(2, faces=[face(2)])]))
        self.ingest()

        self.write_report("a.json", report(images=[image(1, faces=[face(1), face(9)])]))
        self.ingest()

        start, end = self.conn.execute(
            "SELECT emb_row_start, emb_row_end FROM album WHERE report_file = ?",
            ("reports_test_race/a.json",),
        ).fetchone()
        self.assertIsNone(start)
        self.assertIsNone(end)

    def test_faces_without_bbox_are_still_stored(self) -> None:
        """54% of already-scanned faces predate bbox persistence."""
        no_bbox = face(1)
        no_bbox.pop("bbox")
        self.write_report("race.json", report(images=[image(1, faces=[no_bbox])]))

        self.ingest()

        row = self.conn.execute("SELECT bbox_l, emb_row FROM face").fetchone()
        self.assertIsNone(row["bbox_l"])
        self.assertEqual(row["emb_row"], 0)

    def test_event_config_files_are_read_into_the_event(self) -> None:
        (self.reports / "bib_pattern.txt").write_text("[A-Z]\\d{2}\n", encoding="utf-8")
        (self.reports / "divisions.txt").write_text(
            "# comment\nMIX = Open Mix\nMAST = Master\n", encoding="utf-8"
        )
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest()

        row = self.conn.execute("SELECT bib_pattern, divisions_json FROM event").fetchone()
        self.assertEqual(row["bib_pattern"], "[A-Z]\\d{2}")
        self.assertEqual(
            json.loads(row["divisions_json"]), [["MIX", "Open Mix"], ["MAST", "Master"]]
        )

    def test_an_album_with_no_bib_reads_turns_bib_ocr_off(self) -> None:
        """A picnic album: OCR there only costs time and invents numbers."""
        self.write_report("picnic.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest()

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 0)

    def test_a_race_keeps_bib_ocr_on(self) -> None:
        self.write_report(
            "race.json",
            report(images=[image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8}])])]),
        )

        self.ingest()

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 1)

    def test_explicit_flag_beats_the_evidence(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest(bib_ocr=True)

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 1)

    def test_non_reports_in_the_directory_are_skipped(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))
        self.write_report("race.persons.json", {"persons": []})
        self.write_report("race.urls.json", {"urls": ["https://x/1"]})
        self.write_report("compare.json", {"image": "x", "pairwise_comparisons": []})

        self.ingest()

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM album"), 1)

    def test_images_without_a_source_url_are_ignored(self) -> None:
        orphan = image(1, faces=[face(1)])
        orphan.pop("source_url")
        self.write_report("race.json", report(images=[orphan, image(2, faces=[face(2)])]))

        self.ingest()

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo"), 1)


class TestVerifyAndExport(IndexDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_report(
            "race.json",
            report(
                images=[
                    image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8,
                                                   "label": "MASTER", "dx": -0.3}])]),
                    image(2, faces=[face(2)], bibs=[{"number": "122", "confidence": 0.7}]),
                ]
            ),
        )
        self.ingest()

    def test_verify_agrees_with_the_json_it_imported(self) -> None:
        result = index_db.verify(self.conn, self.store, [self.reports])

        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["albums_checked"][0]["json"], [2, 2])
        self.assertEqual(result["albums_checked"][0]["db"], [2, 2])

    def test_verify_reports_an_orphan_vector_tail(self) -> None:
        """What an interrupted scan leaves behind: vectors with no row."""
        self.store.append(np.ones((1, DIM), dtype=np.float32))

        result = index_db.verify(self.conn, self.store)

        self.assertFalse(result["ok"])
        self.assertTrue(any("referenced by no face" in p for p in result["problems"]))

    def test_export_reproduces_the_report(self) -> None:
        payload = index_db.export_report(self.conn, self.store, "reports_test_race/race.json")

        self.assertEqual(len(payload["images"]), 2)
        first = payload["images"][0]
        self.assertEqual(first["file_name"], "IMG_1.JPG")
        self.assertEqual(first["faces"][0]["bbox"], [10, 20, 60, 80])
        self.assertEqual(first["faces"][0]["bib_numbers_near_face"][0]["number"], "A04")
        np.testing.assert_allclose(
            first["faces"][0]["embedding"], embedding(1), atol=1e-5
        )
        self.assertEqual(payload["images"][1]["bib_numbers"][0]["number"], "122")


if __name__ == "__main__":
    unittest.main()
