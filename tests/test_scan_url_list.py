import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import index_db  # noqa: E402
import scan_url_list as sul  # noqa: E402
from vector_store import VectorStore  # noqa: E402

DIM = 512


def fake_result(index: int, url: str, faces: int = 1, status: str = "ok"):
    """What _scan_one returns, without downloading or running a model."""
    if status != "ok":
        return {"file": url, "status": status, "error": "boom", "face_count": 0,
                "faces": [], "bib_numbers": [], "media_index": index,
                "source_url": url, "file_name": url.rsplit("/", 1)[-1]}
    return {
        "status": "ok",
        "face_count": faces,
        "faces": [
            {
                "face_hash": f"hash{index}_{n}",
                "det_score": 0.9,
                "bbox": [10, 20, 60, 80],
                "_embedding": [0.1 * (index + n)] * DIM,
                "bib_numbers_near_face": [{"number": "A04", "confidence": 0.8}],
            }
            for n in range(faces)
        ],
        "bib_numbers": [],
        "width": 2400,
        "height": 1600,
        "media_index": index,
        "source_url": url,
        "file_name": f"IMG_{index}.JPG",
    }


class ScanTestCase(unittest.TestCase):
    """The scan writes to the database as it goes; these run it without a model."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reports = self.root / "reports_test"
        self.reports.mkdir()
        self.db = self.root / "index.db"
        self.vectors = self.root / "embeddings.f32"
        self.out = self.reports / "album.json"

        self.scanned: list = []
        self.urls = [f"https://lh3.googleusercontent.com/pw/AP1Gcz{i}" for i in range(1, 6)]
        self.urls_json = self.root / "album.urls.json"
        self.urls_json.write_text(
            json.dumps({"album_title": "Test Album", "album_url": "https://photos.app.goo.gl/x",
                        "urls": self.urls}),
            encoding="utf-8",
        )

        def fake_scan_one(index, url, enable_bib_ocr, provider, file_name=""):
            self.scanned.append(url)
            return fake_result(index, url)

        self._real = sul._scan_one
        sul._scan_one = fake_scan_one
        self.addCleanup(lambda: setattr(sul, "_scan_one", self._real))

    def run_scan(self, **kwargs):
        defaults = dict(
            enable_bib_ocr=True, provider="cpu", workers=1, checkpoint_batch=2,
            db=str(self.db), vectors=str(self.vectors), event_label="Test Event",
        )
        defaults.update(kwargs)
        return sul.scan(self.urls_json, self.out, **defaults)

    def counts(self):
        conn = index_db.open_db(self.db)
        try:
            photos = conn.execute("SELECT COUNT(*) FROM photo").fetchone()[0]
            faces = conn.execute("SELECT COUNT(*) FROM face").fetchone()[0]
            return photos, faces
        finally:
            conn.close()


class TestScanWritesToTheDatabase(ScanTestCase):
    def test_a_scan_lands_in_the_database_and_the_report(self) -> None:
        self.assertEqual(self.run_scan(), 0)

        self.assertEqual(self.counts(), (5, 5))
        self.assertEqual(VectorStore(self.vectors).rows, 5)
        report = json.loads(self.out.read_text(encoding="utf-8"))
        self.assertEqual(len(report["images"]), 5)
        self.assertEqual(report["summary"]["total_faces_detected"], 5)

    def test_resume_skips_what_was_already_scanned(self) -> None:
        """The expensive part is the model, so a resumed scan must not redo it."""
        self.run_scan()
        self.scanned.clear()

        self.run_scan()

        self.assertEqual(self.scanned, [])
        self.assertEqual(self.counts(), (5, 5))
        self.assertEqual(VectorStore(self.vectors).rows, 5)

    def test_resume_scans_only_the_missing_photos(self) -> None:
        self.urls_json.write_text(
            json.dumps({"album_title": "Test Album", "urls": self.urls[:3]}), encoding="utf-8"
        )
        self.run_scan()
        self.scanned.clear()
        self.urls_json.write_text(
            json.dumps({"album_title": "Test Album", "urls": self.urls}), encoding="utf-8"
        )

        self.run_scan()

        self.assertEqual(self.scanned, self.urls[3:])
        self.assertEqual(self.counts(), (5, 5))

    def test_a_crash_keeps_the_batches_that_finished(self) -> None:
        """What used to mean re-serializing the whole report; now it is a commit."""
        boom = []

        def exploding(index, url, enable_bib_ocr, provider, file_name=""):
            if len(boom) >= 3:
                raise RuntimeError("killed")
            boom.append(url)
            return fake_result(index, url)

        sul._scan_one = exploding
        with self.assertRaises(RuntimeError):
            self.run_scan()

        photos, faces = self.counts()
        self.assertGreaterEqual(photos, 2)  # the committed batches survive
        self.assertEqual(photos, faces)
        state = index_db.open_db(self.db).execute("SELECT scan_state FROM album").fetchone()[0]
        self.assertEqual(state, "failed")

    def test_the_album_is_marked_scanning_then_ready(self) -> None:
        self.run_scan()

        conn = index_db.open_db(self.db)
        row = conn.execute("SELECT scan_state, report_file FROM album").fetchone()
        self.assertEqual(row["scan_state"], "ready")
        self.assertEqual(row["report_file"], "reports_test/album.json")

    def test_a_part_file_is_the_same_album(self) -> None:
        """scan_album.sh writes <report>.json.part and renames on success."""
        self.assertEqual(sul.album_key(Path("reports_x/a.json.part")), "reports_x/a.json")
        self.assertEqual(sul.album_key(Path("reports_x/a.json")), "reports_x/a.json")

    def test_failed_downloads_are_recorded_and_not_retried(self) -> None:
        def half_failing(index, url, enable_bib_ocr, provider, file_name=""):
            self.scanned.append(url)
            return fake_result(index, url, status="error" if index % 2 else "ok")

        sul._scan_one = half_failing
        self.run_scan()
        self.scanned.clear()

        self.run_scan()

        self.assertEqual(self.scanned, [])

    def test_retry_errors_rescans_the_failures_only(self) -> None:
        def half_failing(index, url, enable_bib_ocr, provider, file_name=""):
            self.scanned.append(url)
            return fake_result(index, url, status="error" if index % 2 else "ok")

        sul._scan_one = half_failing
        self.run_scan()
        failed = [u for i, u in enumerate(self.urls, start=1) if i % 2]
        self.scanned.clear()

        sul._scan_one = lambda i, u, b, p, n="": (self.scanned.append(u), fake_result(i, u))[1]
        self.run_scan(retry_errors=True)

        self.assertEqual(sorted(self.scanned), sorted(failed))

    def test_bib_ocr_follows_the_event_when_not_told(self) -> None:
        seen = []

        def record_flag(index, url, enable_bib_ocr, provider, file_name=""):
            seen.append(enable_bib_ocr)
            return fake_result(index, url)

        sul._scan_one = record_flag
        conn = index_db.open_db(self.db)
        event_id = index_db.upsert_event(conn, "Test Event")
        conn.execute("UPDATE event SET bib_ocr_enabled = 0 WHERE event_id = ?", (event_id,))
        conn.commit()
        conn.close()

        self.run_scan(enable_bib_ocr=None)

        self.assertEqual(set(seen), {False})

    def test_no_report_leaves_the_json_unwritten(self) -> None:
        self.run_scan(write_report=False)

        self.assertFalse(self.out.exists())
        self.assertEqual(self.counts(), (5, 5))

    def test_an_orphan_vector_tail_is_cut_before_scanning(self) -> None:
        """A run killed between fsyncing vectors and committing their rows."""
        import numpy as np

        self.run_scan()
        store = VectorStore(self.vectors)
        store.append(np.ones((3, DIM), dtype=np.float32))
        self.assertEqual(store.rows, 8)

        self.run_scan()

        self.assertEqual(VectorStore(self.vectors).rows, 5)


if __name__ == "__main__":
    unittest.main()
