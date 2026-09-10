import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import scan_url_list as sul


class TestCheckpointResume(unittest.TestCase):
    """A killed scan must resume instead of redoing hours of work."""

    def setUp(self) -> None:
        self.tmp = Path(__file__).parent / "_tmp_checkpoint.json"
        self.addCleanup(lambda: self.tmp.unlink(missing_ok=True))
        self.src = {"album_title": "T", "album_url": "https://x/a", "urls": []}

    def _result(self, index, url, emb=(0.1234567, 0.7654321)):
        return {
            "media_index": index,
            "source_url": url,
            "file_name": "p.jpg",
            "status": "ok",
            "face_count": 1,
            "faces": [{"face_hash": "h", "det_score": 0.9, "_embedding": list(emb)}],
            "bib_numbers": [],
        }

    def test_roundtrip_restores_what_the_scan_expects(self) -> None:
        results = {1: self._result(1, "https://x/1"), 2: self._result(2, "https://x/2")}
        sul._write_checkpoint(self.tmp, self.src, results)

        back, processed = sul._load_existing_progress(self.tmp)

        self.assertEqual(processed, {"https://x/1", "https://x/2"})
        self.assertEqual(sorted(back), [1, 2])
        # The scan works off _embedding; a checkpoint stores it under its final name.
        face = back[1]["faces"][0]
        self.assertIn("_embedding", face)
        self.assertNotIn("embedding", face)
        self.assertAlmostEqual(face["_embedding"][0], 0.123457, places=6)

    def test_checkpoint_does_not_carry_face_ids(self) -> None:
        # Ids are assigned globally at the end; a stale one would collide.
        results = {1: self._result(1, "https://x/1")}
        results[1]["faces"][0]["face_id"] = "face_0001"
        sul._write_checkpoint(self.tmp, self.src, results)
        back, _ = sul._load_existing_progress(self.tmp)
        self.assertNotIn("face_id", back[1]["faces"][0])

    def test_finished_report_is_resumable_too(self) -> None:
        # A completed report stores "embedding" and face ids; re-running must
        # recognise its photos rather than rescanning them.
        report = {
            "images": [
                {
                    "media_index": 1,
                    "source_url": "https://x/1",
                    "status": "ok",
                    "faces": [{"embedding": [0.1, 0.2], "face_id": "face_0001"}],
                }
            ]
        }
        self.tmp.write_text(json.dumps(report), encoding="utf-8")

        back, processed = sul._load_existing_progress(self.tmp)

        self.assertEqual(processed, {"https://x/1"})
        self.assertEqual(back[1]["faces"][0]["_embedding"], [0.1, 0.2])

    def test_missing_or_corrupt_file_starts_clean(self) -> None:
        self.assertEqual(sul._load_existing_progress(self.tmp), ({}, set()))
        self.tmp.write_text("{not json", encoding="utf-8")
        self.assertEqual(sul._load_existing_progress(self.tmp), ({}, set()))


if __name__ == "__main__":
    unittest.main()
