import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import apply_rescan
import select_rescan_urls


def _person(pid, bib, urls):
    return {
        "person_id": pid,
        "bib": {"number": bib, "support": 3, "confidence": 0.9} if bib else None,
        "photos": [{"source_url": u} for u in urls],
    }


class TestSelectRescanUrls(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.path = Path(self.dir.name) / "persons.json"

    def _write(self, persons):
        self.path.write_text(json.dumps({"persons": persons}), encoding="utf-8")

    def test_people_without_a_bib_are_selected(self) -> None:
        self._write([_person("a", None, ["u1", "u2"]), _person("b", "682", ["u3"])])
        urls, stats = select_rescan_urls.select(self.path, min_duplicates=4)
        self.assertEqual(set(urls), {"u1", "u2"})
        self.assertEqual(stats["persons_without_bib"], 1)

    def test_a_bib_claimed_by_enough_people_is_selected(self) -> None:
        # Four people claim 00; a pair sharing 682 is left alone.
        persons = [_person(f"z{i}", "00", [f"z{i}-1"]) for i in range(4)]
        persons += [_person("p1", "682", ["p1-1"]), _person("p2", "682", ["p2-1"])]
        self._write(persons)
        urls, stats = select_rescan_urls.select(self.path, min_duplicates=4)
        self.assertEqual(set(urls), {"z0-1", "z1-1", "z2-1", "z3-1"})
        self.assertEqual(stats["persons_with_contested_bib"], 4)

    def test_a_bib_that_starts_another_bib_is_selected(self) -> None:
        # 224 clipped by the crop reads "22"; nobody else claims "22", so only
        # the prefix relationship reveals it.
        self._write([_person("a", "22", ["u1"]), _person("b", "224", ["u2"])])
        urls, stats = select_rescan_urls.select(self.path, min_duplicates=4)
        self.assertEqual(set(urls), {"u1"})
        self.assertEqual(stats["persons_with_clipped_looking_bib"], 1)

    def test_unrelated_numbers_are_left_alone(self) -> None:
        self._write([_person("a", "682", ["u1"]), _person("b", "683", ["u2"])])
        urls, _ = select_rescan_urls.select(self.path, min_duplicates=4)
        self.assertEqual(urls, [])

    def test_photos_shared_by_two_selected_people_appear_once(self) -> None:
        self._write([_person("a", None, ["shared"]), _person("b", None, ["shared"])])
        urls, _ = select_rescan_urls.select(self.path, min_duplicates=4)
        self.assertEqual(urls, ["shared"])


class TestApplyRescan(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def test_photo_is_replaced_but_keeps_its_place_in_the_report(self) -> None:
        report = self.root / "album.json"
        report.write_text(
            json.dumps(
                {
                    "summary": {"images_ok": 2, "images_error": 0, "total_faces_detected": 2},
                    "images": [
                        {"media_index": 7, "file_name": "a.jpg", "source_url": "u1",
                         "status": "ok", "face_count": 1, "faces": [{"x": "old"}]},
                        {"media_index": 8, "file_name": "b.jpg", "source_url": "u2",
                         "status": "ok", "face_count": 1, "faces": [{"x": "keep"}]},
                    ],
                }
            ),
            encoding="utf-8",
        )
        rescan = self.root / "rescan.json"
        rescan.write_text(
            json.dumps(
                {
                    "images": [
                        {"media_index": 1, "file_name": "renamed.jpg", "source_url": "u1",
                         "status": "ok", "face_count": 2, "faces": [{"x": "new"}]}
                    ]
                }
            ),
            encoding="utf-8",
        )

        apply_rescan.apply(rescan, [report])
        out = json.loads(report.read_text(encoding="utf-8"))

        first = out["images"][0]
        self.assertEqual(first["faces"], [{"x": "new"}])   # fresh scan wins
        self.assertEqual(first["media_index"], 7)          # report's own index kept
        self.assertEqual(first["file_name"], "a.jpg")
        self.assertEqual(out["images"][1]["faces"], [{"x": "keep"}])
        self.assertEqual(out["summary"]["total_faces_detected"], 3)

    def test_report_without_matching_photos_is_untouched(self) -> None:
        report = self.root / "other.json"
        original = {"images": [{"media_index": 1, "source_url": "zzz", "status": "ok",
                                "face_count": 0, "faces": []}]}
        report.write_text(json.dumps(original), encoding="utf-8")
        rescan = self.root / "rescan.json"
        rescan.write_text(
            json.dumps({"images": [{"source_url": "u1", "status": "ok", "faces": []}]}),
            encoding="utf-8",
        )

        apply_rescan.apply(rescan, [report])

        self.assertEqual(json.loads(report.read_text(encoding="utf-8")), original)


if __name__ == "__main__":
    unittest.main()
