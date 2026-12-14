"""Which directory an event's gallery is built from.

A race photographed at several locations has one merged gallery; the
individual albums must not import their own people on top of it.
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from event_gallery_dir import gallery_dir


class TestGalleryDir(unittest.TestCase):
    def config(self, text: str) -> Path:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_a_merged_race_points_somewhere_else(self) -> None:
        config = self.config(
            'race_reports:\n'
            '  "Redmond Harvest Half 2026": reports_redmond_all\n'
            '  "2026 SU Summer Picnic": reports_2026_su_summer_picnic\n'
        )
        self.assertEqual(gallery_dir("Redmond Harvest Half 2026", config), "reports_redmond_all")

    def test_a_single_album_race_points_at_its_own_directory(self) -> None:
        config = self.config('race_reports:\n  "Picnic": reports_picnic\n')
        self.assertEqual(gallery_dir("Picnic", config), "reports_picnic")

    def test_an_unconfigured_event_says_nothing(self) -> None:
        config = self.config('race_reports:\n  "Picnic": reports_picnic\n')
        self.assertEqual(gallery_dir("Something Else", config), "")

    def test_a_missing_or_broken_config_says_nothing(self) -> None:
        self.assertEqual(gallery_dir("Picnic", Path("/no/such/config.yaml")), "")
        self.assertEqual(gallery_dir("Picnic", self.config("race_reports: not a mapping\n")), "")


if __name__ == "__main__":
    unittest.main()
