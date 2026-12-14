"""Our own copy of each photo, written while the scan holds the pixels."""

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import photo_cache


class TestPhotoCache(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        previous = os.environ.get("PHOTO_CACHE_DIR")
        os.environ["PHOTO_CACHE_DIR"] = str(self.dir)

        def restore() -> None:
            if previous is None:
                os.environ.pop("PHOTO_CACHE_DIR", None)
            else:
                os.environ["PHOTO_CACHE_DIR"] = previous

        self.addCleanup(restore)

    def photo(self, width: int, height: int) -> np.ndarray:
        rng = np.random.default_rng(7)
        return rng.integers(0, 255, (height, width, 3), dtype=np.uint8)

    def test_the_cache_is_not_in_tmp(self) -> None:
        os.environ.pop("PHOTO_CACHE_DIR")
        self.assertNotIn(
            tempfile.gettempdir(),
            str(photo_cache.cache_dir()),
            "a reboot would empty the only copy of a pulled album's photos",
        )

    def test_a_big_photo_comes_back_at_preview_size(self) -> None:
        payload = photo_cache.encode_preview(self.photo(6224, 4672))
        import cv2

        decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(max(decoded.shape[:2]), photo_cache.PREVIEW_LONG_EDGE)
        self.assertEqual(decoded.shape[1] / decoded.shape[0] > 1, True, "landscape stays landscape")

    def test_a_portrait_photo_keeps_its_orientation(self) -> None:
        import cv2

        payload = photo_cache.encode_preview(self.photo(3024, 4032))
        decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[0], photo_cache.PREVIEW_LONG_EDGE)
        self.assertLess(decoded.shape[1], decoded.shape[0])

    def test_a_small_photo_is_not_enlarged(self) -> None:
        import cv2

        payload = photo_cache.encode_preview(self.photo(800, 600))
        decoded = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape[:2], (600, 800))

    def test_storing_a_preview_lands_a_readable_file(self) -> None:
        self.assertTrue(photo_cache.store_preview("file-abc", self.photo(2400, 1800)))
        target = photo_cache.path_for("file-abc", "preview")
        self.assertTrue(target.is_file())
        self.assertGreater(target.stat().st_size, 1000)
        self.assertFalse(list(self.dir.glob("*.part")), "no half-written files left behind")

    def test_a_photo_already_cached_is_not_fetched_twice(self) -> None:
        self.assertTrue(photo_cache.store_preview("file-abc", self.photo(2400, 1800)))
        self.assertFalse(photo_cache.store_preview("file-abc", self.photo(2400, 1800)))

    def test_caching_never_raises_into_the_scan(self) -> None:
        self.assertFalse(photo_cache.store_preview("", self.photo(100, 100)))
        self.assertFalse(photo_cache.store_preview("x", None))

    def test_preview_and_original_are_separate_entries(self) -> None:
        self.assertNotEqual(
            photo_cache.path_for("file-abc", "preview"),
            photo_cache.path_for("file-abc", "full"),
        )
