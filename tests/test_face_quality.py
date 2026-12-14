"""A face on a projection screen is not a person."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import face_quality  # noqa: E402


def _sharp_face(size=120):
    """Something with edges in it, the way a face in focus has."""
    rng = np.random.default_rng(7)
    return rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)


def _washed_out(size=120, value=232):
    """A pale, flat patch, the way a face on a lit screen comes out."""
    return np.full((size, size, 3), value, dtype=np.uint8)


class TestMeasuringAFace(unittest.TestCase):
    def test_a_face_with_detail_scores_far_above_a_flat_one(self) -> None:
        canvas = np.zeros((300, 300, 3), dtype=np.uint8)
        canvas[20:140, 20:140] = _sharp_face()
        canvas[160:280, 160:280] = _washed_out()
        detailed = face_quality.sharpness_of(canvas, (20, 20, 140, 140))
        flat = face_quality.sharpness_of(canvas, (160, 160, 280, 280))
        self.assertIsNotNone(detailed)
        self.assertIsNotNone(flat)
        self.assertGreater(detailed, face_quality.MIN_SHARPNESS)
        self.assertLess(flat, face_quality.MIN_SHARPNESS)

    def test_a_big_face_and_a_small_one_are_judged_the_same_way(self) -> None:
        """Sharpness must mean detail, not pixel count, or every face in a
        group photograph fails for being small."""
        import cv2

        small = np.zeros((200, 200, 3), dtype=np.uint8)
        small[40:90, 40:90] = _sharp_face(50)
        big = np.zeros((900, 900, 3), dtype=np.uint8)
        big[100:500, 100:500] = cv2.resize(
            small[40:90, 40:90], (400, 400), interpolation=cv2.INTER_NEAREST)
        a = face_quality.sharpness_of(small, (40, 40, 90, 90))
        b = face_quality.sharpness_of(big, (100, 100, 500, 500))
        self.assertGreater(min(a, b), face_quality.MIN_SHARPNESS)
        self.assertLess(abs(a - b) / max(a, b), 0.5)

    def test_a_box_outside_the_picture_is_clipped_not_crashed(self) -> None:
        canvas = _sharp_face(200)
        self.assertIsNotNone(face_quality.sharpness_of(canvas, (150, 150, 400, 400)))

    def test_a_box_with_nothing_in_it_has_no_answer(self) -> None:
        canvas = _sharp_face(200)
        self.assertIsNone(face_quality.sharpness_of(canvas, (10, 10, 12, 12)))
        self.assertIsNone(face_quality.sharpness_of(canvas, None))
        self.assertIsNone(face_quality.sharpness_of(None, (0, 0, 50, 50)))


class TestAFaceNobodyHasMeasured(unittest.TestCase):
    """Every face scanned before this measure existed has no value stored.
    Treating that as "too weak" would empty the gallery the day the gate
    was switched on."""

    def test_an_unmeasured_face_is_let_through(self) -> None:
        self.assertTrue(face_quality.is_sharp_enough(None))

    def test_a_measured_weak_face_is_not(self) -> None:
        self.assertFalse(face_quality.is_sharp_enough(3.0))

    def test_the_bar_can_be_moved(self) -> None:
        self.assertTrue(face_quality.is_sharp_enough(12.0))
        self.assertFalse(face_quality.is_sharp_enough(12.0, minimum=20.0))
