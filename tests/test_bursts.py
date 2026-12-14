"""One burst of shooting is one moment."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import bursts  # noqa: E402


def shot(second, *, album=1, sharpness=None, x=100.0, size=40.0, micro=0):
    """A photograph of one person, with their face box."""
    return {
        "taken_at": f"2026-12-13T20:00:{second:02d}.{micro:06d}+00:00",
        "album_id": album,
        "face_sharpness": sharpness,
        "face_left": x,
        "face_top": 200.0,
        "face_right": x + size,
        "face_bottom": 200.0 + size,
    }


class TestWhatCountsAsOneMoment(unittest.TestCase):
    def test_frames_a_tenth_of_a_second_apart_are_one_moment(self) -> None:
        """Nine frames a second is a finger on the shutter, not nine moments."""
        frames = [shot(20, micro=i * 110000) for i in range(5)]
        self.assertEqual(bursts.group_into_moments(frames), [[0, 1, 2, 3, 4]])

    def test_the_boundary_holds_on_the_second_itself(self) -> None:
        exactly = [shot(20), shot(23)]
        over = [shot(20), shot(23, micro=100000)]
        self.assertEqual(bursts.group_into_moments(exactly), [[0, 1]])
        self.assertEqual(bursts.group_into_moments(over), [[0], [1]])

    def test_two_albums_are_two_photographers(self) -> None:
        pair = [shot(20, album=1), shot(20, album=2)]
        self.assertEqual(bursts.group_into_moments(pair), [[0], [1]])

    def test_an_undated_photograph_stands_alone(self) -> None:
        """A RunSignup race has no times at all; nothing there may fold."""
        pair = [dict(shot(20), taken_at=None), dict(shot(20), taken_at=None)]
        self.assertEqual(bursts.group_into_moments(pair), [[0], [1]])

    def test_a_photograph_with_no_time_does_not_swallow_the_next(self) -> None:
        three = [shot(20), dict(shot(20), taken_at=""), shot(20)]
        self.assertEqual(bursts.group_into_moments(three), [[0], [1], [2]])


class TestTellingOneCameraFromAnother(unittest.TestCase):
    """There is no camera id to be had -- Google Photos strips the EXIF -- so
    the face's own place in the frame has to answer it."""

    def test_the_same_second_from_another_angle_is_another_moment(self) -> None:
        """Measured: inside a burst the face moves 0.08 of its own width;
        between shots further apart, 1.65 to 2.30."""
        pair = [shot(20, x=100.0), shot(20, micro=400000, x=300.0)]
        self.assertEqual(bursts.group_into_moments(pair), [[0], [1]])

    def test_the_same_second_at_another_focal_length_is_another_moment(self) -> None:
        pair = [shot(20, size=40.0), shot(20, micro=400000, size=120.0)]
        self.assertEqual(bursts.group_into_moments(pair), [[0], [1]])

    def test_a_face_that_barely_drifts_stays_in_the_moment(self) -> None:
        pair = [shot(20, x=100.0), shot(20, micro=200000, x=103.0)]
        self.assertEqual(bursts.group_into_moments(pair), [[0, 1]])

    def test_a_missing_face_box_does_not_break_a_burst(self) -> None:
        """Better to fold two frames that belong apart than to shatter a real
        burst into forty cards because a box was never recorded."""
        blank = dict(shot(20, micro=200000))
        blank["face_left"] = blank["face_right"] = None
        self.assertEqual(bursts.group_into_moments([shot(20), blank]), [[0, 1]])


class TestWhichFrameTheMomentShows(unittest.TestCase):
    def test_the_sharpest_frame_leads(self) -> None:
        frames = [
            shot(20, sharpness=30.0),
            shot(20, micro=110000, sharpness=900.0),
            shot(20, micro=220000, sharpness=120.0),
        ]
        self.assertEqual(bursts.group_into_moments(frames), [[1, 0, 2]])

    def test_the_rest_keep_their_order_behind_it(self) -> None:
        frames = [shot(20, micro=i * 110000, sharpness=s)
                  for i, s in enumerate([10.0, 20.0, 900.0, 30.0])]
        self.assertEqual(bursts.group_into_moments(frames), [[2, 0, 1, 3]])

    def test_with_nothing_measured_the_first_frame_leads(self) -> None:
        """An album whose sharpness was never filled in keeps the order the
        page already had."""
        frames = [shot(20), shot(20, micro=110000), shot(20, micro=220000)]
        self.assertEqual(bursts.group_into_moments(frames), [[0, 1, 2]])

    def test_a_frame_measured_among_unmeasured_ones_still_leads(self) -> None:
        frames = [shot(20), shot(20, micro=110000, sharpness=5.0)]
        self.assertEqual(bursts.group_into_moments(frames), [[1, 0]])


class TestNothingIsLost(unittest.TestCase):
    def test_every_photograph_appears_exactly_once(self) -> None:
        """The download packs the whole list: a frame dropped here is a photo
        the person never receives."""
        frames = [shot(20 + i // 9, micro=(i % 9) * 110000, sharpness=float(i))
                  for i in range(40)]
        grouped = bursts.group_into_moments(frames)
        flat = [i for group in grouped for i in group]
        self.assertEqual(sorted(flat), list(range(40)))
        self.assertEqual(len(flat), 40)


class TestTurningAPageIntoCards(unittest.TestCase):
    """What both the results page and a person's page do with a list."""

    def test_newest_first(self) -> None:
        out = bursts.newest_first([shot(20), shot(40), shot(30)])
        self.assertEqual([p["taken_at"] for p in out],
                         [shot(40)["taken_at"], shot(30)["taken_at"], shot(20)["taken_at"]])

    def test_the_undated_fall_in_behind_in_the_order_they_came(self) -> None:
        """A search page's own order, and every RunSignup race, is carried by
        that order alone -- sorting those to the front or scrambling them
        would throw it away."""
        items = [dict(shot(20), taken_at=None, tag="first"),
                 shot(30),
                 dict(shot(20), taken_at=None, tag="second")]
        out = bursts.newest_first(items)
        self.assertEqual([p.get("tag") for p in out], [None, "first", "second"])

    def test_folding_marks_the_lead_and_the_frames_behind_it(self) -> None:
        frames = [shot(20, micro=i * 110000, sharpness=float(i)) for i in range(3)]
        folded, count = bursts.fold_into_cards(frames)
        self.assertEqual(count, 1)
        self.assertEqual(len(folded), 3)
        self.assertEqual(folded[0]["moment_size"], 3)
        self.assertEqual(folded[0]["face_sharpness"], 2.0)
        self.assertTrue(all(p.get("extra") for p in folded[1:]))

    def test_folding_never_loses_or_invents_a_photograph(self) -> None:
        frames = [shot(20 + i // 5, micro=(i % 5) * 110000) for i in range(23)]
        folded, _count = bursts.fold_into_cards(frames)
        self.assertEqual(len(folded), 23)
        self.assertEqual(len({id(p) for p in folded}), 23)

    def test_a_list_with_no_times_folds_into_nothing(self) -> None:
        frames = [dict(shot(20), taken_at=None) for _ in range(4)]
        folded, count = bursts.fold_into_cards(frames)
        self.assertEqual(count, 4)
        self.assertFalse(any(p.get("extra") for p in folded))
