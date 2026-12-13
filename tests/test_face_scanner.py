import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import face_scanner as fs


class TestFaceScanner(unittest.TestCase):
    def test_assign_face_ids_in_place_groups_by_distance(self) -> None:
        images = [
            {
                "status": "ok",
                "faces": [
                    {"_embedding": [0.0, 0.0], "face_hash": "h1"},
                    {"_embedding": [0.01, 0.01], "face_hash": "h2"},
                ],
            },
            {
                "status": "ok",
                "faces": [
                    {"_embedding": [2.0, 2.0], "face_hash": "h3"},
                ],
            },
        ]

        fs.assign_face_ids_in_place(images, face_threshold=0.2)

        self.assertEqual(images[0]["faces"][0]["face_id"], "face_0001")
        self.assertEqual(images[0]["faces"][1]["face_id"], "face_0001")
        self.assertEqual(images[1]["faces"][0]["face_id"], "face_0002")
        self.assertNotIn("_embedding", images[0]["faces"][0])
        self.assertIn("embedding", images[0]["faces"][0])

    def test_build_face_index_counts_samples_and_hashes(self) -> None:
        images = [
            {
                "status": "ok",
                "faces": [
                    {"face_id": "face_0001", "face_hash": "a"},
                    {"face_id": "face_0001", "face_hash": "a"},
                    {"face_id": "face_0001", "face_hash": "b"},
                ],
            },
            {
                "status": "ok",
                "faces": [{"face_id": "face_0002", "face_hash": "x"}],
            },
        ]
        idx = fs.build_face_index(images)
        self.assertEqual(idx["face_0001"]["samples"], 3)
        self.assertEqual(idx["face_0001"]["face_hashes"]["a"], 2)
        self.assertEqual(idx["face_0001"]["face_hashes"]["b"], 1)
        self.assertEqual(idx["face_0002"]["samples"], 1)

    def test_process_image_returns_error_when_cv2_unavailable(self) -> None:
        dummy_face_app = types.SimpleNamespace(get=lambda _: [])
        with patch.object(fs, "cv2", None):
            result = fs.process_image(Path("/tmp/nonexistent.jpg"), dummy_face_app, enable_bib_ocr=False)
        self.assertEqual(result["status"], "error")
        self.assertIn("OpenCV unavailable", result["error"])

    def test_process_image_happy_path_with_mocked_dependencies(self) -> None:
        class FakeDetected:
            def __init__(self, bbox, emb, score=0.99):
                self.bbox = bbox
                self.normed_embedding = np.array(emb, dtype=np.float32)
                self.det_score = score

        class FakeFaceApp:
            def get(self, _img):
                return [FakeDetected([10, 20, 40, 60], [0.1, 0.2, 0.3])]

        fake_img = np.zeros((80, 120, 3), dtype=np.uint8)
        fake_cv2 = types.SimpleNamespace(imread=lambda _: fake_img)
        # Face spans x 10..40, so a bib centred at x 25 sits under the face (dx 0).
        read = {"A04": {"confidence": 0.9, "label": "MASTER", "cx": 25.0}}
        with patch.object(fs, "cv2", fake_cv2), \
                patch.object(fs, "_ocr_bib_candidates", return_value={}), \
                patch.object(fs, "_ocr_bib_reads", return_value=read):
            result = fs.process_image(Path("/tmp/fake.jpg"), FakeFaceApp(), enable_bib_ocr=True)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["face_count"], 1)
        self.assertEqual(len(result["faces"]), 1)
        self.assertIn("face_hash", result["faces"][0])
        self.assertIn("_embedding", result["faces"][0])
        bibs = result["faces"][0]["bib_numbers_near_face"]
        self.assertEqual([(b["number"], b["label"], b["dx"]) for b in bibs], [("A04", "MASTER", 0.0)])


if __name__ == "__main__":
    unittest.main()


class TestTruncatedBibReads(unittest.TestCase):
    """A crop that clips the bib reads a confident wrong number.

    Bib 224 cut off at the crop edge read "22" at score 1.00, which is worse
    than reading nothing. The scan now also reads a wider crop, and a number
    that is only the start of another one read here is the clipped version.
    """

    def test_prefix_is_dropped_for_the_longer_read(self) -> None:
        self.assertEqual(
            fs._drop_truncated_reads({"22": 1.0, "224": 1.0}), {"224": 1.0}
        )

    def test_distinct_numbers_are_both_kept(self) -> None:
        out = fs._drop_truncated_reads({"682": 0.9, "683": 0.8})
        self.assertEqual(set(out), {"682", "683"})

    def test_nothing_to_drop_passes_through(self) -> None:
        self.assertEqual(fs._drop_truncated_reads({"224": 0.9}), {"224": 0.9})

    def test_crop_width_scales_the_box(self) -> None:
        img = np.zeros((400, 400, 3), dtype=np.uint8)
        bbox = (100, 220, 160, 180)  # top, right, bottom, left -> 40px wide face
        tight = fs._crop_torso_region(img, bbox, width_scale=0.5)
        wide = fs._crop_torso_region(img, bbox, width_scale=1.0)
        self.assertEqual(tight.shape[1], 80)
        self.assertEqual(wide.shape[1], 120)


class TestLetteredBibs(unittest.TestCase):
    """Relay bibs are team letter + runner number; the letter is part of the bib."""

    def test_regex_keeps_the_team_letter(self) -> None:
        self.assertEqual(fs.BIB_RE.findall("A04 MASTER"), ["A04"])
        self.assertEqual(fs.BIB_RE.findall("e02"), ["e02"])
        self.assertEqual(fs.BIB_RE.findall("Labor Day 2026"), ["2026"])

    def test_letters_glued_to_a_word_are_not_a_bib(self) -> None:
        self.assertEqual(fs.BIB_RE.findall("SU2026"), [])

    def test_number_missing_its_team_letter_is_dropped(self) -> None:
        self.assertEqual(fs._drop_truncated_reads({"04": 0.9, "A04": 0.8}), {"A04": 0.8})

    def test_different_teams_same_runner_number_both_kept(self) -> None:
        self.assertEqual(set(fs._drop_truncated_reads({"A04": 0.9, "E04": 0.8})), {"A04", "E04"})


class TestLabelBelowBib(unittest.TestCase):
    """The word printed under a relay bib names its division."""

    def test_nearest_line_under_the_number_is_its_label(self) -> None:
        number = (100.0, 100.0, 160.0, 130.0)
        lines = [
            ("A04", 0.99, number),
            ("MASTER", 0.9, (95.0, 136.0, 170.0, 150.0)),
            ("BMAI 8HR", 0.9, (80.0, 60.0, 200.0, 80.0)),      # above: sponsor text
            ("OPEN", 0.9, (400.0, 136.0, 460.0, 150.0)),      # beside: someone else's bib
        ]
        self.assertEqual(fs._label_below(number, lines), "MASTER")

    def test_no_line_below_gives_no_label(self) -> None:
        number = (100.0, 100.0, 160.0, 130.0)
        self.assertIsNone(fs._label_below(number, [("A04", 0.99, number)]))

    def test_label_is_normalised(self) -> None:
        number = (0.0, 0.0, 60.0, 30.0)
        lines = [("A04", 0.99, number), ("open-mix", 0.9, (0.0, 35.0, 80.0, 50.0))]
        self.assertEqual(fs._label_below(number, lines), "OPEN-MIX")


class TestIntraOpThreads(unittest.TestCase):
    """onnxruntime opens one compute thread per core unless told otherwise, and
    a scan runs several workers each holding their own models."""

    def setUp(self) -> None:
        self.addCleanup(fs.set_intra_op_threads, fs.get_intra_op_threads())

    def test_zero_and_none_mean_the_runtime_default(self) -> None:
        for value in (None, 0, -1):
            fs.set_intra_op_threads(value)
            self.assertIsNone(fs.get_intra_op_threads())

    def test_the_option_reaches_the_session_and_is_removed_after(self) -> None:
        ort = __import__("onnxruntime")
        original = ort.InferenceSession.__init__
        seen = []

        def fake_init(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
            seen.append(sess_options.intra_op_num_threads if sess_options else None)

        ort.InferenceSession.__init__ = fake_init
        try:
            with fs._session_options(2):
                ort.InferenceSession("model.onnx")
            ort.InferenceSession("model.onnx")  # outside the block
        finally:
            ort.InferenceSession.__init__ = original

        self.assertEqual(seen, [2, None])

    def test_session_options_already_given_are_left_alone(self) -> None:
        ort = __import__("onnxruntime")
        original = ort.InferenceSession.__init__
        seen = []

        def fake_init(self, path_or_bytes, sess_options=None, providers=None, **kwargs):
            seen.append(sess_options.intra_op_num_threads)

        ort.InferenceSession.__init__ = fake_init
        mine = ort.SessionOptions()
        mine.intra_op_num_threads = 7
        try:
            with fs._session_options(2):
                ort.InferenceSession("model.onnx", sess_options=mine)
        finally:
            ort.InferenceSession.__init__ = original

        self.assertEqual(seen, [7])

    def test_without_a_thread_count_nothing_is_patched(self) -> None:
        ort = __import__("onnxruntime")
        before = ort.InferenceSession.__init__
        with fs._session_options(None):
            self.assertIs(ort.InferenceSession.__init__, before)
