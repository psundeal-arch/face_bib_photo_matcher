import io
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import image_io  # noqa: E402

from PIL import Image  # noqa: E402


def jpeg_bytes(width: int, height: int, exif: bytes = b"") -> bytes:
    """A JPEG with a recognisable layout: left half red, right half blue."""
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[:, : width // 2] = (220, 20, 20)
    array[:, width // 2 :] = (20, 20, 220)
    buffer = io.BytesIO()
    kwargs = {"exif": exif} if exif else {}
    Image.fromarray(array).save(buffer, format="JPEG", quality=95, **kwargs)
    return buffer.getvalue()


def rotated_jpeg(width: int, height: int, orientation: int) -> bytes:
    image = Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8))
    exif = image.getexif()
    exif[0x0112] = orientation  # EXIF Orientation
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif.tobytes())
    return buffer.getvalue()


class TestDecoding(unittest.TestCase):
    def test_bytes_become_a_bgr_array(self) -> None:
        decoded = image_io.decode_image_bgr(jpeg_bytes(40, 20))

        self.assertEqual(decoded.shape, (20, 40, 3))
        # Red in RGB is (220, 20, 20); in BGR the blue channel comes first.
        left, right = decoded[10, 5], decoded[10, 35]
        self.assertGreater(int(left[2]), int(left[0]))   # left half reads red
        self.assertGreater(int(right[0]), int(right[2]))  # right half reads blue

    def test_nothing_in_nothing_out(self) -> None:
        self.assertIsNone(image_io.decode_image_bgr(b""))

    def test_a_file_that_is_not_an_image(self) -> None:
        self.assertIsNone(image_io.decode_image_bgr(b"this is not an image" * 100))

    def test_a_file_is_read_the_same_way_as_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a.jpg"
            path.write_bytes(jpeg_bytes(40, 20))
            self.assertEqual(image_io.load_image_bgr(path).shape, (20, 40, 3))

    def test_a_missing_file(self) -> None:
        self.assertIsNone(image_io.load_image_bgr(Path("/nope/missing.jpg")))


class TestOrientation(unittest.TestCase):
    """cv2.imdecode ignores the orientation tag, which is how an upright
    selfie reached the detector on its side."""

    def test_a_quarter_turn_is_applied(self) -> None:
        decoded = image_io.decode_image_bgr(rotated_jpeg(40, 20, orientation=6))
        self.assertEqual(decoded.shape[:2], (40, 20))  # width and height swap

    def test_an_upright_image_is_left_alone(self) -> None:
        decoded = image_io.decode_image_bgr(rotated_jpeg(40, 20, orientation=1))
        self.assertEqual(decoded.shape[:2], (20, 40))


class TestDownscaling(unittest.TestCase):
    def test_the_long_side_is_capped(self) -> None:
        decoded = image_io.decode_image_bgr(jpeg_bytes(1000, 500), max_long_edge=200)
        self.assertEqual(decoded.shape[:2], (100, 200))

    def test_a_portrait_image_caps_on_its_height(self) -> None:
        decoded = image_io.decode_image_bgr(jpeg_bytes(500, 1000), max_long_edge=200)
        self.assertEqual(decoded.shape[:2], (200, 100))

    def test_small_images_are_never_enlarged(self) -> None:
        decoded = image_io.decode_image_bgr(jpeg_bytes(40, 20), max_long_edge=2400)
        self.assertEqual(decoded.shape[:2], (20, 40))

    def test_no_cap_means_no_resize(self) -> None:
        decoded = image_io.decode_image_bgr(jpeg_bytes(300, 200))
        self.assertEqual(decoded.shape[:2], (200, 300))

    def test_downscale_leaves_a_small_array_untouched(self) -> None:
        array = np.zeros((10, 10, 3), dtype=np.uint8)
        self.assertIs(image_io.downscale_bgr(array, 2400), array)


class TestLimits(unittest.TestCase):
    def test_an_absurd_pixel_count_is_refused(self) -> None:
        """A decompression bomb is small on disk and enormous in memory."""
        original = image_io.MAX_PIXELS
        image_io.MAX_PIXELS = 100
        try:
            self.assertIsNone(image_io.decode_image_bgr(jpeg_bytes(40, 20)))
        finally:
            image_io.MAX_PIXELS = original


if __name__ == "__main__":
    unittest.main()


class TestAVeryLargePhotograph(unittest.TestCase):
    """A 120-megapixel panorama in a Drive folder decoded to nothing.

    The pixel cap is there to stop a decompression bomb from eating the box,
    not to discard a real group photograph for being big. A JPEG can be
    decoded at a fraction of its stored size, so the cap applies to what we
    actually hold.
    """

    def jpeg(self, width: int, height: int) -> bytes:
        import io

        from PIL import Image

        image = Image.new("RGB", (width, height), (90, 120, 150))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=60)
        return buffer.getvalue()

    def test_a_huge_jpeg_still_decodes_when_a_target_size_is_given(self) -> None:
        from image_io import decode_image_bgr

        # 9000x6000 is 54 megapixels: large enough that decoding it whole is
        # what we are avoiding, small enough for a test to build.
        data = self.jpeg(9000, 6000)
        out = decode_image_bgr(data, max_long_edge=2400)
        self.assertIsNotNone(out, "a large photograph must not be dropped")
        self.assertLessEqual(max(out.shape[:2]), 2400)

    def test_the_cap_still_applies_when_no_target_size_is_given(self) -> None:
        import image_io

        data = self.jpeg(400, 300)
        from unittest.mock import patch

        with patch.object(image_io, "MAX_PIXELS", 10):
            self.assertIsNone(image_io.decode_image_bgr(data))

    def test_a_small_photograph_is_unchanged_by_the_draft_step(self) -> None:
        from image_io import decode_image_bgr

        out = decode_image_bgr(self.jpeg(640, 480), max_long_edge=2400)
        self.assertEqual(out.shape[:2], (480, 640))
