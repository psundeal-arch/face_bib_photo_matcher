"""Asking for a big ZIP must reach the server.

A search that matched 727 photographs posted its whole list back to start the
download, and Werkzeug refused the form at half a megabyte. What the visitor
read was a page of HTML about a capacity limit, under a button that simply
never worked.
"""

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "website"))

import app as site  # noqa: E402

STATIC = ROOT / "src" / "website" / "static"
TEMPLATES = ROOT / "src" / "website" / "templates"

# A Google Photos link, which is most of what one record weighs.
LONG_URL = "https://lh3.googleusercontent.com/pw/" + "AP1GczO1puKPzmeA4mezmLX0aT2teE2Q" * 4


def a_photograph(i: int) -> dict:
    """One record as the page writes it, every field and all."""
    return {
        "album_id": 27,
        "download_url": f"{LONG_URL}{i}=d",
        "preview_url": f"{LONG_URL}{i}=w800-h560-no",
        "source_url": f"{LONG_URL}{i}",
        "image_name": f"{LONG_URL}{i}".rsplit("/", 1)[-1],
        "face_left": 840,
        "face_top": 844,
        "face_right": 967,
        "face_bottom": 990,
        "face_sharpness": 83.01740016072324,
        "moment": 0,
        "moment_size": 2,
        "taken_at": "2026-12-13T07:22:26+00:00",
    }


class TestTheFormCeilingIsSaidOutLoud(unittest.TestCase):
    def test_the_ceiling_is_far_above_werkzeugs_own_default(self) -> None:
        """Werkzeug's default is 500,000 bytes, and a gala search went past it."""
        self.assertGreaterEqual(site.app.config["MAX_FORM_MEMORY_SIZE"], 16 * 1024 * 1024)

    def test_a_list_past_the_old_default_now_starts_a_job(self) -> None:
        items = [a_photograph(i) for i in range(1200)]
        body = json.dumps(items)
        self.assertGreater(len(body.encode()), 500_000, "this test is only honest if it is oversized")

        with tempfile.TemporaryDirectory() as tmp:
            was = os.environ.get("DOWNLOAD_ZIP_DIR")
            os.environ["DOWNLOAD_ZIP_DIR"] = tmp
            try:
                with mock.patch.object(site, "create_download_zip_job", return_value="job-1") as made:
                    response = site.app.test_client().post(
                        "/download-zip/start",
                        data={"match_images_json": body},
                        content_type="multipart/form-data",
                    )
            finally:
                if was is None:
                    os.environ.pop("DOWNLOAD_ZIP_DIR", None)
                else:
                    os.environ["DOWNLOAD_ZIP_DIR"] = was

        self.assertEqual(response.status_code, 202, response.get_data(as_text=True)[:200])
        self.assertEqual(response.get_json()["job_id"], "job-1")
        self.assertEqual(len(made.call_args.args[0]), 1200)


class TestThePageSendsOnlyWhatThePackerReads(unittest.TestCase):
    """The packer reads two fields. The page used to post thirteen."""

    def setUp(self) -> None:
        self.script = (STATIC / "zip-download.js").read_text(encoding="utf-8")

    def test_the_request_record_is_trimmed_to_two_fields(self) -> None:
        trimmed = re.search(
            r"function zipRequestItem\(item\) \{\s*return \{(.*?)\};", self.script, re.S
        )
        self.assertIsNotNone(trimmed, "zipRequestItem is what keeps the ask small")
        fields = set(re.findall(r"(\w+):", trimmed.group(1)))
        self.assertEqual(fields, {"image_name", "download_url"})

    def test_those_two_are_the_two_the_packer_reads(self) -> None:
        """If the packer starts reading a third field, this test says so."""
        source = (ROOT / "src" / "website" / "app.py").read_text(encoding="utf-8")
        body = source[source.index("def build_zip_from_match_items(") :]
        body = body[: body.index("\ndef download_zip_dir(")]
        read = set(re.findall(r"item\.get\(\"(\w+)\"\)", body))
        self.assertEqual(read, {"image_name", "download_url"})

    def test_the_ask_is_built_fresh_and_not_from_the_form(self) -> None:
        """The form's hidden field holds every photograph on the page."""
        self.assertIn("new FormData()", self.script)
        self.assertNotIn("new FormData(form)", self.script)

    def test_a_refusal_is_a_sentence_and_not_a_page_of_html(self) -> None:
        self.assertIn("res.status === 413", self.script)
        self.assertIn("Pick fewer and try again", self.script)


class TestBothPagesShareOneCopy(unittest.TestCase):
    """Two byte-identical copies is how a fix lands on one page only."""

    def test_neither_template_carries_its_own_copy(self) -> None:
        for name in ("person.html", "results.html"):
            text = (TEMPLATES / name).read_text(encoding="utf-8")
            with self.subTest(template=name):
                self.assertIn('<script src="static/zip-download.js"></script>', text)
                self.assertNotIn("bindAsyncZipDownload", text)


if __name__ == "__main__":
    unittest.main()
