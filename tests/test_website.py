"""The website's HTTP surface, where a wrong answer misleads a visitor."""

import io
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "website"))

import app as site


class TestASearchSaysWhatIsWrong(unittest.TestCase):
    """A missing index used to come back as "bib_number is required".

    Whether a race reads numbers is a question for the index. When the index
    could not be opened, that question answered "yes" by default, so a search
    of an album that has no numbers asked the visitor for a number -- which
    they can neither provide nor make sense of. It took a shadowed module and
    a wrong database path to find, because the error named the wrong thing.
    """

    def test_an_unreachable_index_is_reported_as_such(self) -> None:
        client = site.app.test_client()
        with mock.patch.object(
            site, "gallery_connection", side_effect=RuntimeError("index database not found")
        ):
            response = client.post(
                "/api/match",
                data={"race_label": "Whatever", "photo": (io.BytesIO(b"x"), "x.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 503)
        self.assertIn("index unavailable", response.get_json()["error"])

    def test_the_number_is_still_required_where_numbers_are_read(self) -> None:
        client = site.app.test_client()
        with mock.patch.object(site, "gallery_connection", return_value=object()), \
             mock.patch.object(site, "race_has_bibs", return_value=True):
            response = client.post(
                "/api/match",
                data={"race_label": "A Race", "photo": (io.BytesIO(b"x"), "x.jpg")},
                content_type="multipart/form-data",
            )
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.get_json()["error"], "bib_number is required")


if __name__ == "__main__":
    unittest.main()


class TestLinksSurviveThePathPrefix(unittest.TestCase):
    """The site is served under /albums/, so its links must be relative.

    An absolute /photo?id=... leaves that prefix behind: nginx has no such
    location, so the browser got a redirect instead of a photograph and a
    Drive album rendered as a page of broken tiles -- while every one of
    those URLs answered perfectly well when asked on the server itself.
    """

    def test_a_drive_photos_links_are_relative(self) -> None:
        from photo_urls import photo_download_url, photo_preview_url

        url = "https://drive.google.com/file/d/abc123/view"
        for built in (photo_preview_url(url), photo_download_url(url)):
            self.assertFalse(built.startswith("/"), built)
            self.assertTrue(built.startswith("photo?id=abc123"), built)

    def test_the_server_reads_both_spellings_back(self) -> None:
        self.assertEqual(site._drive_id_from_any("photo?id=abc123&size=preview"), "abc123")
        self.assertEqual(site._drive_id_from_any("/photo?id=abc123&size=full"), "abc123")
        self.assertEqual(
            site._drive_id_from_any("https://drive.google.com/file/d/abc123/view"), "abc123"
        )
        self.assertEqual(site._drive_id_from_any("https://example.com/a.jpg"), "")

    def test_every_other_link_on_the_page_is_relative_too(self) -> None:
        """A regression guard: this is a property of the whole template set."""
        templates = (Path(__file__).resolve().parents[1] / "src" / "website" / "templates")
        offenders = []
        for template in templates.glob("*.html"):
            for line in template.read_text(encoding="utf-8").splitlines():
                for attribute in ('src="/', 'href="/', 'action="/'):
                    if attribute in line and "static" not in line and "//" not in line:
                        offenders.append(f"{template.name}: {line.strip()[:70]}")
        self.assertEqual(offenders, [], "absolute paths do not survive the /albums/ prefix")


class TestTheZipButtonWorksForDrive(unittest.TestCase):
    """A Drive photo is addressed by our own route, not by a fetchable URL."""

    def test_a_drive_entry_is_fetched_through_the_api(self) -> None:
        fake = mock.Mock()
        fake.download.return_value = b"\xff\xd8\xff-jpeg-bytes"
        with mock.patch.dict(sys.modules, {"drive_source": mock.Mock(default_client=lambda: fake)}):
            content, header_name = site.download_url_with_name("photo?id=abc123&size=full")
        self.assertEqual(content, b"\xff\xd8\xff-jpeg-bytes")
        self.assertEqual(header_name, "")
        fake.download.assert_called_once_with("abc123")

    def test_an_ordinary_url_still_goes_over_http(self) -> None:
        with mock.patch.object(site, "urlopen") as urlopen:
            urlopen.return_value.__enter__.return_value.read.return_value = b"bytes"
            urlopen.return_value.__enter__.return_value.headers = {}
            content, _ = site.download_url_with_name("https://example.com/a.jpg")
        self.assertEqual(content, b"bytes")
        urlopen.assert_called_once()
