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
