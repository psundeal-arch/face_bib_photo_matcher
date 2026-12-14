"""The website's HTTP surface, where a wrong answer misleads a visitor."""

import io
import os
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


class TestTheEventGalleryPage(unittest.TestCase):
    """Entering a race now lands on its photographs.

    The grid has to work without JavaScript -- every tile is a real link and a
    deep-linked photo renders its viewer server-side -- because that is also
    what makes a photo shareable and what the crawler and the keyboard get.
    """

    @classmethod
    def setUpClass(cls) -> None:
        import json
        import tempfile

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        import index_db
        from vector_store import VectorStore

        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.db_path = root / "index.db"
        store = VectorStore(root / "embeddings.f32")

        conn = index_db.open_db(cls.db_path)
        conn.execute(
            "INSERT INTO event (slug, label, bib_ocr_enabled) VALUES ('gala', 'Gala', 0)"
        )
        event_id = int(conn.execute("SELECT event_id FROM event").fetchone()[0])
        conn.execute(
            """INSERT INTO album (event_id, title, source_url, provider, report_file,
                                  scan_state)
               VALUES (?, 'Gala night', 'https://photos.app.goo.gl/gala', 'google_photos',
                       'gala.json', 'ready')""",
            (event_id,),
        )
        album_id = int(conn.execute("SELECT album_id FROM album").fetchone()[0])
        index_db.write_images(
            conn,
            store,
            album_id,
            [
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/one",
                    "file_name": "one.jpg",
                    "width": 4000,
                    "height": 3000,
                    "faces": [
                        {
                            "face_hash": "f" * 64,
                            "det_score": 0.9,
                            "bbox": [100, 100, 220, 260],
                            "embedding": [0.0] * 511 + [1.0],
                        }
                    ],
                },
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/two",
                    "file_name": "two.jpg",
                    "faces": [],
                },
            ],
        )
        conn.execute(
            "INSERT INTO person (person_id, created_at, status) VALUES ('guest-1', 'now', 'active')"
        )
        conn.execute(
            """INSERT INTO person_event (person_id, event_id, photo_count, face_count)
               VALUES ('guest-1', ?, 1, 1)""",
            (event_id,),
        )
        conn.execute(
            """INSERT INTO person_face (person_id, face_id, source)
               SELECT 'guest-1', face_id, 'auto' FROM face LIMIT 1"""
        )
        conn.commit()
        conn.close()

        cls._env = {
            "WEBSITE_INDEX_DB": str(cls.db_path),
            "WEBSITE_RACE_REPORTS_JSON": json.dumps({"Gala": str(root)}),
        }
        cls._saved = {k: os.environ.get(k) for k in cls._env}
        os.environ.update(cls._env)

    @classmethod
    def tearDownClass(cls) -> None:
        for key, value in cls._saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        cls.tmp.cleanup()

    def photo_ids(self):
        import sqlite3

        conn = sqlite3.connect(self.db_path)
        try:
            return [int(r[0]) for r in conn.execute("SELECT photo_id FROM photo ORDER BY photo_id")]
        finally:
            conn.close()

    def test_the_grid_lists_the_photographs(self) -> None:
        page = site.app.test_client().get("/event?race_label=Gala")
        self.assertEqual(page.status_code, 200)
        body = page.get_data(as_text=True)
        self.assertEqual(body.count('class="media-cell"'), 2)
        self.assertIn("2 photos", body)
        # A tile asks for the tile-sized image, not the preview.
        self.assertIn("=w400-h400-c", body)

    def test_a_race_with_no_numbers_offers_the_people_gallery_and_find_me(self) -> None:
        body = site.app.test_client().get("/event?race_label=Gala").get_data(as_text=True)
        self.assertIn("input?race_label=Gala", body)
        self.assertIn("persons?race_label=Gala", body)

    def test_a_deep_linked_photo_renders_its_viewer_without_javascript(self) -> None:
        first = self.photo_ids()[0]
        body = site.app.test_client().get(
            f"/event?race_label=Gala&item={first}"
        ).get_data(as_text=True)
        self.assertIn('id="lightbox"', body)
        self.assertNotIn('id="lightbox"\n      role="dialog"\n      aria-modal="true"\n      aria-label="Photo"\n      hidden', body)
        self.assertIn("one.jpg", body)
        # The photograph knows who is in it: that is the link a search-only
        # front end cannot offer.
        self.assertIn("pid=guest-1", body)

    def test_an_event_with_no_numbers_shows_no_numbers_line(self) -> None:
        first = self.photo_ids()[0]
        body = site.app.test_client().get(
            f"/event?race_label=Gala&item={first}"
        ).get_data(as_text=True)
        self.assertNotIn("Numbers read:", body)

    def test_the_scroll_endpoint_pages_and_then_stops(self) -> None:
        client = site.app.test_client()
        first = client.get("/api/event/photos?race_label=Gala&after=0").get_json()
        self.assertEqual(len(first["photos"]), 2)
        self.assertIsNone(first["next_after"])  # fewer than a full page: the end
        last_id = first["photos"][-1]["photo_id"]
        tail = client.get(f"/api/event/photos?race_label=Gala&after={last_id}").get_json()
        self.assertEqual(tail["photos"], [])

    def test_one_photo_can_be_asked_for_on_its_own(self) -> None:
        first = self.photo_ids()[0]
        detail = site.app.test_client().get(
            f"/api/event/photo?race_label=Gala&id={first}"
        ).get_json()
        self.assertEqual(detail["image_name"], "one.jpg")
        self.assertEqual([p["pid"] for p in detail["persons"]], ["guest-1"])
        self.assertEqual(detail["position"], 1)

    def test_a_photo_id_that_is_not_in_this_event_is_not_found(self) -> None:
        response = site.app.test_client().get("/api/event/photo?race_label=Gala&id=999999")
        self.assertEqual(response.status_code, 404)

    def test_a_missing_id_is_refused_rather_than_guessed(self) -> None:
        response = site.app.test_client().get("/api/event/photo?race_label=Gala&id=")
        self.assertEqual(response.status_code, 400)

    def test_a_running_scan_is_shown_as_such_and_not_hidden(self) -> None:
        """The page exists while the scan runs, and admits it is incomplete."""
        import sqlite3

        conn = sqlite3.connect(self.db_path)
        conn.execute("UPDATE album SET scan_state = 'scanning'")
        conn.commit()
        conn.close()
        try:
            body = site.app.test_client().get("/event?race_label=Gala").get_data(as_text=True)
            self.assertIn("Still being scanned", body)
            # The template lays the count out over several lines; a browser
            # collapses that, so the test reads it the way a visitor does.
            # The faces are the point of the gallery, so they are counted
            # beside the photographs -- and while a scan runs, both climb.
            self.assertIn("2 photos &middot; 1 face found so far", " ".join(body.split()))
            self.assertEqual(body.count('class="media-cell"'), 2)
        finally:
            conn = sqlite3.connect(self.db_path)
            conn.execute("UPDATE album SET scan_state = 'ready'")
            conn.commit()
            conn.close()

    def test_a_video_is_shown_with_its_length_and_played_at_its_source(self) -> None:
        """We never serve video bytes: the tile is a poster, the viewer an
        iframe onto the file where it already lives."""
        import index_db

        conn = index_db.open_db(self.db_path)
        album_id = int(conn.execute("SELECT MIN(album_id) FROM album").fetchone()[0])
        index_db.write_videos(
            conn,
            album_id,
            [
                {
                    "id": "1oasknRkTJq4GW_aXLk5gawhV0fATMeWl",
                    "name": "speeches.mp4",
                    "url": "https://drive.google.com/file/d/1oasknRkTJq4GW_aXLk5gawhV0fATMeWl/view",
                    "duration_ms": 3725000,
                }
            ],
        )
        conn.commit()
        video_id = int(
            conn.execute("SELECT photo_id FROM photo WHERE kind = 'video'").fetchone()[0]
        )
        conn.close()
        try:
            client = site.app.test_client()

            # By default the grid is photographs only, with a switch saying
            # how many videos there are.
            photos = client.get("/event?race_label=Gala").get_data(as_text=True)
            self.assertNotIn("media-cell-video", photos)
            self.assertIn('href="event?race_label=Gala&amp;show=videos"', photos)
            self.assertIn("Videos <span class=\"media-switch-count\">1</span>", photos)

            grid = client.get("/event?race_label=Gala&show=videos").get_data(as_text=True)
            self.assertIn("media-cell-video", grid)
            self.assertIn("1:02:05", grid)  # 3,725 seconds, as a clock
            self.assertEqual(grid.count('class="media-cell'), 1)  # no photographs here

            # A shared link to a video opens among the videos, whatever the
            # switch said when it was shared.
            viewer = client.get(
                f"/event?race_label=Gala&item={video_id}"
            ).get_data(as_text=True)
            self.assertIn('data-show="videos"', viewer)
            self.assertIn(
                'src="https://drive.google.com/file/d/1oasknRkTJq4GW_aXLk5gawhV0fATMeWl/preview"',
                viewer,
            )
            self.assertIn("speeches.mp4", viewer)
            self.assertIn("Open this video at its source", viewer)
            self.assertNotIn("Download the original", viewer)
        finally:
            conn = index_db.open_db(self.db_path)
            conn.execute("DELETE FROM photo WHERE kind = 'video'")
            conn.commit()
            conn.close()


if __name__ == "__main__":
    unittest.main()
