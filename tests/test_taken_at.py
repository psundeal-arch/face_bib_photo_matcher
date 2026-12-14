"""When a photograph was taken, and what it is good for."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gallery_db  # noqa: E402
import index_db  # noqa: E402
import photos_album_api as api  # noqa: E402
import scan_url_list  # noqa: E402
from vector_store import VectorStore  # noqa: E402


def item(media_id, url, taken_ms=None, video_ms=None):
    extras = {api.VIDEO_KEY: [video_ms]} if video_ms else {}
    return [media_id, [url, 1200, 800], taken_ms, None, None, None, None, None, None, extras]


class TestWhatTheAlbumSaysAboutTime(unittest.TestCase):
    def test_the_url_list_keeps_the_time_of_each_photograph(self) -> None:
        payload = api.url_list_payload("An album", "https://share", [
            item("a", "https://lh3/pw/a", taken_ms=1_797_000_000_000),
            item("b", "https://lh3/pw/b", taken_ms=1_797_000_060_000),
        ])
        self.assertEqual(payload["urls"], ["https://lh3/pw/a", "https://lh3/pw/b"])
        self.assertEqual(sorted(payload["taken_at"]), ["https://lh3/pw/a", "https://lh3/pw/b"])
        self.assertTrue(payload["taken_at"]["https://lh3/pw/a"].startswith("2026-"))

    def test_an_item_the_album_never_dated_is_simply_absent(self) -> None:
        payload = api.url_list_payload("An album", "https://share", [
            item("a", "https://lh3/pw/a"),
        ])
        self.assertEqual(payload["taken_at"], {})

    def test_a_videos_time_is_kept_too(self) -> None:
        """A video is not scanned, but it is shown, and it has a place in
        the evening like everything else."""
        payload = api.url_list_payload("An album", "https://share", [
            item("v", "https://lh3/pw/v", taken_ms=1_797_000_000_000, video_ms=4000),
        ])
        self.assertEqual(payload["urls"], [])
        self.assertIn("https://lh3/pw/v", payload["taken_at"])

    def test_the_scanner_reads_them_back(self) -> None:
        found = scan_url_list.taken_at_by_url(
            {"taken_at": {"https://lh3/pw/a": "2026-12-12T18:04:00+00:00", "": "x"}})
        self.assertEqual(found, {"https://lh3/pw/a": "2026-12-12T18:04:00+00:00"})

    def test_a_list_from_before_this_existed_is_not_an_error(self) -> None:
        self.assertEqual(scan_url_list.taken_at_by_url({"urls": ["a"]}), {})


class TestAPersonsPhotographsInOrder(unittest.TestCase):
    """Newest first, which is what someone looking for themselves wants."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        store = VectorStore(root / "embeddings.f32")
        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        self.event_id, album_id = index_db.ensure_scan_album(
            conn, "Gala", "reports/gala.json")
        self.album_id = album_id
        self.conn = conn
        self.store = store

    def add(self, name, taken_at):
        index_db.write_images(self.conn, self.store, self.album_id, [
            {"source_url": f"https://lh3/pw/{name}", "image_name": name, "status": "ok",
             "taken_at": taken_at,
             "faces": [{"face_hash": f"h{name}", "det_score": 0.9,
                        "bbox": {"left": 1, "top": 1, "right": 9, "bottom": 9},
                        "embedding": [0.3] * 512}]}])
        self.conn.commit()

    def link_all(self):
        self.conn.execute("INSERT OR IGNORE INTO person (person_id, created_at) VALUES ('p1','x')")
        self.conn.execute(
            """INSERT OR REPLACE INTO person_event (person_id, event_id, photo_count, face_count)
               VALUES ('p1', ?, 9, 9)""", (self.event_id,))
        for row in self.conn.execute("SELECT face_id FROM face"):
            self.conn.execute(
                "INSERT OR IGNORE INTO person_face (person_id, face_id, source) VALUES ('p1',?,'auto')",
                (row["face_id"],))
        self.conn.commit()
        return gallery_db.connect(self.db_path)

    def names(self, gallery):
        detail = gallery_db.person_detail(gallery, self.event_id, "p1")
        return [p["image_name"] for p in detail["photos"]]

    def test_the_newest_photograph_comes_first(self) -> None:
        self.add("early", "2026-12-12T18:00:00+00:00")
        self.add("late", "2026-12-12T23:30:00+00:00")
        self.add("middle", "2026-12-12T20:00:00+00:00")
        self.assertEqual(self.names(self.link_all()), ["late", "middle", "early"])

    def test_the_album_order_is_not_what_decides(self) -> None:
        """The album's own order is only roughly chronological: one item in
        seven sits out of place, mostly bursts a second apart."""
        self.add("aaa_shot_second", "2026-12-12T20:00:01+00:00")
        self.add("bbb_shot_first", "2026-12-12T20:00:00+00:00")
        self.assertEqual(self.names(self.link_all()),
                         ["aaa_shot_second", "bbb_shot_first"])

    def test_photographs_nobody_dated_fall_in_behind(self) -> None:
        """A RunSignup race has no times at all. Those must not scatter
        through the page as though they were the oldest."""
        self.add("undated_one", None)
        self.add("dated_old", "2020-01-01T00:00:00+00:00")
        self.add("undated_two", None)
        self.assertEqual(self.names(self.link_all()),
                         ["dated_old", "undated_one", "undated_two"])

    def test_with_no_times_at_all_the_order_is_the_one_it_always_had(self) -> None:
        self.add("b_photo", None)
        self.add("a_photo", None)
        self.assertEqual(self.names(self.link_all()), ["a_photo", "b_photo"])
