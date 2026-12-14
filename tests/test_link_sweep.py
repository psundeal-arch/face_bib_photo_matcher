"""Deciding that a photograph is gone, and refusing to decide too cheaply."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import index_db  # noqa: E402
import link_sweep  # noqa: E402
from vector_store import VectorStore  # noqa: E402


class FakeSession:
    """Answers by URL, and counts how often it was asked."""

    def __init__(self, codes):
        self.codes = codes
        self.asked = []
        self.headers = {}

    def get(self, url, timeout=0):
        base = url.split("=")[0]
        self.asked.append(base)
        code = self.codes.get(base, 200)
        if code == "boom":
            raise OSError("network went away")
        return type("R", (), {"status_code": code})()


class TestAskingWhetherAPhotographIsStillThere(unittest.TestCase):
    def test_a_refusal_means_gone(self) -> None:
        s = FakeSession({"https://lh3/pw/a": 403, "https://lh3/pw/b": 404})
        self.assertEqual(link_sweep.probe(s, "https://lh3/pw/a"), link_sweep.GONE)
        self.assertEqual(link_sweep.probe(s, "https://lh3/pw/b"), link_sweep.GONE)

    def test_a_timeout_is_not_evidence_of_anything(self) -> None:
        """A photograph that could not be reached has not been deleted."""
        s = FakeSession({"https://lh3/pw/a": "boom"})
        self.assertEqual(link_sweep.probe(s, "https://lh3/pw/a"), link_sweep.UNKNOWN)

    def test_a_server_error_is_not_evidence_either(self) -> None:
        s = FakeSession({"https://lh3/pw/a": 500})
        self.assertEqual(link_sweep.probe(s, "https://lh3/pw/a"), link_sweep.UNKNOWN)

    def test_it_asks_for_the_smallest_size(self) -> None:
        s = FakeSession({})
        link_sweep.probe(s, "https://lh3.googleusercontent.com/pw/AP1Gcz123456")
        self.assertEqual(len(s.asked), 1)


class TestWhatASampleSays(unittest.TestCase):
    def test_all_refused_means_the_album_is_gone(self) -> None:
        self.assertEqual(link_sweep.verdict({"a": "gone", "b": "gone"}), "gone")

    def test_one_alive_among_unknowns_means_leave_it_alone(self) -> None:
        self.assertEqual(link_sweep.verdict({"a": "alive", "b": "unknown"}), "alive")

    def test_all_unknown_decides_nothing(self) -> None:
        """Twelve timeouts are a network problem, not twelve deletions."""
        self.assertEqual(link_sweep.verdict({"a": "unknown", "b": "unknown"}), "mixed")

    def test_some_of_each_is_a_partly_deleted_album(self) -> None:
        self.assertEqual(link_sweep.verdict({"a": "alive", "b": "gone"}), "mixed")


class TestSweepingAnAlbum(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        store = VectorStore(root / "embeddings.f32")
        _, self.album_id = index_db.ensure_scan_album(conn, "Gala", "reports/gala.json")
        self.urls = [f"https://lh3/pw/p{i}" for i in range(60)]
        index_db.write_images(conn, store, self.album_id, [
            {"source_url": u, "image_name": f"{i}.jpg", "status": "ok", "faces": []}
            for i, u in enumerate(self.urls)
        ])
        conn.commit()
        self.conn = conn

    def test_an_album_that_is_whole_is_left_alone_after_one_sample(self) -> None:
        s = FakeSession({})
        state, gone = link_sweep.sweep_album(s, self.conn, self.album_id, "Gala")
        self.assertEqual((state, gone), ("whole", []))
        self.assertEqual(len(s.asked), link_sweep.FIRST_SAMPLE)

    def test_an_album_that_is_gone_is_confirmed_before_it_is_written_off(self) -> None:
        s = FakeSession({u: 403 for u in self.urls})
        state, gone = link_sweep.sweep_album(s, self.conn, self.album_id, "Gala")
        self.assertEqual(state, "gone")
        self.assertEqual(len(gone), 60)
        self.assertGreater(len(s.asked), link_sweep.FIRST_SAMPLE)

    def test_an_unlucky_first_sample_does_not_hide_a_live_album(self) -> None:
        """Twelve of sixty refusing is not sixty refusing. The wider sample
        finds the live ones and the album falls through to a full pass."""
        codes = {u: 403 for u in self.urls[:13]}
        s = FakeSession(codes)
        state, gone = link_sweep.sweep_album(s, self.conn, self.album_id, "Gala", seed=1)
        self.assertEqual(state, "partly gone")
        self.assertEqual(sorted(gone), sorted(u for u in self.urls[:13] if u in codes))

    def test_a_partly_deleted_album_is_asked_photograph_by_photograph(self) -> None:
        codes = {u: 404 for u in self.urls[::2]}
        s = FakeSession(codes)
        state, gone = link_sweep.sweep_album(s, self.conn, self.album_id, "Gala")
        self.assertEqual(state, "partly gone")
        self.assertEqual(len(gone), 30)

    def test_marking_hides_them_and_counts_only_what_changed(self) -> None:
        when = "2026-12-14T00:00:00+00:00"
        self.assertEqual(link_sweep.mark_gone(self.conn, self.urls[:5], when), 5)
        self.conn.commit()
        self.assertEqual(link_sweep.mark_gone(self.conn, self.urls[:5], when), 0)
        left = self.conn.execute(
            "SELECT COUNT(*) FROM photo WHERE unavailable_at IS NULL"
        ).fetchone()[0]
        self.assertEqual(left, 55)

    def test_what_is_already_hidden_is_not_asked_about_again(self) -> None:
        link_sweep.mark_gone(self.conn, self.urls[:50], "2026-12-14T00:00:00+00:00")
        self.conn.commit()
        self.assertEqual(len(link_sweep.album_photos(self.conn, self.album_id)), 10)


if __name__ == "__main__":
    unittest.main()


class TestAnAlbumWeCannotAskAbout(unittest.TestCase):
    """A Drive thumbnail is served by us, from our own cache. Asking for it
    says whether the cache is warm, not whether the file is still there."""

    def test_a_drive_photograph_is_not_probeable(self) -> None:
        self.assertFalse(link_sweep.can_probe(
            "https://drive.google.com/file/d/1oasknRkTJq4GW_aXLk5gawhV0fATMeWl/view"
        ))

    def test_a_google_photos_one_is(self) -> None:
        self.assertTrue(link_sweep.can_probe(
            "https://lh3.googleusercontent.com/pw/AP1GczSomethingLongEnough"
        ))

    def test_such_an_album_is_skipped_rather_than_guessed_at(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        conn = index_db.open_db(root / "index.db")
        self.addCleanup(conn.close)
        store = VectorStore(root / "embeddings.f32")
        _, album_id = index_db.ensure_scan_album(conn, "Drive", "reports/drive.json")
        index_db.write_images(conn, store, album_id, [
            {"source_url": "https://drive.google.com/file/d/1oasknRkTJq4GW_aXLk5gawhV0f/view",
             "image_name": "a.jpg", "status": "ok", "faces": []},
        ])
        conn.commit()
        s = FakeSession({})
        state, gone = link_sweep.sweep_album(s, conn, album_id, "Drive")
        self.assertEqual((state, gone), ("not asked", []))
        self.assertEqual(s.asked, [])
