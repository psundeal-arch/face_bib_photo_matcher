"""This site's own index, seen through the backend interface."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import federation as fed
import gallery_db
import index_db
from federation import NoUsableFace, Query, Selfie
from local_backend import LocalBackend
from vector_store import VectorStore

SELFIE = Selfie(data=b"not-decoded-in-these-tests")


def unit(*values: float) -> np.ndarray:
    vec = np.zeros(512, dtype=np.float32)
    for i, v in enumerate(values):
        vec[i] = v
    return vec / float(np.linalg.norm(vec))


class LocalBackendFixture(unittest.TestCase):
    """A race with numbers and a picnic without, each with one album."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        store = VectorStore(root / "embeddings.f32")

        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        conn.execute(
            """INSERT INTO event (slug, label, event_date, bib_ocr_enabled)
               VALUES ('race', 'Race Day', '2026-10-04', 1)"""
        )
        conn.execute(
            """INSERT INTO event (slug, label, event_date, bib_ocr_enabled)
               VALUES ('picnic', 'Picnic', '2026-07-25', 0)"""
        )
        conn.execute("INSERT INTO event (slug, label) VALUES ('empty', 'Not Scanned Yet')")
        ids = {r["slug"]: int(r["event_id"]) for r in conn.execute("SELECT slug, event_id FROM event")}
        self.race_id, self.picnic_id = ids["race"], ids["picnic"]

        self.me = unit(1.0, 0.05)
        me_again = unit(0.95, 0.2)
        stranger = unit(0.0, 1.0)

        def album(event_id: int, report: str) -> int:
            cur = conn.execute(
                """INSERT INTO album (event_id, title, source_url, provider, report_file, scan_state)
                   VALUES (?, 'Album', 'https://photos.app.goo.gl/x', 'google_photos', ?, 'ready')""",
                (event_id, report),
            )
            return int(cur.lastrowid)

        def face(tag: str, vec: np.ndarray) -> dict:
            return {"face_hash": tag, "det_score": 0.9, "bbox": [10, 10, 90, 110], "embedding": vec.tolist()}

        index_db.write_images(
            conn,
            store,
            album(self.race_id, "race.json"),
            [
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/me",
                    "file_name": "me.jpg",
                    "faces": [face("me1", self.me)],
                    "bib_numbers": [{"number": "1234", "confidence": 0.9}],
                },
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/both",
                    "file_name": "both.jpg",
                    "faces": [face("me2", me_again), face("s1", stranger)],
                },
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/back",
                    "file_name": "back.jpg",
                    "faces": [],
                    "bib_numbers": [{"number": "1234", "confidence": 0.8}],
                },
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/other",
                    "file_name": "other.jpg",
                    "faces": [face("s2", stranger)],
                },
            ],
        )
        index_db.write_images(
            conn,
            store,
            album(self.picnic_id, "picnic.json"),
            [
                {
                    "source_url": "https://lh3.googleusercontent.com/pw/picnic",
                    "file_name": "picnic.jpg",
                    "faces": [face("me3", self.me)],
                }
            ],
        )
        conn.commit()

        reader = gallery_db.connect(self.db_path)
        self.addCleanup(reader.close)

        self.embedded = []

        def embedder(selfies):
            self.embedded.append(len(selfies))
            return [self.me for _ in selfies]

        self.backend = LocalBackend(self.db_path, embedder=embedder)
        self.events = {e.name: e for e in self.backend.list_events()}

    def search(self, event_name: str, **query) -> fed.EventResult:
        session = self.backend.start(Query(**query))
        return session.search(self.events[event_name])


class TestLocalEvents(LocalBackendFixture):
    def test_events_say_what_they_hold_and_what_they_can_be_searched_by(self) -> None:
        race, picnic = self.events["Race Day"], self.events["Picnic"]

        self.assertEqual((race.photo_count, race.face_count), (4, 4))
        self.assertEqual(race.capabilities, frozenset({fed.FACE, fed.BIB}))
        self.assertEqual(picnic.capabilities, frozenset({fed.FACE}))
        self.assertEqual(race.date, "2026-10-04")

    def test_an_event_with_nothing_scanned_is_not_offered_for_search(self) -> None:
        self.assertFalse(self.events["Not Scanned Yet"].searchable)

    def test_a_missing_database_is_this_backend_being_unavailable(self) -> None:
        backend = LocalBackend(Path(self.tmp.name) / "nope.db", embedder=lambda s: [])
        with self.assertRaises(fed.BackendUnavailable):
            backend.list_events()


class TestLocalSearch(LocalBackendFixture):
    def test_a_selfie_finds_the_photos_that_person_is_in_once_each(self) -> None:
        result = self.search("Race Day", selfies=[SELFIE])

        self.assertEqual(sorted(m.file_name for m in result.matches), ["both.jpg", "me.jpg"])
        self.assertTrue(all(m.tier == fed.CONFIDENT for m in result.matches))
        self.assertTrue(all(m.reasons == (fed.FACE,) for m in result.matches))

    def test_the_closest_face_comes_first(self) -> None:
        result = self.search("Race Day", selfies=[SELFIE])

        self.assertEqual([m.file_name for m in result.matches], ["me.jpg", "both.jpg"])
        self.assertLess(result.matches[0].score, result.matches[1].score)

    def test_a_number_also_finds_the_photo_with_no_face_in_it(self) -> None:
        result = self.search("Race Day", bib="1234")

        self.assertEqual(sorted(m.file_name for m in result.matches), ["back.jpg", "me.jpg"])
        self.assertTrue(all(fed.BIB in m.reasons for m in result.matches))

    def test_a_photo_matched_both_ways_says_so_and_leads(self) -> None:
        result = self.search("Race Day", selfies=[SELFIE], bib="1234")

        first = result.matches[0]
        self.assertEqual(first.file_name, "me.jpg")
        self.assertEqual(first.reasons, (fed.BIB, fed.FACE))
        self.assertEqual(len(result.matches), 3)

    def test_a_number_is_not_looked_for_where_numbers_were_never_read(self) -> None:
        result = self.search("Picnic", selfies=[SELFIE], bib="1234")

        self.assertEqual([m.file_name for m in result.matches], ["picnic.jpg"])
        self.assertEqual(result.matches[0].reasons, (fed.FACE,))

    def test_links_are_the_ones_the_website_uses(self) -> None:
        match = self.search("Picnic", selfies=[SELFIE]).matches[0]

        self.assertEqual(match.preview_url, "https://lh3.googleusercontent.com/pw/picnic=w800-h560-no")
        self.assertEqual(match.full_url, "https://lh3.googleusercontent.com/pw/picnic=d")
        self.assertFalse(match.urls_expire)

    def test_the_selfie_is_embedded_once_for_all_events(self) -> None:
        session = self.backend.start(Query(selfies=[SELFIE]))
        session.search(self.events["Race Day"])
        session.search(self.events["Picnic"])

        self.assertEqual(self.embedded, [1])

    def test_a_selfie_with_no_face_and_no_number_cannot_search(self) -> None:
        backend = LocalBackend(self.db_path, embedder=lambda selfies: [])
        with self.assertRaises(NoUsableFace):
            backend.start(Query(selfies=[SELFIE]))

    def test_a_selfie_with_no_face_still_searches_by_number(self) -> None:
        backend = LocalBackend(self.db_path, embedder=lambda selfies: [])
        result = backend.start(Query(selfies=[SELFIE], bib="1234")).search(self.events["Race Day"])

        self.assertEqual(sorted(m.file_name for m in result.matches), ["back.jpg", "me.jpg"])

    def test_it_runs_through_the_federated_search(self) -> None:
        outcome = fed.federated_search(
            [self.backend], Query(selfies=[SELFIE]), events=fed.event_filter(["race", "picnic"])
        )

        self.assertEqual({r.event.name: len(r.matches) for r in outcome.results},
                         {"Race Day": 2, "Picnic": 1})


if __name__ == "__main__":
    unittest.main()
