"""The website's read layer, exercised against a database built by hand.

These tests are about what a visitor sees: the three ways into a photo
(number, exact face, likeness), what is hidden when a photo disappears from
its source, and the people gallery.
"""

import hashlib
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gallery_db
import index_db
from vector_store import VectorStore


def unit(*values: float) -> np.ndarray:
    """A 512-d unit vector whose first few components are given."""
    vec = np.zeros(512, dtype=np.float32)
    for i, v in enumerate(values):
        vec[i] = v
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm else vec


def face_hash(tag: str) -> str:
    return hashlib.sha256(tag.encode("utf-8")).hexdigest()


class GalleryFixture(unittest.TestCase):
    """One event, one album, photos with faces, numbers and vectors."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        self.store = VectorStore(root / "embeddings.f32")

        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        conn.execute(
            "INSERT INTO event (slug, label, bib_ocr_enabled) VALUES ('race', 'Race Day', 1)"
        )
        self.event_id = int(conn.execute("SELECT event_id FROM event").fetchone()[0])
        conn.execute(
            """INSERT INTO event (slug, label, bib_ocr_enabled)
               VALUES ('picnic', 'Picnic', 0)"""
        )
        self.picnic_id = int(
            conn.execute("SELECT event_id FROM event WHERE slug = 'picnic'").fetchone()[0]
        )
        conn.execute(
            """INSERT INTO album (event_id, title, source_url, provider, report_file,
                                  scan_state)
               VALUES (?, 'Finish Line', 'https://photos.app.goo.gl/album', 'google_photos',
                       'race.json', 'ready')""",
            (self.event_id,),
        )
        self.album_id = int(conn.execute("SELECT album_id FROM album").fetchone()[0])

        # Four faces: two of one person, one of another, plus a photo with a
        # number and no face at all.
        self.vectors = {
            "a1": unit(1.0, 0.05),
            "a2": unit(0.95, 0.2),
            "b1": unit(0.0, 1.0),
        }
        images = [
            {
                "source_url": "https://photos.example/p1",
                "file_name": "p1.jpg",
                "width": 4000,
                "height": 3000,
                "faces": [
                    {
                        "face_hash": face_hash("a1"),
                        "det_score": 0.9,
                        "bbox": [100, 100, 200, 220],
                        "embedding": self.vectors["a1"].tolist(),
                    }
                ],
                "bib_numbers": [{"number": "1234", "confidence": 0.9}],
            },
            {
                "source_url": "https://photos.example/p2",
                "file_name": "p2.jpg",
                "width": 4000,
                "height": 3000,
                "faces": [
                    {
                        "face_hash": face_hash("a2"),
                        "det_score": 0.8,
                        "bbox": [300, 150, 400, 270],
                        "embedding": self.vectors["a2"].tolist(),
                    },
                    {
                        "face_hash": face_hash("b1"),
                        "det_score": 0.7,
                        "bbox": [900, 150, 1000, 270],
                        "embedding": self.vectors["b1"].tolist(),
                    },
                ],
            },
            {
                # A number read off a back, with no face found in the photo.
                "source_url": "https://photos.example/p3",
                "file_name": "p3.jpg",
                "faces": [],
                "bib_numbers": [{"number": "1234", "confidence": 0.8}],
            },
            {
                "source_url": "https://photos.example/gone",
                "file_name": "gone.jpg",
                "status": "unavailable",
                "faces": [],
                "bib_numbers": [{"number": "1234", "confidence": 0.8}],
            },
        ]
        index_db.write_images(conn, self.store, self.album_id, images)
        conn.commit()
        self.conn = gallery_db.connect(self.db_path)
        self.addCleanup(self.conn.close)


class TestEventLookup(GalleryFixture):
    def test_an_event_is_found_by_the_label_the_site_uses(self) -> None:
        event = gallery_db.event_by_label(self.conn, "Race Day")
        self.assertIsNotNone(event)
        self.assertEqual(int(event["event_id"]), self.event_id)

    def test_an_unknown_label_is_not_an_error(self) -> None:
        self.assertIsNone(gallery_db.event_by_label(self.conn, "No Such Race"))

    def test_an_event_without_numbers_says_so(self) -> None:
        self.assertTrue(gallery_db.event_has_bibs(self.conn, self.event_id))
        self.assertFalse(gallery_db.event_has_bibs(self.conn, self.picnic_id))


class TestMatching(GalleryFixture):
    def match(self, bib="", hashes=None, embeddings=None, threshold=1.0):
        return gallery_db.match_in_event(
            self.conn,
            self.store,
            self.event_id,
            bib_number=bib,
            query_face_hashes=hashes or [],
            query_embeddings=embeddings or [],
            embedding_threshold=threshold,
        )

    def photos(self, result):
        return {m["source_url"].rsplit("/", 1)[-1] for m in result["matches"]}

    def test_a_number_finds_photos_with_no_face_in_them(self) -> None:
        result = self.match(bib="1234")
        self.assertEqual(self.photos(result), {"p1", "p3"})
        self.assertTrue(all(m["bib_match"] for m in result["matches"]))

    def test_a_photo_gone_from_its_source_is_never_offered(self) -> None:
        self.assertNotIn("gone", self.photos(self.match(bib="1234")))

    def test_an_exact_face_matches_without_any_vector_search(self) -> None:
        result = self.match(hashes=[face_hash("b1")])
        self.assertEqual(self.photos(result), {"p2"})
        match = result["matches"][0]
        self.assertTrue(match["hash_match"])
        self.assertEqual(match["candidate_face_hash"], face_hash("b1"))

    def test_a_likeness_finds_the_same_person_in_another_photo(self) -> None:
        result = self.match(embeddings=[self.vectors["a1"]])
        self.assertEqual(self.photos(result), {"p1", "p2"})
        for match in result["matches"]:
            self.assertTrue(match["embedding_match"])
            self.assertLessEqual(match["embedding_distance"], 1.0)

    def test_a_stricter_threshold_drops_the_looser_likeness(self) -> None:
        result = self.match(embeddings=[self.vectors["a1"]], threshold=0.1)
        self.assertEqual(self.photos(result), {"p1"})

    def test_the_distance_is_the_same_number_the_old_scan_showed(self) -> None:
        result = self.match(embeddings=[self.vectors["a1"]])
        by_photo = {m["source_url"].rsplit("/", 1)[-1]: m for m in result["matches"]}
        expected = float(
            np.linalg.norm(self.vectors["a1"] - self.vectors["a2"])
        )
        self.assertAlmostEqual(by_photo["p2"]["embedding_distance"], expected, places=4)

    def test_a_threshold_converts_to_the_same_cut_in_cosine(self) -> None:
        # |a-b|^2 = 2 - 2cos for unit vectors, which is what lets the search
        # run as a dot product without moving the cut.
        for threshold in (0.5, 1.0, 1.2):
            cosine = gallery_db.cosine_floor(threshold)
            self.assertAlmostEqual(gallery_db.l2_from_cosine(cosine), threshold, places=6)

    def test_all_three_ways_in_report_on_the_same_photo_once_each(self) -> None:
        result = self.match(
            bib="1234", hashes=[face_hash("a1")], embeddings=[self.vectors["a1"]]
        )
        p1 = [m for m in result["matches"] if m["source_url"].endswith("p1")]
        self.assertEqual(len(p1), 1)
        self.assertTrue(p1[0]["bib_match"] and p1[0]["hash_match"] and p1[0]["embedding_match"])

    def test_nothing_asked_means_nothing_found(self) -> None:
        self.assertEqual(self.match()["matches"], [])

    def test_the_records_carry_what_the_pages_above_render(self) -> None:
        match = self.match(bib="1234")["matches"][0]
        for key in (
            "report_file", "album_url", "album_title", "image_name", "source_url",
            "media_index", "bib_match", "face_id", "candidate_face_hash",
            "hash_match", "embedding_match", "embedding_distance",
        ):
            self.assertIn(key, match)

    def set_scan_state(self, state: str) -> None:
        self.conn.close()
        writable = index_db.open_db(self.db_path)
        writable.execute("UPDATE album SET scan_state = ?", (state,))
        writable.commit()
        writable.close()
        self.conn = gallery_db.connect(self.db_path)

    def test_an_album_still_scanning_is_searched_as_far_as_it_has_got(self) -> None:
        """What has been read is true, so it is shown.

        This used to answer "nothing found" until a scan finished, which for a
        two-thousand-photo album meant hours of a race being invisible while
        its photographs were already in the database. A partly scanned album
        holds fewer photographs than it will, not wrong ones, and the pages
        that show one say it is still being scanned.
        """
        self.set_scan_state("scanning")
        self.assertEqual(self.photos(self.match(bib="1234")), {"p1", "p3"})

    def test_an_album_whose_scan_failed_stays_hidden(self) -> None:
        """A failed scan stopped somewhere unknown; that is not a gallery."""
        self.set_scan_state("failed")
        self.assertEqual(self.match(bib="1234")["matches"], [])


class TestPersons(GalleryFixture):
    def setUp(self) -> None:
        super().setUp()
        sidecar = Path(self.tmp.name) / "race.persons.json"
        sidecar.write_text(
            json.dumps(
                {
                    "album_title": "Finish Line",
                    "person_count": 2,
                    "persons": [
                        {
                            "person_id": "person-a",
                            "face_count": 2,
                            "photo_count": 2,
                            "bib": {"number": "1234", "support": 2},
                            "division": "Open",
                            "face_hashes": [face_hash("a1"), face_hash("a2")],
                            "representative": {
                                "image_name": "p1.jpg",
                                "source_url": "https://photos.example/p1",
                                "face_crop": "deadbeef" * 2,
                            },
                            "photos": [
                                {
                                    "source_url": "https://photos.example/p1",
                                    "face_hashes": [face_hash("a1")],
                                },
                                {
                                    "source_url": "https://photos.example/p2",
                                    "face_hashes": [face_hash("a2")],
                                },
                            ],
                        },
                        {
                            "person_id": "person-b",
                            "face_count": 1,
                            "photo_count": 1,
                            "face_hashes": [face_hash("b1")],
                            "representative": {},
                            "photos": [
                                {
                                    "source_url": "https://photos.example/p2",
                                    "face_hashes": [face_hash("b1")],
                                }
                            ],
                        },
                    ],
                }
            )
        )
        writable = index_db.open_db(self.db_path)
        index_db.ingest_persons(writable, sidecar, self.event_id)
        writable.commit()
        writable.close()
        self.conn.close()
        self.conn = gallery_db.connect(self.db_path)

    def test_the_gallery_lists_everyone_most_photographed_first(self) -> None:
        persons = gallery_db.persons_for_event(self.conn, self.event_id)
        self.assertEqual([p["pid"] for p in persons], ["person-a", "person-b"])
        self.assertEqual(persons[0]["bib"], {"number": "1234", "support": 2})
        self.assertIsNone(persons[1]["bib"])

    def test_the_count_matches_the_list(self) -> None:
        self.assertEqual(
            gallery_db.person_count(self.conn, self.event_id),
            len(gallery_db.persons_for_event(self.conn, self.event_id)),
        )

    def test_a_card_keeps_the_crop_the_clustering_chose(self) -> None:
        persons = gallery_db.persons_for_event(self.conn, self.event_id)
        self.assertEqual(persons[0]["representative"]["face_crop"], "deadbeef" * 2)

    def test_a_card_without_a_stored_crop_gets_one_from_the_face_box(self) -> None:
        rep = gallery_db.persons_for_event(self.conn, self.event_id)[1]["representative"]
        self.assertTrue(rep.get("face_crop") or rep.get("face_box"))
        self.assertEqual(rep["image_name"], "p2.jpg")

    def test_a_person_page_lists_their_photos(self) -> None:
        person = gallery_db.person_detail(self.conn, self.event_id, "person-a")
        self.assertIsNotNone(person)
        self.assertEqual(
            [p["image_name"] for p in person["photos"]], ["p1.jpg", "p2.jpg"]
        )
        self.assertTrue(person["photos"][0]["preview_url"])
        self.assertTrue(person["photos"][0]["download_url"])

    def test_an_old_shared_link_still_opens_the_right_person(self) -> None:
        person = gallery_db.person_detail(self.conn, self.event_id, "race::person-a")
        self.assertIsNotNone(person)
        self.assertEqual(person["person_id"], "person-a")

    def test_an_unknown_person_is_not_found(self) -> None:
        self.assertIsNone(gallery_db.person_detail(self.conn, self.event_id, "nobody"))


class TestPhotoLookup(GalleryFixture):
    def test_a_photo_is_found_by_the_id_its_source_gave_it(self) -> None:
        writable = index_db.open_db(self.db_path)
        writable.execute(
            "UPDATE photo SET external_id = 'drive-file-1' WHERE file_name = 'p1.jpg'"
        )
        writable.commit()
        writable.close()
        conn = gallery_db.connect(self.db_path)
        row = gallery_db.photo_by_external_id(conn, "drive-file-1")
        self.assertIsNotNone(row)
        self.assertEqual(row["file_name"], "p1.jpg")

    def test_an_id_that_is_not_in_the_index_is_refused(self) -> None:
        # The serving route exists to avoid fetching whatever it is asked to.
        self.assertIsNone(
            gallery_db.photo_by_external_id(self.conn, "someone-elses-file")
        )


if __name__ == "__main__":
    unittest.main()


class TestEventWithoutNumbers(GalleryFixture):
    """At a picnic every number is a year on a T-shirt."""

    def setUp(self) -> None:
        super().setUp()
        writable = index_db.open_db(self.db_path)
        writable.execute(
            """INSERT INTO person (person_id, created_at, status)
               VALUES ('picnic-person', '2026-01-01', 'active')"""
        )
        writable.execute(
            """INSERT INTO person_event (person_id, event_id, photo_count, face_count,
                                         bib, bib_support, division)
               VALUES ('picnic-person', ?, 3, 3, '2016', 2, 'Open')""",
            (self.picnic_id,),
        )
        writable.commit()
        writable.close()
        self.conn.close()
        self.conn = gallery_db.connect(self.db_path)

    def test_the_gallery_shows_no_number_for_such_an_event(self) -> None:
        person = gallery_db.persons_for_event(self.conn, self.picnic_id)[0]
        self.assertIsNone(person["bib"])
        self.assertIsNone(person["division"])

    def test_the_person_page_shows_none_either(self) -> None:
        person = gallery_db.person_detail(self.conn, self.picnic_id, "picnic-person")
        self.assertIsNone(person["bib"])

    def test_an_event_that_does_read_numbers_still_shows_them(self) -> None:
        persons = gallery_db.persons_for_event(self.conn, self.event_id)
        self.assertTrue(all("bib" in p for p in persons))


class TestCentroid(unittest.TestCase):
    """Several photos of one person average into a steadier query."""

    def setUp(self) -> None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "website"))
        import app as site

        self.site = site

    def test_two_vectors_average_to_a_unit_vector_between_them(self) -> None:
        a = np.array([1.0, 0.0] + [0.0] * 510, dtype=np.float32)
        b = np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)

        centroid = self.site.centroid_of([a, b])

        self.assertAlmostEqual(float(np.linalg.norm(centroid)), 1.0, places=5)
        self.assertAlmostEqual(float(centroid[0]), float(centroid[1]), places=5)

    def test_one_photo_needs_no_centroid(self) -> None:
        a = np.array([1.0] + [0.0] * 511, dtype=np.float32)
        self.assertIsNone(self.site.centroid_of([a]))

    def test_nothing_to_average_is_not_an_error(self) -> None:
        self.assertIsNone(self.site.centroid_of([]))

    def test_length_does_not_sway_the_average(self) -> None:
        # A longer vector must not outvote the others: they are normalized first.
        a = np.array([1.0, 0.0] + [0.0] * 510, dtype=np.float32) * 10.0
        b = np.array([0.0, 1.0] + [0.0] * 510, dtype=np.float32)

        centroid = self.site.centroid_of([a, b])

        self.assertAlmostEqual(float(centroid[0]), float(centroid[1]), places=5)


class TestTheEventGallery(GalleryFixture):
    """The grid of an event's photographs, and one photograph in it.

    Until this existed the only way to see an event's photos was to be found
    in them: enter a number, or upload a selfie, or open somebody's person
    page. A visitor who is in none of the photographs could see nothing.
    """

    def setUp(self) -> None:
        super().setUp()
        writable = index_db.open_db(self.db_path)
        writable.execute(
            """INSERT INTO person (person_id, created_at, status)
               VALUES ('runner-a', '2026-01-01', 'active')"""
        )
        writable.execute(
            """INSERT INTO person_event (person_id, event_id, photo_count, face_count)
               VALUES ('runner-a', ?, 2, 2)""",
            (self.event_id,),
        )
        # Both of runner-a's faces: one in p1, one in p2.
        writable.executemany(
            "INSERT INTO person_face (person_id, face_id, source) VALUES ('runner-a', ?, 'auto')",
            [
                (int(row["face_id"]),)
                for row in writable.execute(
                    """SELECT f.face_id FROM face f JOIN photo p ON p.photo_id = f.photo_id
                        WHERE p.file_name IN ('p1.jpg', 'p2.jpg')
                        ORDER BY f.face_id LIMIT 2"""
                )
            ],
        )
        writable.commit()
        writable.close()
        self.conn = gallery_db.connect(self.db_path)

    def names(self, photos):
        return [p["image_name"] for p in photos]

    def photo_id_of(self, file_name: str) -> int:
        return int(
            self.conn.execute(
                "SELECT photo_id FROM photo WHERE file_name = ?", (file_name,)
            ).fetchone()[0]
        )

    def test_the_grid_leaves_out_a_photo_the_source_has_dropped(self) -> None:
        photos = gallery_db.photos_for_event(self.conn, self.event_id)
        self.assertEqual(self.names(photos), ["p1.jpg", "p2.jpg", "p3.jpg"])
        self.assertEqual(gallery_db.event_photo_count(self.conn, self.event_id), 3)

    def test_paging_walks_the_whole_event_exactly_once(self) -> None:
        seen, after = [], 0
        while True:
            page = gallery_db.photos_for_event(self.conn, self.event_id, after=after, limit=2)
            if not page:
                break
            seen += self.names(page)
            after = page[-1]["photo_id"]
        self.assertEqual(seen, ["p1.jpg", "p2.jpg", "p3.jpg"])

    def test_a_tile_carries_all_three_sizes_and_its_face_count(self) -> None:
        """The grid, the viewer and the download button each want a different
        URL, and the badge wants to know how many faces are in the tile."""
        tile = gallery_db.photos_for_event(self.conn, self.event_id)[0]
        for key in ("thumb_url", "preview_url", "download_url"):
            self.assertTrue(tile[key], key)
        self.assertEqual(tile["face_count"], 1)
        self.assertEqual(tile["kind"], "image")

    def test_a_photo_knows_who_is_in_it(self) -> None:
        detail = gallery_db.photo_detail(self.conn, self.event_id, self.photo_id_of("p1.jpg"))
        self.assertEqual([p["pid"] for p in detail["persons"]], ["runner-a"])
        self.assertEqual(detail["persons"][0]["photo_count"], 2)
        self.assertEqual(detail["bibs"], ["1234"])

    def test_a_photo_with_nobody_in_it_still_opens(self) -> None:
        detail = gallery_db.photo_detail(self.conn, self.event_id, self.photo_id_of("p3.jpg"))
        self.assertEqual(detail["persons"], [])
        self.assertEqual(detail["bibs"], ["1234"])
        self.assertEqual(detail["face_count"], 0)

    def test_the_viewer_can_walk_forwards_and_backwards(self) -> None:
        first = gallery_db.photo_detail(self.conn, self.event_id, self.photo_id_of("p1.jpg"))
        middle = gallery_db.photo_detail(self.conn, self.event_id, self.photo_id_of("p2.jpg"))
        last = gallery_db.photo_detail(self.conn, self.event_id, self.photo_id_of("p3.jpg"))
        self.assertIsNone(first["prev_id"])
        self.assertEqual(first["next_id"], middle["photo_id"])
        self.assertEqual(middle["prev_id"], first["photo_id"])
        self.assertEqual(last["next_id"], None)
        self.assertEqual([first["position"], middle["position"], last["position"]], [1, 2, 3])

    def test_a_photo_the_source_dropped_is_not_openable(self) -> None:
        gone = int(
            self.conn.execute(
                "SELECT photo_id FROM photo WHERE file_name = 'gone.jpg'"
            ).fetchone()[0]
        )
        self.assertIsNone(gallery_db.photo_detail(self.conn, self.event_id, gone))

    def test_a_photo_of_another_event_is_not_openable_through_this_one(self) -> None:
        self.assertIsNone(
            gallery_db.photo_detail(self.conn, self.picnic_id, self.photo_id_of("p1.jpg"))
        )

    def test_an_event_that_reads_no_numbers_shows_none(self) -> None:
        """A year on a T-shirt is not a bib, so a picnic photo carries none."""
        writable = index_db.open_db(self.db_path)
        writable.execute(
            """INSERT INTO album (event_id, title, source_url, provider, report_file,
                                  scan_state)
               VALUES (?, 'Picnic', 'https://photos.example/picnic', 'google_photos',
                       'picnic.json', 'ready')""",
            (self.picnic_id,),
        )
        picnic_album = int(writable.execute("SELECT MAX(album_id) FROM album").fetchone()[0])
        index_db.write_images(
            writable,
            self.store,
            picnic_album,
            [
                {
                    "source_url": "https://photos.example/pic1",
                    "file_name": "pic1.jpg",
                    "faces": [],
                    "bib_numbers": [{"number": "2016", "confidence": 0.9}],
                }
            ],
        )
        writable.commit()
        writable.close()
        self.conn = gallery_db.connect(self.db_path)
        detail = gallery_db.photo_detail(
            self.conn, self.picnic_id, self.photo_id_of("pic1.jpg")
        )
        self.assertEqual(detail["bibs"], [])


class TestAGalleryOlderThanItsSchema(GalleryFixture):
    """The site is read-only, so it meets a database the migration has not
    reached yet: the columns arrive on the next write-open, which may be hours
    away if a scan is in the middle of a long album."""

    def test_the_grid_still_renders_without_the_media_kind_columns(self) -> None:
        self.conn.close()
        writable = index_db.open_db(self.db_path)
        writable.execute("ALTER TABLE photo DROP COLUMN kind")
        writable.execute("ALTER TABLE photo DROP COLUMN duration_ms")
        writable.commit()
        writable.close()
        self.conn = gallery_db.connect(self.db_path)

        photos = gallery_db.photos_for_event(self.conn, self.event_id)
        self.assertEqual([p["image_name"] for p in photos], ["p1.jpg", "p2.jpg", "p3.jpg"])
        self.assertEqual({p["kind"] for p in photos}, {"image"})

        photo_id = int(
            self.conn.execute(
                "SELECT photo_id FROM photo WHERE file_name = 'p1.jpg'"
            ).fetchone()[0]
        )
        detail = gallery_db.photo_detail(self.conn, self.event_id, photo_id)
        self.assertEqual(detail["image_name"], "p1.jpg")
        self.assertIsNone(detail["duration_ms"])


class TestWhatAPhotographIsCalled(unittest.TestCase):
    """A Google Photos album gives no file names, only the id in the URL."""

    def test_a_real_file_name_is_kept(self) -> None:
        self.assertEqual(gallery_db.display_label("BE7I4001.JPG", 7), "BE7I4001.JPG")
        self.assertEqual(gallery_db.display_label("a/b/two.jpeg", 7), "two.jpeg")

    def test_an_opaque_id_becomes_the_photo_s_place_in_the_album(self) -> None:
        self.assertEqual(gallery_db.display_label("AP1GczOXS7C8aJsVJWmbVbxc", 42), "Photo 42")

    def test_a_photo_with_neither_is_still_called_something(self) -> None:
        self.assertEqual(gallery_db.display_label("", None), "Photo")
        self.assertEqual(gallery_db.display_label(None, 0), "Photo")


class TestAVideoInTheGallery(GalleryFixture):
    """A video is listed and played, never scanned.

    A face caught mid-movement is blurrier than any photograph of the same
    person, so reading one would add noise to the clustering and nothing to
    the search. What a visitor wants is to see it is there and to play it.
    """

    def setUp(self) -> None:
        super().setUp()
        writable = index_db.open_db(self.db_path)
        self.stats = index_db.write_videos(
            writable,
            self.album_id,
            [
                {
                    "id": "drive-video-1",
                    "name": "toast.mp4",
                    "url": "https://drive.google.com/file/d/drive-video-1/view",
                    "duration_ms": 2740000,
                    "width": 1920,
                    "height": 1080,
                }
            ],
        )
        writable.commit()
        writable.close()
        self.conn = gallery_db.connect(self.db_path)

    def video(self):
        return gallery_db.photos_for_event(self.conn, self.event_id, kind="video")[0]

    def test_the_grid_shows_photographs_until_it_is_asked_for_videos(self) -> None:
        """A forty-minute video between two snapshots is not a tile anyone
        wants to scroll past, so the two are separate views."""
        self.assertEqual(self.stats, {"videos": 1, "videos_new": 1, "faces_dropped": 0})
        default = [p["image_name"] for p in gallery_db.photos_for_event(self.conn, self.event_id)]
        self.assertEqual(default, ["p1.jpg", "p2.jpg", "p3.jpg"])
        videos = [
            p["image_name"]
            for p in gallery_db.photos_for_event(self.conn, self.event_id, kind="video")
        ]
        self.assertEqual(videos, ["toast.mp4"])
        both = [
            p["image_name"]
            for p in gallery_db.photos_for_event(self.conn, self.event_id, kind=None)
        ]
        self.assertEqual(len(both), 4)

    def test_the_counts_say_how_many_of_each_there_are(self) -> None:
        counts = gallery_db.event_media_counts(self.conn, self.event_id)
        self.assertEqual(counts, {"image": 3, "video": 1})

    def test_it_carries_its_length_and_a_player(self) -> None:
        video = self.video()
        self.assertEqual(video["duration_ms"], 2740000)
        self.assertEqual(
            video["player_url"], "https://drive.google.com/file/d/drive-video-1/preview"
        )

    def test_its_download_button_goes_to_the_source_not_to_us(self) -> None:
        """We never serve video bytes, so there is no "original" here."""
        self.assertEqual(
            self.video()["download_url"],
            "https://drive.google.com/file/d/drive-video-1/view",
        )

    def test_it_has_no_faces_and_is_not_counted_as_a_person(self) -> None:
        self.assertEqual(self.video()["face_count"], 0)

    def test_listing_it_twice_does_not_duplicate_it(self) -> None:
        writable = index_db.open_db(self.db_path)
        again = index_db.write_videos(
            writable,
            self.album_id,
            [
                {
                    "id": "drive-video-1",
                    "name": "toast.mp4",
                    "url": "https://drive.google.com/file/d/drive-video-1/view",
                    "duration_ms": 2740000,
                }
            ],
        )
        writable.commit()
        writable.close()
        self.assertEqual(again, {"videos": 1, "videos_new": 0, "faces_dropped": 0})
        self.conn = gallery_db.connect(self.db_path)
        videos = gallery_db.photos_for_event(self.conn, self.event_id, kind="video")
        self.assertEqual(len(videos), 1)

    def test_a_photograph_is_still_a_photograph(self) -> None:
        photo = next(
            p for p in gallery_db.photos_for_event(self.conn, self.event_id)
            if p["image_name"] == "p1.jpg"
        )
        self.assertEqual(photo["kind"], "image")
        self.assertEqual(photo["player_url"], "")

    def test_the_arrows_do_not_lead_out_of_the_videos(self) -> None:
        """Paging out of a video into a photograph would contradict the
        switch the visitor used to get here."""
        video = self.video()
        detail = gallery_db.photo_detail(self.conn, self.event_id, video["photo_id"])
        self.assertIsNone(detail["prev_id"])
        self.assertIsNone(detail["next_id"])
        self.assertEqual(detail["position"], 1)

        first_photo = gallery_db.photos_for_event(self.conn, self.event_id)[0]
        photo_detail = gallery_db.photo_detail(
            self.conn, self.event_id, first_photo["photo_id"]
        )
        self.assertNotEqual(photo_detail["next_id"], video["photo_id"])


class TestAVideoIsCalledByItsName(unittest.TestCase):
    def test_a_video_file_name_survives(self) -> None:
        self.assertEqual(gallery_db.display_label("speeches.mp4", 3), "speeches.mp4")
        self.assertEqual(gallery_db.display_label("IMG_0042.MOV", 3), "IMG_0042.MOV")


class TestAPhotographThatTurnsOutToBeAVideo(unittest.TestCase):
    """Google Photos serves a video's poster frame at its media URL, so a
    video listed after the scan has already read it arrives with faces."""

    def setUp(self) -> None:
        self.dir = tempfile.mkdtemp()
        root = Path(self.dir)
        self.db_path = root / "index.db"
        conn = index_db.open_db(self.db_path)
        store = VectorStore(root / "embeddings.f32")
        self.event_id, self.album_id = index_db.ensure_scan_album(
            conn, "Gala", "reports/gala.json"
        )
        index_db.write_images(conn, store, self.album_id, [
            {
                "source_url": "https://lh3.googleusercontent.com/pw/AP1GczVideoPoster",
                "image_name": "clip.jpg",
                "status": "ok",
                "faces": [
                    {"face_hash": "h1", "det_score": 0.9,
                     "bbox": {"left": 1, "top": 1, "right": 9, "bottom": 9},
                     "embedding": [0.1] * 512},
                ],
            },
        ])
        conn.commit()
        self.conn = conn
        self.store = store

    def tearDown(self) -> None:
        self.conn.close()
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_listing_it_as_a_video_takes_its_faces_away(self) -> None:
        before = self.conn.execute("SELECT COUNT(*) FROM face").fetchone()[0]
        self.assertEqual(before, 1)

        stats = index_db.write_videos(self.conn, self.album_id, [
            {
                "id": "AF1QipItem",
                "name": "AF1QipItem",
                "duration_ms": 44597,
                "width": 1920,
                "height": 1080,
                "url": "https://lh3.googleusercontent.com/pw/AP1GczVideoPoster",
            },
        ])
        self.conn.commit()

        self.assertEqual(stats["faces_dropped"], 1)
        self.assertEqual(self.conn.execute("SELECT COUNT(*) FROM face").fetchone()[0], 0)
        row = self.conn.execute("SELECT kind, duration_ms FROM photo").fetchone()
        self.assertEqual((row[0], row[1]), ("video", 44597))

    def test_it_is_no_longer_among_the_photographs(self) -> None:
        index_db.write_videos(self.conn, self.album_id, [
            {"id": "AF1QipItem", "name": "AF1QipItem", "duration_ms": 44597,
             "url": "https://lh3.googleusercontent.com/pw/AP1GczVideoPoster"},
        ])
        self.conn.commit()
        gallery = gallery_db.connect(self.db_path)
        self.assertEqual(gallery_db.photos_for_event(gallery, self.event_id), [])
        videos = gallery_db.photos_for_event(gallery, self.event_id, kind="video")
        self.assertEqual(len(videos), 1)
        self.assertEqual(videos[0]["duration_ms"], 44597)


class TestCountingAnEventsFaces(unittest.TestCase):
    """The number that says what the gallery is for."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        store = VectorStore(root / "embeddings.f32")
        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        self.event_id, album_id = index_db.ensure_scan_album(
            conn, "Gala", "reports/gala.json"
        )
        index_db.write_images(conn, store, album_id, [
            {"source_url": "https://lh3/pw/a", "image_name": "a.jpg", "status": "ok",
             "faces": [{"face_hash": f"a{i}", "det_score": 0.9,
                        "bbox": {"left": 1, "top": 1, "right": 9, "bottom": 9},
                        "embedding": [0.1] * 512} for i in range(3)]},
            {"source_url": "https://lh3/pw/b", "image_name": "b.jpg", "status": "ok",
             "faces": [{"face_hash": "b0", "det_score": 0.9,
                        "bbox": {"left": 1, "top": 1, "right": 9, "bottom": 9},
                        "embedding": [0.2] * 512}]},
            {"source_url": "https://lh3/pw/c", "image_name": "c.jpg", "status": "ok",
             "faces": []},
        ])
        conn.commit()
        self.conn = conn

    def test_it_counts_every_face_in_the_event(self) -> None:
        gallery = gallery_db.connect(self.db_path)
        self.assertEqual(gallery_db.event_face_count(gallery, self.event_id), 4)

    def test_a_photograph_that_has_gone_takes_its_faces_out_of_the_count(self) -> None:
        self.conn.execute(
            "UPDATE photo SET unavailable_at = '2026-01-01' WHERE source_url = ?",
            ("https://lh3/pw/a",),
        )
        self.conn.commit()
        gallery = gallery_db.connect(self.db_path)
        self.assertEqual(gallery_db.event_face_count(gallery, self.event_id), 1)

    def test_an_album_whose_scan_failed_is_not_counted(self) -> None:
        self.conn.execute("UPDATE album SET scan_state = 'failed'")
        self.conn.commit()
        gallery = gallery_db.connect(self.db_path)
        self.assertEqual(gallery_db.event_face_count(gallery, self.event_id), 0)


class TestHidingAPerson(unittest.TestCase):
    """A clustering can put two people in one, and until that is fixed the
    answer is to take that person out of the gallery."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        conn = index_db.open_db(self.db_path)
        self.addCleanup(conn.close)
        self.event_id, _ = index_db.ensure_scan_album(conn, "Gala", "reports/gala.json")
        for pid in ("pgood", "pblob"):
            conn.execute(
                "INSERT INTO person (person_id, created_at) VALUES (?, ?)",
                (pid, "2026-12-14T00:00:00+00:00"))
            conn.execute(
                """INSERT INTO person_event (person_id, event_id, photo_count, face_count)
                   VALUES (?, ?, 2, 2)""", (pid, self.event_id))
        conn.commit()
        self.conn = conn

    def set_status(self, person_id, status):
        self.conn.execute(
            "UPDATE person SET status = ? WHERE person_id = ?", (status, person_id))
        self.conn.commit()
        return gallery_db.connect(self.db_path)

    def test_a_hidden_person_is_not_counted(self) -> None:
        gallery = gallery_db.connect(self.db_path)
        self.assertEqual(gallery_db.person_count(gallery, self.event_id), 2)
        gallery = self.set_status("pblob", "hidden")
        self.assertEqual(gallery_db.person_count(gallery, self.event_id), 1)

    def test_a_hidden_person_is_not_in_the_gallery(self) -> None:
        gallery = self.set_status("pblob", "hidden")
        ids = [p["person_id"] for p in gallery_db.persons_for_event(gallery, self.event_id)]
        self.assertEqual(ids, ["pgood"])

    def test_a_hidden_persons_own_page_is_gone_too(self) -> None:
        """Taking the link out of the gallery is not enough: the link people
        already have is the one that matters."""
        gallery = gallery_db.connect(self.db_path)
        self.assertIsNotNone(gallery_db.person_detail(gallery, self.event_id, "pblob"))
        gallery = self.set_status("pblob", "hidden")
        self.assertIsNone(gallery_db.person_detail(gallery, self.event_id, "pblob"))

    def test_putting_them_back_restores_the_page(self) -> None:
        self.set_status("pblob", "hidden")
        gallery = self.set_status("pblob", "active")
        self.assertIsNotNone(gallery_db.person_detail(gallery, self.event_id, "pblob"))
        self.assertEqual(gallery_db.person_count(gallery, self.event_id), 2)


class TestAHideDoesNotOutliveItsGrouping(unittest.TestCase):
    """Hiding says "these faces are not one person". A clustering run again
    hands the same ids to whatever groupings it finds, so that bookmarks
    survive -- and the id can come back holding somebody else entirely."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        self.store = VectorStore(root / "embeddings.f32")
        self.conn = index_db.open_db(self.db_path)
        self.addCleanup(self.conn.close)
        self.event_id, album_id = index_db.ensure_scan_album(
            self.conn, "Gala", "reports/gala.json")
        index_db.write_images(self.conn, self.store, album_id, [
            {"source_url": f"https://lh3/pw/p{i}", "image_name": f"{i}.jpg", "status": "ok",
             "faces": [{"face_hash": f"h{i}", "det_score": 0.9,
                        "bbox": {"left": 1, "top": 1, "right": 9, "bottom": 9},
                        "embedding": [0.1 * (i + 1)] * 512}]}
            for i in range(3)
        ])
        self.conn.commit()

    def sidecar(self, path, photos):
        payload = {"persons": [{"person_id": "pblob", "photos": [
            {"source_url": f"https://lh3/pw/p{i}", "face_hash": f"h{i}"} for i in photos]}]}
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_a_hidden_id_handed_to_a_new_grouping_is_shown_again(self) -> None:
        root = Path(self.tmp.name)
        index_db.ingest_persons(
            self.conn, self.sidecar(root / "a.persons.json", [0, 1]), self.event_id)
        self.conn.execute("UPDATE person SET status = 'hidden' WHERE person_id = 'pblob'")
        self.conn.commit()

        gallery = gallery_db.connect(self.db_path)
        self.assertIsNone(gallery_db.person_detail(gallery, self.event_id, "pblob"))

        # Clustered again; the same id, a different set of faces.
        stats = index_db.ingest_persons(
            self.conn, self.sidecar(root / "b.persons.json", [1, 2]), self.event_id)
        self.assertEqual(stats["unhidden"], 1)

        gallery = gallery_db.connect(self.db_path)
        self.assertIsNotNone(
            gallery_db.person_detail(gallery, self.event_id, "pblob"),
            "whoever holds the id now was never the one judged")

    def test_lifting_the_hide_is_written_down(self) -> None:
        root = Path(self.tmp.name)
        index_db.ingest_persons(
            self.conn, self.sidecar(root / "a.persons.json", [0, 1]), self.event_id)
        self.conn.execute("UPDATE person SET status = 'hidden' WHERE person_id = 'pblob'")
        self.conn.commit()
        index_db.ingest_persons(
            self.conn, self.sidecar(root / "b.persons.json", [1, 2]), self.event_id)

        actions = [r["action"] for r in self.conn.execute(
            "SELECT action FROM identity_edit ORDER BY id")]
        self.assertIn("status:active", actions)


class TestTheFaceOfAPersonInAPhotograph(unittest.TestCase):
    """The viewer shows who is in the picture. Google's CDN crops to a face
    from the URL itself; for those photographs our own /face-crop has nothing
    to serve, and the chips came up empty."""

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
        index_db.write_images(conn, store, album_id, [
            {"source_url": "https://lh3.googleusercontent.com/pw/one",
             "image_name": "one.jpg", "status": "ok", "width": 2400, "height": 1600,
             "faces": [{"face_hash": "h1", "det_score": 0.9,
                        "bbox": {"left": 100, "top": 100, "right": 200, "bottom": 230},
                        "embedding": [0.2] * 512}]},
        ])
        conn.commit()
        self.photo_id = conn.execute("SELECT photo_id FROM photo").fetchone()[0]
        face_id = conn.execute("SELECT face_id FROM face").fetchone()[0]
        conn.execute("INSERT INTO person (person_id, created_at) VALUES ('pone', 'x')")
        conn.execute(
            "INSERT INTO person_face (person_id, face_id, source) VALUES ('pone', ?, 'auto')",
            (face_id,))
        self.conn = conn

    def with_rep(self, rep):
        self.conn.execute(
            """INSERT OR REPLACE INTO person_event
                 (person_id, event_id, photo_count, face_count, rep_json)
               VALUES ('pone', ?, 1, 1, ?)""",
            (self.event_id, json.dumps(rep) if rep is not None else None))
        self.conn.commit()
        return gallery_db.connect(self.db_path)

    def test_a_cdn_cropped_face_is_named_so_the_page_can_show_it(self) -> None:
        gallery = self.with_rep({"face_crop": "abc", "face_preview_url":
                                 "https://lh3.googleusercontent.com/pw/one=-fcrop64=1,abc"})
        detail = gallery_db.photo_detail(gallery, self.event_id, self.photo_id)
        self.assertEqual(len(detail["persons"]), 1)
        self.assertEqual(detail["persons"][0]["face_url"],
                         "https://lh3.googleusercontent.com/pw/one=-fcrop64=1,abc")

    def test_without_one_the_page_is_left_to_crop_it_itself(self) -> None:
        gallery = self.with_rep({"face_box": {"left": "4%"}})
        detail = gallery_db.photo_detail(gallery, self.event_id, self.photo_id)
        self.assertEqual(detail["persons"][0]["face_url"], "")

    def test_a_person_with_no_representative_at_all_is_still_listed(self) -> None:
        gallery = self.with_rep(None)
        detail = gallery_db.photo_detail(gallery, self.event_id, self.photo_id)
        self.assertEqual(detail["persons"][0]["pid"], "pone")
        self.assertEqual(detail["persons"][0]["face_url"], "")


class TestAPersonsPageFoldsBursts(unittest.TestCase):
    """The page shows one card per moment, and says so -- but the list it
    hands the download is still every frame."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.db_path = root / "index.db"
        self.store = VectorStore(root / "embeddings.f32")
        self.conn = index_db.open_db(self.db_path)
        self.addCleanup(self.conn.close)
        self.event_id, self.album_id = index_db.ensure_scan_album(
            self.conn, "Gala", "reports/gala.json")
        self.other_album = index_db.ensure_scan_album(
            self.conn, "Gala", "reports/gala-two.json")[1]

    def add(self, name, taken_at, sharpness, *, album=None, left=100.0, size=40.0):
        index_db.write_images(self.conn, self.store, album or self.album_id, [
            {"source_url": f"https://lh3/pw/{name}", "image_name": name, "status": "ok",
             "taken_at": taken_at,
             "faces": [{"face_hash": f"h{name}", "det_score": 0.9, "sharpness": sharpness,
                        "bbox": [left, 200.0, left + size, 200.0 + size],
                        "embedding": [0.3] * 512}]}])
        self.conn.commit()

    def detail(self):
        self.conn.execute(
            "INSERT OR IGNORE INTO person (person_id, created_at) VALUES ('p1','x')")
        self.conn.execute(
            """INSERT OR REPLACE INTO person_event (person_id, event_id, photo_count, face_count)
               VALUES ('p1', ?, 9, 9)""", (self.event_id,))
        for row in self.conn.execute("SELECT face_id FROM face"):
            self.conn.execute(
                """INSERT OR IGNORE INTO person_face (person_id, face_id, source)
                   VALUES ('p1', ?, 'auto')""", (row["face_id"],))
        self.conn.commit()
        return gallery_db.person_detail(
            gallery_db.connect(self.db_path), self.event_id, "p1")

    def test_a_burst_becomes_one_card_and_the_rest_are_marked_extra(self) -> None:
        for i in range(4):
            self.add(f"f{i}", f"2026-12-13T20:00:20.{i*110000:06d}+00:00", 50.0 + i)
        detail = self.detail()
        self.assertEqual(len(detail["photos"]), 4)
        self.assertEqual(detail["moment_count"], 1)
        lead = detail["photos"][0]
        self.assertEqual(lead["moment_size"], 4)
        self.assertEqual(lead["image_name"], "f3")  # the sharpest
        self.assertTrue(all(p.get("extra") for p in detail["photos"][1:]))

    def test_the_list_handed_to_the_download_still_holds_every_frame(self) -> None:
        """143 cards must still download as 814 photographs."""
        for i in range(6):
            self.add(f"f{i}", f"2026-12-13T20:00:20.{i*110000:06d}+00:00", 50.0)
        detail = self.detail()
        self.assertEqual(len(detail["photos"]), 6)
        self.assertEqual(len({p["source_url"] for p in detail["photos"]}), 6)

    def test_another_angle_in_the_same_second_keeps_its_own_card(self) -> None:
        self.add("near", "2026-12-13T20:00:20.000000+00:00", 50.0, left=100.0)
        self.add("far", "2026-12-13T20:00:20.400000+00:00", 50.0, left=400.0)
        detail = self.detail()
        self.assertEqual(detail["moment_count"], 2)
        self.assertFalse(any(p.get("extra") for p in detail["photos"]))

    def test_two_albums_never_fold_together(self) -> None:
        self.add("one", "2026-12-13T20:00:20.000000+00:00", 50.0)
        self.add("two", "2026-12-13T20:00:20.100000+00:00", 50.0, album=self.other_album)
        self.assertEqual(self.detail()["moment_count"], 2)

    def test_an_event_with_no_times_is_left_exactly_as_it_was(self) -> None:
        """RunSignup's 27,043 photographs have no time at all; that page must
        not change in any way."""
        for name in ("b_photo", "a_photo", "c_photo"):
            self.add(name, None, None)
        detail = self.detail()
        self.assertEqual([p["image_name"] for p in detail["photos"]],
                         ["a_photo", "b_photo", "c_photo"])
        self.assertEqual(detail["moment_count"], 3)
        self.assertFalse(any(p.get("extra") for p in detail["photos"]))
        self.assertFalse(any("moment_size" in p for p in detail["photos"]))

    def test_the_sharpest_face_is_chosen_even_with_several_faces_a_photo(self) -> None:
        """The sharpness and the face box must come from the same face: a
        box from one row and a sharpness from another would decide the
        grouping on a face that is not this person's."""
        index_db.write_images(self.conn, self.store, self.album_id, [
            {"source_url": "https://lh3/pw/two", "image_name": "two", "status": "ok",
             "taken_at": "2026-12-13T20:00:20+00:00",
             "faces": [
                 {"face_hash": "blurry", "det_score": 0.9, "sharpness": 5.0,
                  "bbox": [900.0, 10.0, 940.0, 50.0],
                  "embedding": [0.3] * 512},
                 {"face_hash": "sharp", "det_score": 0.9, "sharpness": 500.0,
                  "bbox": [100.0, 200.0, 140.0, 240.0],
                  "embedding": [0.31] * 512},
             ]}])
        self.conn.commit()
        photo = self.detail()["photos"][0]
        self.assertEqual(photo["face_sharpness"], 500.0)
        self.assertEqual(photo["face_left"], 100.0)
