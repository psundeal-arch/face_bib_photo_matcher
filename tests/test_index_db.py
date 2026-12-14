import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import index_db  # noqa: E402
from vector_store import VectorStore  # noqa: E402

DIM = 8


def embedding(seed: int):
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(DIM).astype(np.float32)
    vec /= np.linalg.norm(vec)
    return [round(float(v), 6) for v in vec]


def face(seed: int, bbox=(10, 20, 60, 80), bibs=None):
    entry = {
        "face_id": f"face_{seed:04d}",
        "face_hash": f"hash{seed}",
        "det_score": 0.9,
        "bbox": list(bbox),
        "embedding": embedding(seed),
    }
    if bibs:
        entry["bib_numbers_near_face"] = bibs
    return entry


def report(album_title="Album", images=None):
    return {
        "generated_at": "2026-01-01T00:00:00+00:00",
        "album": {"album_title": album_title, "album_url": "https://photos.app.goo.gl/x"},
        "images": images or [],
    }


def image(index: int, faces=None, bibs=None, name=None):
    return {
        "status": "ok",
        "source_url": f"https://lh3.googleusercontent.com/pw/AP1Gcz{index}",
        "file_name": name or f"IMG_{index}.JPG",
        "width": 2400,
        "height": 1600,
        "media_index": index,
        "faces": faces or [],
        "bib_numbers": bibs or [],
    }


class IndexDbTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.reports = self.root / "reports_test_race"
        self.reports.mkdir()
        self.conn = index_db.open_db(self.root / "index.db")
        self.addCleanup(self.conn.close)
        self.store = VectorStore(self.root / "embeddings.f32", dim=DIM)

    def write_report(self, name: str, payload) -> Path:
        path = self.reports / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def ingest(self, **kwargs):
        return index_db.ingest_dir(
            self.conn, self.store, self.reports, event_label="Test Race", verbose=False, **kwargs
        )

    def scalar(self, sql, *params):
        return self.conn.execute(sql, params).fetchone()[0]


class TestIngest(IndexDbTestCase):
    def test_imports_photos_faces_and_bib_reads(self) -> None:
        self.write_report(
            "race.json",
            report(
                images=[
                    image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8,
                                                   "label": "MASTER", "dx": -0.3}])]),
                    image(2, faces=[face(2), face(3)], bibs=[{"number": "122", "confidence": 0.7}]),
                ]
            ),
        )

        totals = self.ingest()

        self.assertEqual((totals["photos_new"], totals["faces_new"]), (2, 3))
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo"), 2)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face"), 3)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face_bib"), 1)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo_bib"), 1)
        self.assertEqual(self.store.rows, 3)

    def test_face_rows_point_at_their_own_embedding(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(11), face(12)])]))
        self.ingest()

        for row in self.conn.execute("SELECT face_hash, emb_row FROM face"):
            seed = int(str(row["face_hash"]).removeprefix("hash"))
            stored = self.store.read(int(row["emb_row"]))
            np.testing.assert_allclose(stored, np.array(embedding(seed)), atol=1e-6)

    def test_reingest_changes_nothing(self) -> None:
        """A re-scan must not duplicate rows or move embedding row numbers."""
        self.write_report("race.json", report(images=[image(1, faces=[face(1), face(2)])]))
        self.ingest()
        before = self.conn.execute("SELECT face_hash, emb_row FROM face ORDER BY face_id").fetchall()

        totals = self.ingest()

        after = self.conn.execute("SELECT face_hash, emb_row FROM face ORDER BY face_id").fetchall()
        self.assertEqual((totals["photos_new"], totals["faces_new"]), (0, 0))
        self.assertEqual([tuple(r) for r in before], [tuple(r) for r in after])
        self.assertEqual(self.store.rows, 2)

    def test_reingest_adds_only_the_new_faces(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))
        self.ingest()

        self.write_report("race.json", report(images=[image(1, faces=[face(1), face(2)])]))
        totals = self.ingest()

        self.assertEqual(totals["faces_new"], 1)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM face"), 2)
        self.assertEqual(self.store.rows, 2)

    def test_album_records_its_contiguous_block(self) -> None:
        self.write_report("a.json", report(images=[image(1, faces=[face(1), face(2)])]))
        self.write_report("b.json", report(images=[image(2, faces=[face(3)])]))
        self.ingest()

        rows = {
            r["report_file"]: (r["emb_row_start"], r["emb_row_end"])
            for r in self.conn.execute("SELECT report_file, emb_row_start, emb_row_end FROM album")
        }

        self.assertEqual(rows["reports_test_race/a.json"], (0, 2))
        self.assertEqual(rows["reports_test_race/b.json"], (2, 3))

    def test_a_broken_block_is_cleared_rather_than_wrong(self) -> None:
        """After a re-scan appends at the end, the album's rows are no longer a slice."""
        self.write_report("a.json", report(images=[image(1, faces=[face(1)])]))
        self.write_report("b.json", report(images=[image(2, faces=[face(2)])]))
        self.ingest()

        self.write_report("a.json", report(images=[image(1, faces=[face(1), face(9)])]))
        self.ingest()

        start, end = self.conn.execute(
            "SELECT emb_row_start, emb_row_end FROM album WHERE report_file = ?",
            ("reports_test_race/a.json",),
        ).fetchone()
        self.assertIsNone(start)
        self.assertIsNone(end)

    def test_faces_without_bbox_are_still_stored(self) -> None:
        """54% of already-scanned faces predate bbox persistence."""
        no_bbox = face(1)
        no_bbox.pop("bbox")
        self.write_report("race.json", report(images=[image(1, faces=[no_bbox])]))

        self.ingest()

        row = self.conn.execute("SELECT bbox_l, emb_row FROM face").fetchone()
        self.assertIsNone(row["bbox_l"])
        self.assertEqual(row["emb_row"], 0)

    def test_event_config_files_are_read_into_the_event(self) -> None:
        (self.reports / "bib_pattern.txt").write_text("[A-Z]\\d{2}\n", encoding="utf-8")
        (self.reports / "divisions.txt").write_text(
            "# comment\nMIX = Open Mix\nMAST = Master\n", encoding="utf-8"
        )
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest()

        row = self.conn.execute("SELECT bib_pattern, divisions_json FROM event").fetchone()
        self.assertEqual(row["bib_pattern"], "[A-Z]\\d{2}")
        self.assertEqual(
            json.loads(row["divisions_json"]), [["MIX", "Open Mix"], ["MAST", "Master"]]
        )

    def test_an_album_with_no_bib_reads_turns_bib_ocr_off(self) -> None:
        """A picnic album: OCR there only costs time and invents numbers."""
        self.write_report("picnic.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest()

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 0)

    def test_a_race_keeps_bib_ocr_on(self) -> None:
        self.write_report(
            "race.json",
            report(images=[image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8}])])]),
        )

        self.ingest()

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 1)

    def test_explicit_flag_beats_the_evidence(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))

        self.ingest(bib_ocr=True)

        self.assertEqual(self.scalar("SELECT bib_ocr_enabled FROM event"), 1)

    def test_non_reports_in_the_directory_are_skipped(self) -> None:
        self.write_report("race.json", report(images=[image(1, faces=[face(1)])]))
        self.write_report("race.persons.json", {"persons": []})
        self.write_report("race.urls.json", {"urls": ["https://x/1"]})
        self.write_report("compare.json", {"image": "x", "pairwise_comparisons": []})

        self.ingest()

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM album"), 1)

    def test_images_without_a_source_url_are_ignored(self) -> None:
        orphan = image(1, faces=[face(1)])
        orphan.pop("source_url")
        self.write_report("race.json", report(images=[orphan, image(2, faces=[face(2)])]))

        self.ingest()

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM photo"), 1)


class TestVerifyAndExport(IndexDbTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.write_report(
            "race.json",
            report(
                images=[
                    image(1, faces=[face(1, bibs=[{"number": "A04", "confidence": 0.8,
                                                   "label": "MASTER", "dx": -0.3}])]),
                    image(2, faces=[face(2)], bibs=[{"number": "122", "confidence": 0.7}]),
                ]
            ),
        )
        self.ingest()

    def test_verify_agrees_with_the_json_it_imported(self) -> None:
        result = index_db.verify(self.conn, self.store, [self.reports])

        self.assertTrue(result["ok"], result["problems"])
        self.assertEqual(result["albums_checked"][0]["json"], [2, 2])
        self.assertEqual(result["albums_checked"][0]["db"], [2, 2])

    def test_verify_reports_an_orphan_vector_tail(self) -> None:
        """What an interrupted scan leaves behind: vectors with no row."""
        self.store.append(np.ones((1, DIM), dtype=np.float32))

        result = index_db.verify(self.conn, self.store)

        self.assertFalse(result["ok"])
        self.assertTrue(any("referenced by no face" in p for p in result["problems"]))

    def test_export_reproduces_the_report(self) -> None:
        payload = index_db.export_report(self.conn, self.store, "reports_test_race/race.json")

        self.assertEqual(len(payload["images"]), 2)
        first = payload["images"][0]
        self.assertEqual(first["file_name"], "IMG_1.JPG")
        self.assertEqual(first["faces"][0]["bbox"], [10, 20, 60, 80])
        self.assertEqual(first["faces"][0]["bib_numbers_near_face"][0]["number"], "A04")
        np.testing.assert_allclose(
            first["faces"][0]["embedding"], embedding(1), atol=1e-5
        )
        self.assertEqual(payload["images"][1]["bib_numbers"][0]["number"], "122")


if __name__ == "__main__":
    unittest.main()


class TestIngestPersons(IndexDbTestCase):
    """The people gallery moves into the database keeping its ids: those ids
    are already in circulation in bookmarks and shared links."""

    def setUp(self) -> None:
        super().setUp()
        self.write_report(
            "race.json",
            report(images=[
                image(1, faces=[face(1), face(2)]),
                image(2, faces=[face(3)]),
                image(3, faces=[face(4)]),
            ]),
        )
        self.ingest()
        self.event_id = self.scalar("SELECT event_id FROM event")

    def sidecar(self, persons) -> Path:
        path = self.reports / "race.persons.json"
        path.write_text(json.dumps({"persons": persons}), encoding="utf-8")
        return path

    def person(self, person_id, photos, bib=None, division=None, face_count=0):
        return {
            "person_id": person_id,
            "face_count": face_count or sum(len(p["face_hashes"]) for p in photos),
            "photo_count": len(photos),
            "bib": {"number": bib, "confidence": 0.9} if bib else None,
            "division": division,
            "photos": photos,
        }

    def photo(self, index, hashes):
        return {
            "image_name": f"IMG_{index}.JPG",
            "source_url": f"https://lh3.googleusercontent.com/pw/AP1Gcz{index}",
            "face_hashes": hashes,
        }

    def test_people_faces_and_their_event_summary_land(self) -> None:
        path = self.sidecar([
            self.person("pabc", [self.photo(1, ["hash1"]), self.photo(2, ["hash3"])],
                        bib="A04", division="MASTER"),
            self.person("pdef", [self.photo(1, ["hash2"])]),
        ])

        stats = index_db.ingest_persons(self.conn, path, self.event_id)

        self.assertEqual(stats["persons"], 2)
        self.assertEqual(stats["faces"], 3)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person"), 2)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person_face"), 3)
        row = self.conn.execute(
            "SELECT * FROM person_event WHERE person_id = 'pabc'"
        ).fetchone()
        self.assertEqual((row["photo_count"], row["bib"], row["division"]), (2, "A04", "MASTER"))

    def test_the_person_id_from_the_sidecar_is_kept(self) -> None:
        path = self.sidecar([self.person("p0123456789ab", [self.photo(1, ["hash1"])])])
        index_db.ingest_persons(self.conn, path, self.event_id)
        self.assertEqual(self.scalar("SELECT person_id FROM person"), "p0123456789ab")

    def test_importing_twice_changes_nothing(self) -> None:
        path = self.sidecar([
            self.person("pabc", [self.photo(1, ["hash1"]), self.photo(2, ["hash3"])], bib="A04")
        ])
        index_db.ingest_persons(self.conn, path, self.event_id)
        index_db.ingest_persons(self.conn, path, self.event_id)

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person"), 1)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person_face"), 2)
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person_event"), 1)

    def test_a_re_clustered_gallery_updates_the_summary(self) -> None:
        first = self.sidecar([self.person("pabc", [self.photo(1, ["hash1"])], bib="A04")])
        index_db.ingest_persons(self.conn, first, self.event_id)
        second = self.sidecar([
            self.person("pabc", [self.photo(1, ["hash1"]), self.photo(2, ["hash3"])], bib="A05")
        ])

        index_db.ingest_persons(self.conn, second, self.event_id)

        row = self.conn.execute("SELECT * FROM person_event").fetchone()
        self.assertEqual((row["photo_count"], row["bib"]), (2, "A05"))

    def test_a_face_that_is_not_in_this_event_is_counted_not_crashed(self) -> None:
        path = self.sidecar([self.person("pabc", [self.photo(1, ["hash1", "nosuchhash"])])])
        stats = index_db.ingest_persons(self.conn, path, self.event_id)
        self.assertEqual((stats["faces"], stats["unmatched"]), (1, 1))

    def test_an_older_sidecar_without_face_hashes_says_so(self) -> None:
        """Sidecars written before the clustering recorded hashes can only say
        which photos a person is in, which is not enough to link a face."""
        path = self.sidecar([{
            "person_id": "pold",
            "photo_count": 1,
            "face_count": 1,
            "photos": [{"image_name": "IMG_1.JPG",
                        "source_url": "https://lh3.googleusercontent.com/pw/AP1Gcz1"}],
        }])

        stats = index_db.ingest_persons(self.conn, path, self.event_id)

        self.assertEqual((stats["persons"], stats["faces"], stats["no_hashes"]), (1, 0, 1))
        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person_face"), 0)

    def test_one_face_belongs_to_one_person(self) -> None:
        path = self.sidecar([
            self.person("pabc", [self.photo(1, ["hash1"])]),
            self.person("pdef", [self.photo(1, ["hash1"])]),  # same face claimed twice
        ])

        index_db.ingest_persons(self.conn, path, self.event_id)

        self.assertEqual(self.scalar("SELECT COUNT(*) FROM person_face"), 1)


class TestInheritedIds(unittest.TestCase):
    """Re-clustering must not rename people who are already linked to."""

    def persons(self, *groups):
        return [
            {
                "person_id": pid,
                "photos": [{"source_url": url} for url in urls],
            }
            for pid, urls in groups
        ]

    def write(self, path, *groups):
        path.write_text(json.dumps({"persons": self.persons(*groups)}))
        return path

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_a_cluster_covering_the_same_photos_keeps_its_id(self) -> None:
        old = self.write(self.root / "old.json", ("person_0001", ["a", "b"]))
        mapping = index_db.inherited_ids(old, self.persons(("pabc123", ["b", "a"])))
        self.assertEqual(mapping, {"pabc123": "person_0001"})

    def test_a_cluster_that_changed_gets_no_inherited_id(self) -> None:
        old = self.write(self.root / "old.json", ("person_0001", ["a", "b"]))
        mapping = index_db.inherited_ids(old, self.persons(("pabc123", ["a", "b", "c"])))
        self.assertEqual(mapping, {})

    def test_an_old_id_is_handed_out_only_once(self) -> None:
        old = self.write(self.root / "old.json", ("person_0001", ["a"]))
        mapping = index_db.inherited_ids(
            old, self.persons(("pfirst", ["a"]), ("psecond", ["a"]))
        )
        self.assertEqual(list(mapping.values()), ["person_0001"])

    def test_importing_with_inheritance_writes_the_old_id(self) -> None:
        db_path = self.root / "index.db"
        conn = index_db.open_db(db_path)
        self.addCleanup(conn.close)
        event_id = index_db.upsert_event(conn, "Race Day")
        old = self.write(self.root / "old.persons.json", ("person_0001", ["https://x/a"]))
        new = self.root / "new.persons.json"
        new.write_text(
            json.dumps(
                {
                    "persons": [
                        {
                            "person_id": "pnewhash",
                            "photo_count": 1,
                            "face_count": 1,
                            "photos": [{"source_url": "https://x/a"}],
                        }
                    ]
                }
            )
        )

        stats = index_db.ingest_persons(conn, new, event_id, inherit_from=old)

        self.assertEqual(stats["inherited"], 1)
        ids = [r[0] for r in conn.execute("SELECT person_id FROM person")]
        self.assertEqual(ids, ["person_0001"])


class TestSetEvent(unittest.TestCase):
    """Number reading is a property of the event, not of the installation."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = Path(self.tmp.name) / "index.db"
        self.conn = index_db.open_db(self.db_path)
        self.addCleanup(self.conn.close)
        index_db.upsert_event(self.conn, "Summer Picnic")

    def run_cmd(self, **kwargs):
        args = argparse.Namespace(
            event_label=kwargs.pop("event_label", "Summer Picnic"),
            bib_ocr=kwargs.pop("bib_ocr", None),
            bib_pattern=kwargs.pop("bib_pattern", None),
        )
        return index_db.cmd_set_event(args, self.conn)

    def value(self, column):
        return self.conn.execute(
            f"SELECT {column} FROM event WHERE label = 'Summer Picnic'"
        ).fetchone()[0]

    def test_turning_number_reading_off(self) -> None:
        self.assertEqual(self.run_cmd(bib_ocr=0), 0)
        self.assertEqual(self.value("bib_ocr_enabled"), 0)

    def test_setting_and_clearing_a_pattern(self) -> None:
        self.run_cmd(bib_pattern=r"[A-Z]\d{2}")
        self.assertEqual(self.value("bib_pattern"), r"[A-Z]\d{2}")
        self.run_cmd(bib_pattern="")
        self.assertIsNone(self.value("bib_pattern"))

    def test_an_unknown_event_is_reported_not_created(self) -> None:
        self.assertEqual(self.run_cmd(event_label="No Such Event", bib_ocr=0), 1)
        count = self.conn.execute("SELECT COUNT(*) FROM event").fetchone()[0]
        self.assertEqual(count, 1)

    def test_asking_for_nothing_changes_nothing(self) -> None:
        self.assertEqual(self.run_cmd(), 1)


class TestAPhotoComesBack(unittest.TestCase):
    """A source can be marked gone; it must also be able to come back.

    The throttle incident marked 177 live photographs unavailable. Re-scanning
    them filled in their faces but left the mark, and the site answers 410 for
    a marked photo without ever retrying.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "index.db"
        self.vectors = self.root / "embeddings.f32"

    def ingest(self, status: str, faces: int = 1) -> dict:
        import index_db
        from vector_store import VectorStore

        conn = index_db.open_db(self.db)
        store = VectorStore(self.vectors, dim=4)
        image = {
            "source_url": "https://drive.google.com/file/d/abc123/view",
            "file_name": "a.jpg",
            "status": status,
            "width": 100,
            "height": 80,
            "media_index": 1,
            "faces": [
                {
                    "face_hash": f"hash{i}",
                    "det_score": 0.9,
                    "bbox": [1, 2, 3, 4],
                    "embedding": [0.5, 0.5, 0.5, 0.5],
                }
                for i in range(faces)
            ],
            "bib_numbers": [],
        }
        if status == "unavailable":
            image["error"] = "404 for https://www.googleapis.com/drive/v3/files/abc123"
            image["faces"] = []
        _, album_id = index_db.ensure_scan_album(
            conn,
            event_label="E",
            key="reports/a.json",
            album_title="A",
            album_url="https://drive.google.com/drive/folders/f",
            provider="drive",
        )
        index_db.write_images(conn, store, album_id, [image])
        conn.commit()
        row = conn.execute(
            "SELECT status, unavailable_at FROM photo WHERE source_url = ?",
            (image["source_url"],),
        ).fetchone()
        out = {"status": row["status"], "unavailable_at": row["unavailable_at"],
               "faces": conn.execute("SELECT COUNT(*) FROM face").fetchone()[0]}
        conn.close()
        return out

    def test_a_marked_photo_is_cleared_when_it_scans_again(self) -> None:
        marked = self.ingest("unavailable")
        self.assertEqual(marked["status"], "unavailable")
        self.assertIsNotNone(marked["unavailable_at"])

        recovered = self.ingest("ok")
        self.assertEqual(recovered["status"], "ok")
        self.assertIsNone(
            recovered["unavailable_at"],
            "a successful re-scan must undo the mark, or the site answers 410 forever",
        )
        self.assertEqual(recovered["faces"], 1)

    def test_a_recovered_photo_gets_its_size_back(self) -> None:
        """Without width and height a face box cannot be a percentage of the frame."""
        import index_db
        from vector_store import VectorStore

        conn = index_db.open_db(self.db)
        store = VectorStore(self.vectors, dim=4)
        _, album_id = index_db.ensure_scan_album(
            conn, event_label="E", key="reports/a.json", album_title="A",
            album_url="https://drive.google.com/drive/folders/f", provider="drive",
        )
        url = "https://drive.google.com/file/d/abc123/view"
        # As written while the source refused us: no size, no name.
        index_db.write_images(conn, store, album_id, [
            {"source_url": url, "status": "unavailable", "faces": [], "bib_numbers": [],
             "media_index": 1},
        ])
        conn.commit()
        row = conn.execute("SELECT width, height FROM photo WHERE source_url = ?", (url,)).fetchone()
        self.assertEqual((row["width"], row["height"]), (None, None))

        index_db.write_images(conn, store, album_id, [
            {"source_url": url, "status": "ok", "file_name": "a.jpg", "width": 2400,
             "height": 1800, "media_index": 1, "bib_numbers": [],
             "faces": [{"face_hash": "h", "det_score": 0.9, "bbox": [1, 2, 3, 4],
                        "embedding": [0.5, 0.5, 0.5, 0.5]}]},
        ])
        conn.commit()
        row = conn.execute(
            "SELECT width, height, file_name, external_id, status FROM photo WHERE source_url = ?",
            (url,),
        ).fetchone()
        self.assertEqual((row["width"], row["height"]), (2400, 1800))
        self.assertEqual(row["file_name"], "a.jpg")
        self.assertEqual(row["external_id"], "abc123")
        self.assertEqual(row["status"], "ok")
        conn.close()

    def test_a_photo_that_is_still_gone_keeps_its_mark(self) -> None:
        self.ingest("unavailable")
        again = self.ingest("unavailable")
        self.assertEqual(again["status"], "unavailable")
        self.assertIsNotNone(again["unavailable_at"])


class TestReclusteringRetiresWhatItReplaced(unittest.TestCase):
    """Re-clustering an album used to leave the previous run's people behind.

    The gallery then showed both groupings at once -- 246 cards for 197
    people. It stayed hidden for as long as re-clusterings inherited nearly
    every id, and surfaced on an album that grew from 97 photos to 274.
    """

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "index.db"
        self.vectors = self.root / "embeddings.f32"
        self.urls = [f"https://drive.google.com/file/d/f{i}/view" for i in range(4)]

        import index_db
        from vector_store import VectorStore

        self.conn = index_db.open_db(self.db)
        store = VectorStore(self.vectors, dim=4)
        images = [
            {
                "source_url": url,
                "file_name": f"{i}.jpg",
                "status": "ok",
                "width": 100,
                "height": 80,
                "media_index": i,
                "faces": [
                    {
                        "face_hash": f"h{i}",
                        "det_score": 0.9,
                        "bbox": [1, 2, 3, 4],
                        "embedding": [0.5, 0.5, 0.5, 0.5],
                    }
                ],
                "bib_numbers": [],
            }
            for i, url in enumerate(self.urls)
        ]
        self.event_id, album_id = index_db.ensure_scan_album(
            self.conn, event_label="E", key="reports/a.json", album_title="A",
            album_url="https://drive.google.com/drive/folders/f", provider="drive",
        )
        index_db.write_images(self.conn, store, album_id, images)
        self.conn.commit()

    def sidecar(self, name: str, people) -> Path:
        path = self.root / name
        path.write_text(
            json.dumps(
                {
                    "persons": [
                        {
                            "person_id": pid,
                            "photo_count": len(indexes),
                            "face_count": len(indexes),
                            "photos": [
                                {"source_url": self.urls[i], "face_hashes": [f"h{i}"]}
                                for i in indexes
                            ],
                        }
                        for pid, indexes in people
                    ]
                }
            ),
            encoding="utf-8",
        )
        return path

    def counts(self):
        import index_db

        return {
            "person_event": self.conn.execute(
                "SELECT COUNT(*) FROM person_event WHERE event_id = ?", (self.event_id,)
            ).fetchone()[0],
            "person": self.conn.execute("SELECT COUNT(*) FROM person").fetchone()[0],
            "links": self.conn.execute("SELECT COUNT(*) FROM person_face").fetchone()[0],
        }

    def test_the_old_grouping_does_not_survive_the_new_one(self) -> None:
        import index_db

        first = self.sidecar("one.persons.json", [("old-a", [0, 1]), ("old-b", [2, 3])])
        index_db.ingest_persons(self.conn, first, self.event_id)
        self.assertEqual(self.counts(), {"person_event": 2, "person": 2, "links": 4})

        # A re-clustering that groups the same faces differently.
        second = self.sidecar("two.persons.json", [("new-a", [0, 1, 2, 3])])
        stats = index_db.ingest_persons(self.conn, second, self.event_id)
        self.assertEqual(stats["retired"], 2)
        self.assertEqual(
            self.counts(),
            {"person_event": 1, "person": 1, "links": 4},
            "the gallery must show one grouping, not both",
        )

    def test_a_person_still_in_the_new_grouping_is_kept(self) -> None:
        import index_db

        first = self.sidecar("one.persons.json", [("keep", [0, 1]), ("drop", [2])])
        index_db.ingest_persons(self.conn, first, self.event_id)
        second = self.sidecar("two.persons.json", [("keep", [0, 1])])
        stats = index_db.ingest_persons(self.conn, second, self.event_id)
        self.assertEqual(stats["retired"], 1)
        rows = [
            r["person_id"]
            for r in self.conn.execute(
                "SELECT person_id FROM person_event WHERE event_id = ?", (self.event_id,)
            )
        ]
        self.assertEqual(rows, ["keep"])


class TestHandMadeLinksSurvive(unittest.TestCase):
    """A re-clustering may overwrite its own work, never a person's."""

    def test_a_manual_link_is_not_cleared(self) -> None:
        import index_db
        from vector_store import VectorStore

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            conn = index_db.open_db(root / "index.db")
            store = VectorStore(root / "embeddings.f32", dim=4)
            event_id, album_id = index_db.ensure_scan_album(
                conn, event_label="E", key="reports/a.json", album_title="A",
                album_url="https://drive.google.com/drive/folders/f", provider="drive",
            )
            index_db.write_images(conn, store, album_id, [
                {
                    "source_url": "https://drive.google.com/file/d/f0/view",
                    "file_name": "0.jpg", "status": "ok", "width": 10, "height": 10,
                    "media_index": 0, "bib_numbers": [],
                    "faces": [{"face_hash": "h0", "det_score": 0.9, "bbox": [1, 2, 3, 4],
                               "embedding": [0.5, 0.5, 0.5, 0.5]}],
                },
                {
                    "source_url": "https://drive.google.com/file/d/f1/view",
                    "file_name": "1.jpg", "status": "ok", "width": 10, "height": 10,
                    "media_index": 1, "bib_numbers": [],
                    "faces": [{"face_hash": "h1", "det_score": 0.9, "bbox": [1, 2, 3, 4],
                               "embedding": [0.5, 0.5, 0.5, 0.5]}],
                },
            ])
            face_ids = [r[0] for r in conn.execute("SELECT face_id FROM face ORDER BY face_id")]
            conn.execute("INSERT INTO person (person_id, created_at) VALUES ('by-hand', 'now')")
            conn.execute(
                "INSERT INTO person_face (person_id, face_id, source) VALUES (?, ?, 'manual')",
                ("by-hand", face_ids[0]),
            )
            conn.execute(
                "INSERT INTO person_face (person_id, face_id, source) VALUES (?, ?, 'auto')",
                ("by-hand", face_ids[1]),
            )
            conn.commit()

            removed = index_db.clear_auto_links(conn, event_id)
            self.assertEqual(removed, 1)
            left = conn.execute(
                "SELECT source FROM person_face WHERE person_id = 'by-hand'"
            ).fetchall()
            self.assertEqual([r["source"] for r in left], ["manual"])
