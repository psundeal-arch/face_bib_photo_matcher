"""Two groupings that somebody says are one person."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gallery_db  # noqa: E402
import identity_merge  # noqa: E402
import index_db  # noqa: E402
from vector_store import VectorStore  # noqa: E402

NOW = "2026-12-14T00:00:00+00:00"


class MergeCase(unittest.TestCase):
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

    def photo(self, name, faces):
        index_db.write_images(self.conn, self.store, self.album_id, [
            {"source_url": f"https://lh3/pw/{name}", "image_name": name,
             "status": "ok", "taken_at": None, "faces": faces}])
        self.conn.commit()

    def face(self, tag, sharpness=100.0, det=0.9, box=(10, 10, 50, 50)):
        return {"face_hash": tag, "det_score": det, "sharpness": sharpness,
                "bbox": list(box), "embedding": [0.3] * 512}

    def person(self, pid, face_hashes):
        self.conn.execute(
            "INSERT OR IGNORE INTO person (person_id, created_at) VALUES (?, 'x')", (pid,))
        for tag in face_hashes:
            row = self.conn.execute(
                "SELECT face_id FROM face WHERE face_hash = ?", (tag,)).fetchone()
            self.conn.execute(
                """INSERT OR REPLACE INTO person_face (person_id, face_id, source)
                   VALUES (?, ?, 'auto')""", (pid, int(row["face_id"])))
        identity_merge.recount(self.conn, pid)
        self.conn.commit()

    def gallery(self):
        return gallery_db.connect(self.db_path)

    def detail(self, pid):
        return gallery_db.person_detail(self.gallery(), self.event_id, pid)


class TestMakingTwoPeopleOne(MergeCase):
    def setUp(self) -> None:
        super().setUp()
        # Six photographs. The last holds both halves -- the same person is
        # found twice in it, once in sunglasses.
        for i in range(3):
            self.photo(f"a{i}", [self.face(f"ha{i}")])
        for i in range(2):
            self.photo(f"b{i}", [self.face(f"hb{i}")])
        self.photo("both", [self.face("ha9"), self.face("hb9", box=(60, 10, 100, 50))])
        self.person("pbig", ["ha0", "ha1", "ha2", "ha9"])
        self.person("psmall", ["hb0", "hb1", "hb9"])

    def test_the_gallery_shows_one_person_where_it_showed_two(self) -> None:
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 2)
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 1)

    def test_the_photographs_of_both_halves_are_on_the_page(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        names = sorted(p["image_name"] for p in self.detail("pbig")["photos"])
        self.assertEqual(names, ["a0", "a1", "a2", "b0", "b1", "both"])

    def test_a_photograph_holding_both_halves_is_counted_once(self) -> None:
        """Seven faces, six photographs -- the page must not promise seven."""
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        row = self.conn.execute(
            "SELECT photo_count, face_count FROM person_event WHERE person_id='pbig'"
        ).fetchone()
        self.assertEqual((row["photo_count"], row["face_count"]), (6, 7))
        self.assertEqual(len(self.detail("pbig")["photos"]), 6)

    def test_the_absorbed_link_opens_the_person_it_now_belongs_to(self) -> None:
        """That id is already in circulation; it still points at a human being."""
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        detail = self.detail("psmall")
        self.assertIsNotNone(detail)
        self.assertEqual(detail["person_id"], "pbig")
        self.assertEqual(len(detail["photos"]), 6)

    def test_the_one_with_more_faces_keeps_its_id(self) -> None:
        out = identity_merge.record_merge(self.conn, "psmall", "pbig", NOW)
        self.assertEqual((out["survivor"], out["absorbed"]), ("pbig", "psmall"))

    def test_which_id_survives_can_be_said(self) -> None:
        out = identity_merge.record_merge(self.conn, "pbig", "psmall", NOW, into="psmall")
        self.assertEqual(out["survivor"], "psmall")
        self.assertEqual(len(self.detail("pbig")["photos"]), 6)

    def test_no_face_is_reassigned(self) -> None:
        """The record of what the clustering actually found stays intact."""
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        still = self.conn.execute(
            "SELECT COUNT(*) FROM person_face WHERE person_id='psmall'").fetchone()[0]
        self.assertEqual(still, 3)

    def test_the_card_takes_the_best_face_of_the_two_halves(self) -> None:
        """The clear face, not whichever half kept the id."""
        self.photo("clearest", [self.face("hclear", det=0.99)])
        self.conn.execute(
            """INSERT INTO person_face (person_id, face_id, source)
               SELECT 'psmall', face_id, 'auto' FROM face WHERE face_hash='hclear'""")
        self.conn.commit()
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["person_id"], "pbig")
        self.assertEqual(people[0]["representative"]["image_name"], "clearest")


class TestTakingItBack(MergeCase):
    def setUp(self) -> None:
        super().setUp()
        for i in range(3):
            self.photo(f"a{i}", [self.face(f"ha{i}")])
        for i in range(2):
            self.photo(f"b{i}", [self.face(f"hb{i}")])
        self.person("pbig", ["ha0", "ha1", "ha2"])
        self.person("psmall", ["hb0", "hb1"])

    def test_an_unmerge_puts_both_back_as_they_were(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        identity_merge.record_unmerge(self.conn, "psmall", NOW)
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 2)
        self.assertEqual(len(self.detail("pbig")["photos"]), 3)
        self.assertEqual(len(self.detail("psmall")["photos"]), 2)

    def test_unmerging_somebody_who_is_not_merged_says_so(self) -> None:
        out = identity_merge.record_unmerge(self.conn, "psmall", NOW)
        self.assertFalse(out["detached"])


class TestOutlivingAReClustering(MergeCase):
    """A merge is about people. The ids are about one clustering's groupings."""

    def setUp(self) -> None:
        super().setUp()
        for i in range(3):
            self.photo(f"a{i}", [self.face(f"ha{i}")])
        for i in range(2):
            self.photo(f"b{i}", [self.face(f"hb{i}")])
        self.person("pbig", ["ha0", "ha1", "ha2"])
        self.person("psmall", ["hb0", "hb1"])

    def rename(self, old, new):
        """What a re-clustering does: the same faces under different ids."""
        self.conn.execute(
            "INSERT OR IGNORE INTO person (person_id, created_at) VALUES (?, 'x')", (new,))
        self.conn.execute(
            "UPDATE person_face SET person_id = ? WHERE person_id = ?", (new, old))
        self.conn.execute("DELETE FROM person_event WHERE person_id = ?", (old,))
        self.conn.execute("DELETE FROM person WHERE person_id = ?", (old,))
        identity_merge.recount(self.conn, new)
        self.conn.commit()

    def test_the_merge_lands_on_whoever_holds_those_faces_now(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        self.rename("pbig", "pnew1")
        self.rename("psmall", "pnew2")
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 2)
        stats = identity_merge.replay(self.conn)
        self.assertEqual(stats["merged"], 1)
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 1)
        self.assertEqual(len(self.detail("pnew1")["photos"]), 5)

    def test_replaying_twice_changes_nothing(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        identity_merge.replay(self.conn)
        identity_merge.replay(self.conn)
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 1)

    def test_a_later_unmerge_wins_over_an_earlier_merge(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        identity_merge.record_unmerge(self.conn, "psmall", "2026-12-14T01:00:00+00:00")
        identity_merge.replay(self.conn)
        self.assertEqual(gallery_db.person_count(self.gallery(), self.event_id), 2)

    def test_faces_that_are_gone_are_reported_not_passed_over(self) -> None:
        """A judgement quietly going missing is the failure to avoid."""
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        self.conn.execute("DELETE FROM person_face WHERE person_id = 'psmall'")
        self.conn.execute(
            "UPDATE person SET status='active', merged_into=NULL WHERE person_id='psmall'")
        self.conn.commit()
        stats = identity_merge.replay(self.conn)
        self.assertEqual(stats["merged"], 0)
        self.assertEqual(len(stats["lost"]), 1)

    def test_an_import_does_not_lift_a_merge_as_though_it_were_a_hide(self) -> None:
        identity_merge.record_merge(self.conn, "pbig", "psmall", NOW)
        lifted = index_db._unhide_a_regrouped_person(self.conn, "psmall")
        self.assertEqual(lifted, 0)
        self.assertEqual(
            self.conn.execute(
                "SELECT status FROM person WHERE person_id='psmall'").fetchone()["status"],
            "merged")

    def test_a_hide_is_still_lifted(self) -> None:
        self.conn.execute("UPDATE person SET status='hidden' WHERE person_id='psmall'")
        self.conn.commit()
        self.assertEqual(index_db._unhide_a_regrouped_person(self.conn, "psmall"), 1)


class TestTheCardOfAMergedPerson(MergeCase):
    """The clustering stores a face for each grouping it found. A merged
    person inherits the survivor's, which is half of them."""

    def setUp(self) -> None:
        super().setUp()
        self.photo("far", [self.face("hfar", box=(10, 10, 50, 50))])     # 40px
        self.photo("near", [self.face("hnear", box=(10, 10, 140, 140))])  # 130px
        self.person("pfar", ["hfar"])
        self.person("pnear", ["hnear"])
        for pid, name in (("pfar", "far"), ("pnear", "near")):
            self.conn.execute(
                "UPDATE person_event SET rep_json = ? WHERE person_id = ?",
                ('{"image_name": "%s", "face_preview_url": "u/%s"}' % (name, name), pid))
        self.conn.commit()

    def test_the_card_takes_the_half_the_camera_was_nearest_to(self) -> None:
        identity_merge.record_merge(self.conn, "pfar", "pnear", NOW, into="pfar")
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(len(people), 1)
        self.assertEqual(people[0]["representative"]["image_name"], "near")
        self.assertEqual(self.detail("pfar")["representative"]["image_name"], "near")

    def test_an_unmerged_person_keeps_the_face_they_had(self) -> None:
        detail = self.detail("pfar")
        self.assertEqual(detail["representative"]["image_name"], "far")

    def test_taking_the_merge_back_gives_each_their_own_face_again(self) -> None:
        identity_merge.record_merge(self.conn, "pfar", "pnear", NOW, into="pfar")
        identity_merge.record_unmerge(self.conn, "pnear", NOW)
        self.assertEqual(self.detail("pfar")["representative"]["image_name"], "far")
        self.assertEqual(self.detail("pnear")["representative"]["image_name"], "near")


class TestTheCardNeverSitsOnAnEmptyFace(MergeCase):
    def test_a_face_below_the_quality_bar_is_passed_over(self) -> None:
        """16 of 319 cards sat on a projection screen or a photograph of a
        photograph, because the detector was sure of them."""
        self.photo("screen", [self.face("hscreen", sharpness=3.0, det=0.99)])
        self.photo("real", [self.face("hreal", sharpness=400.0, det=0.80)])
        self.person("p1", ["hscreen", "hreal"])
        self.conn.execute("UPDATE person_event SET rep_json = NULL")
        self.conn.commit()
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(people[0]["representative"]["image_name"], "real")

    def test_a_face_nobody_measured_still_counts(self) -> None:
        self.photo("unmeasured", [{"face_hash": "hu", "det_score": 0.95,
                                   "bbox": [10, 10, 50, 50], "embedding": [0.3] * 512}])
        self.person("p2", ["hu"])
        self.conn.execute("UPDATE person_event SET rep_json = NULL")
        self.conn.commit()
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(people[0]["representative"]["image_name"], "unmeasured")


class TestACardStoredOnAnEmptyFace(MergeCase):
    """The clustering chose each card before faces were measured, and chose
    by the detector alone -- which is perfectly sure of a projection."""

    def test_the_stored_face_is_dropped_when_it_is_below_the_bar(self) -> None:
        self.photo("screen", [self.face("hscreen", sharpness=3.0, det=0.99)])
        self.photo("real", [self.face("hreal", sharpness=400.0, det=0.80)])
        self.person("p1", ["hscreen", "hreal"])
        self.conn.execute(
            """UPDATE person_event SET rep_json = ?
                WHERE person_id = 'p1'""",
            ('{"image_name": "screen", "source_url": "https://lh3/pw/screen"}',))
        self.conn.commit()
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(people[0]["representative"]["image_name"], "real")
        self.assertEqual(self.detail("p1")["representative"]["image_name"], "real")

    def test_a_stored_face_above_the_bar_is_kept(self) -> None:
        self.photo("good", [self.face("hgood", sharpness=400.0, det=0.80)])
        self.photo("other", [self.face("hother", sharpness=900.0, det=0.95)])
        self.person("p2", ["hgood", "hother"])
        self.conn.execute(
            """UPDATE person_event SET rep_json = ? WHERE person_id = 'p2'""",
            ('{"image_name": "good", "source_url": "https://lh3/pw/good"}',))
        self.conn.commit()
        people = gallery_db.persons_for_event(self.gallery(), self.event_id)
        self.assertEqual(people[0]["representative"]["image_name"], "good")


class TestImportingOverTheTopOfAMerge(MergeCase):
    """A sidecar import rewrites person_event from what the clustering
    found, and the clustering knows only the halves."""

    def setUp(self) -> None:
        super().setUp()
        for n in range(3):
            self.photo(f"a{n}", [self.face(f"ha{n}")])
        for n in range(4):
            self.photo(f"b{n}", [self.face(f"hb{n}")])
        self.person("pa", [f"ha{n}" for n in range(3)])
        self.person("pb", [f"hb{n}" for n in range(4)])
        identity_merge.record_merge(self.conn, "pa", "pb", NOW, into="pa")

    def counted(self, pid: str) -> int:
        row = self.conn.execute(
            "SELECT photo_count FROM person_event WHERE person_id = ?", (pid,)
        ).fetchone()
        return int(row["photo_count"])

    def test_the_count_is_the_whole_group_after_a_merge(self) -> None:
        self.assertEqual(self.counted("pa"), 7)

    def test_a_replay_puts_the_count_back_after_an_import_halves_it(self) -> None:
        self.conn.execute("UPDATE person_event SET photo_count = 3 WHERE person_id='pa'")
        self.conn.commit()
        stats = identity_merge.replay(self.conn)
        self.assertEqual(stats["merged"], 0)
        self.assertEqual(stats["kept"], 1)
        self.assertEqual(self.counted("pa"), 7)

    def test_the_page_and_the_card_agree(self) -> None:
        self.conn.execute("UPDATE person_event SET photo_count = 3 WHERE person_id='pa'")
        self.conn.commit()
        identity_merge.replay(self.conn)
        card = gallery_db.persons_for_event(self.gallery(), self.event_id)[0]
        self.assertEqual(card["photo_count"], len(self.detail("pa")["photos"]))
