import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import build_person_index as bpi


class TestDbscanCosine(unittest.TestCase):
    def test_two_tight_clusters_plus_noise(self) -> None:
        # Two well-separated directions (each repeated), plus one lone outlier.
        a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        outlier = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        X = np.vstack([a, a, a, b, b, b, outlier])

        labels = bpi.dbscan_cosine(X, cosine_min=0.9, min_samples=3)

        # First three share a label, next three share another, they differ.
        self.assertEqual(labels[0], labels[1])
        self.assertEqual(labels[1], labels[2])
        self.assertEqual(labels[3], labels[4])
        self.assertNotEqual(labels[0], labels[3])
        # The lone point is noise.
        self.assertEqual(labels[6], -1)

    def test_empty_input(self) -> None:
        labels = bpi.dbscan_cosine(np.empty((0, 3), dtype=np.float32), 0.5, 3)
        self.assertEqual(labels.size, 0)


class TestBuildPersons(unittest.TestCase):
    def _face(self, emb, det, url, name="a.jpg", bibs=None):
        return {
            "embedding": np.asarray(emb, dtype=np.float32),
            "det_score": float(det),
            "source_url": url,
            "image_name": name,
            "image_bibs": bibs or [],
        }

    def test_representative_is_highest_det_and_photos_deduped(self) -> None:
        faces = [
            self._face([1, 0], 0.7, "https://x/p1", "p1.jpg"),
            self._face([1, 0], 0.9, "https://x/p2", "p2.jpg"),
            self._face([1, 0], 0.8, "https://x/p1", "p1.jpg"),  # same photo as first
        ]
        labels = np.array([0, 0, 0])
        persons = bpi.build_persons(faces, labels)

        self.assertEqual(len(persons), 1)
        person = persons[0]
        self.assertEqual(person["face_count"], 3)
        self.assertEqual(person["photo_count"], 2)  # p1 deduped
        # Representative comes from the highest det_score face (0.9 -> p2).
        self.assertEqual(person["representative"]["image_name"], "p2.jpg")
        # Unknown host: preview/download URLs pass through verbatim.
        self.assertEqual(person["representative"]["preview_url"], "https://x/p2")


    def test_persons_sorted_by_photo_count(self) -> None:
        faces = [
            self._face([1, 0], 0.9, "https://x/a1"),
            self._face([0, 1], 0.9, "https://x/b1"),
            self._face([0, 1], 0.9, "https://x/b2"),
        ]
        labels = np.array([0, 1, 1])
        persons = bpi.build_persons(faces, labels)
        # Cluster 1 has 2 photos, cluster 0 has 1 -> the 2-photo person ranks first.
        self.assertEqual(persons[0]["photo_count"], 2)
        self.assertEqual(persons[1]["photo_count"], 1)

    def test_noise_faces_excluded(self) -> None:
        faces = [self._face([1, 0], 0.9, "https://x/a1")]
        labels = np.array([-1])
        self.assertEqual(bpi.build_persons(faces, labels), [])


class TestStablePersonIds(unittest.TestCase):
    """person_id must survive a rebuild that reorders people.

    Saved favorites and share links store the id, so deriving it from rank would
    break every one of them whenever an album is added.
    """

    def _face(self, emb, det, url, fhash):
        return {
            "embedding": np.asarray(emb, dtype=np.float32),
            "det_score": float(det),
            "source_url": url,
            "image_name": "x.jpg",
            "image_bibs": [],
            "face_hash": fhash,
        }

    def test_id_unchanged_when_another_person_outranks_them(self) -> None:
        alice = self._face([1, 0], 0.9, "https://x/a1", "hash-alice")
        first = bpi.build_persons([alice], np.array([0]))
        alice_id = first[0]["person_id"]

        # Rebuild with a second person who has more photos and now ranks first.
        faces = [
            alice,
            self._face([0, 1], 0.9, "https://x/b1", "hash-bob"),
            self._face([0, 1], 0.9, "https://x/b2", "hash-bob2"),
        ]
        second = bpi.build_persons(faces, np.array([0, 1, 1]))

        self.assertEqual(second[0]["photo_count"], 2)  # Bob took the top spot
        moved = next(p for p in second if p["photo_count"] == 1)
        self.assertEqual(moved["person_id"], alice_id)

    def test_ids_are_distinct_per_person(self) -> None:
        faces = [
            self._face([1, 0], 0.9, "https://x/a1", "hash-a"),
            self._face([0, 1], 0.9, "https://x/b1", "hash-b"),
        ]
        persons = bpi.build_persons(faces, np.array([0, 1]))
        self.assertEqual(len({p["person_id"] for p in persons}), 2)



class TestMinFaceSize(unittest.TestCase):
    """Faces too small to identify must not enter clustering.

    Their embeddings wash out and sit close to every other blurred face, which
    fused unrelated runners into one 1257-photo "person".
    """

    def _report(self, *widths):
        return {
            "images": [
                {
                    "status": "ok",
                    "source_url": "https://x/p.jpg",
                    "file_name": "p.jpg",
                    "width": 933,
                    "height": 1400,
                    "faces": [
                        {
                            "embedding": [1.0, 0.0],
                            "det_score": 0.9,
                            "bbox": [0, 0, w, w],
                        }
                        for w in widths
                    ],
                }
            ]
        }

    def test_small_faces_are_dropped(self) -> None:
        faces = bpi.collect_faces(self._report(29, 80), det_min=0.6, min_face_px=40)
        self.assertEqual(len(faces), 1)
        self.assertEqual(faces[0]["bbox"][2], 80)

    def test_zero_disables_the_check(self) -> None:
        faces = bpi.collect_faces(self._report(29, 80), det_min=0.6, min_face_px=0)
        self.assertEqual(len(faces), 2)

    def test_report_without_bbox_keeps_every_face(self) -> None:
        report = self._report(29)
        del report["images"][0]["faces"][0]["bbox"]
        faces = bpi.collect_faces(report, det_min=0.6, min_face_px=40)
        self.assertEqual(len(faces), 1)  # older report: size unknown, not dropped


class TestPrintedBibArtwork(unittest.TestCase):
    """Text printed on the bib itself must not become someone's number.

    Redmond bibs read "Labor Day 2026", so 2026 was OCR'd for 427 of 1616
    people and won outright for 15 of them.
    """

    def _face(self, url, numbers):
        return {
            "source_url": url,
            "near_bibs": [{"number": n, "confidence": 0.9} for n in numbers],
        }

    def _album(self, people):
        """people: list of (bib, count_of_photos); every bib also reads '2026'."""
        faces = []
        clusters = {}
        idx = 0
        for cid, (bib, photos) in enumerate(people):
            members = []
            for p in range(photos):
                faces.append(self._face(f"https://x/{cid}-{p}", [bib, "2026"]))
                members.append(idx)
                idx += 1
            clusters[cid] = members
        return faces, clusters

    def test_number_seen_across_everyone_is_dropped(self) -> None:
        faces, clusters = self._album([(str(100 + i), 3) for i in range(40)])
        ignored = bpi.printed_on_every_bib(faces, clusters)
        self.assertIn("2026", ignored)
        self.assertNotIn("100", ignored)

    def test_a_real_bib_survives_even_when_clustering_split_the_runner(self) -> None:
        # Same runner broken into 5 clusters all reading 682; still not artwork.
        people = [("682", 2) for _ in range(5)] + [(str(200 + i), 2) for i in range(35)]
        faces, clusters = self._album(people)
        ignored = bpi.printed_on_every_bib(faces, clusters)
        self.assertNotIn("682", ignored)

    def test_a_widely_seen_number_with_an_owner_survives(self) -> None:
        # #200 was read in 21 clusters but 65 photos of one runner. Blocking it
        # by spread alone deleted that runner's real bib.
        faces, clusters = self._album([(str(300 + i), 2) for i in range(40)])
        idx = len(faces)

        # #200's owner holds most of its reads; 2026 is spread thin over everyone.
        members = []
        for p in range(30):
            faces.append(self._face(f"https://x/own-{p}", ["200"]))
            members.append(idx); idx += 1
        clusters[len(clusters)] = members
        for cid in range(25):                   # strays that also read 200 once
            faces.append(self._face(f"https://x/stray-{cid}", ["200"]))
            clusters[100 + cid] = [idx]; idx += 1

        ignored = bpi.printed_on_every_bib(faces, clusters)

        self.assertIn("2026", ignored)          # no cluster holds much of it
        self.assertNotIn("200", ignored)        # 30 of its 55 reads are one person's

    def test_small_album_blocks_nothing(self) -> None:
        # The floor stops a handful of people from blocklisting their own bibs.
        faces, clusters = self._album([("682", 2), ("683", 2)])
        self.assertEqual(bpi.printed_on_every_bib(faces, clusters), set())

    def test_ignored_numbers_cannot_win_the_vote(self) -> None:
        member_faces = [
            self._face("https://x/1", ["2026", "682"]),
            self._face("https://x/2", ["2026", "682"]),
            self._face("https://x/3", ["2026"]),
        ]
        best, cands = bpi._vote_bib(member_faces, ignore={"2026"})
        self.assertEqual(best["number"], "682")
        self.assertNotIn("2026", [c["number"] for c in cands])


class TestGiveBibsToOwners(unittest.TestCase):
    """A number read once off a neighbour must not stick to the wrong runner."""

    def _faces(self, reads):
        return [
            {"source_url": f"https://x/{i}", "near_bibs": [{"number": n, "confidence": c} for n, c in r]}
            for i, r in enumerate(reads)
        ]

    def _person(self, members, faces):
        best, cands = bpi._vote_bib([faces[i] for i in members])
        return {"bib": best, "bib_candidates": cands, "_members": members, "_lost": set()}

    def test_stray_reader_falls_back_to_their_own_number(self) -> None:
        reads = [[("682", 0.9)]] * 6 + [[("682", 0.95)], [("551", 0.6)]]
        faces = self._faces(reads)
        owner = self._person(list(range(6)), faces)
        neighbour = self._person([6, 7], faces)
        self.assertEqual(neighbour["bib"]["number"], "682")    # caught it off the owner

        changed = bpi.give_bibs_to_owners([owner, neighbour], faces, set())

        self.assertEqual(changed, 1)
        self.assertEqual(owner["bib"]["number"], "682")
        self.assertEqual(neighbour["bib"]["number"], "551")

    def test_stray_with_nothing_else_ends_up_without_a_bib(self) -> None:
        faces = self._faces([[("682", 0.9)]] * 6 + [[("682", 0.9)]])
        owner, neighbour = self._person(list(range(6)), faces), self._person([6], faces)
        bpi.give_bibs_to_owners([owner, neighbour], faces, set())
        self.assertIsNone(neighbour["bib"])

    def test_two_well_supported_claimants_are_left_alone(self) -> None:
        # 6 and 4 photos: one runner split by clustering, not a stray read.
        faces = self._faces([[("682", 0.9)]] * 10)
        a, b = self._person(list(range(6)), faces), self._person(list(range(6, 10)), faces)
        self.assertEqual(bpi.give_bibs_to_owners([a, b], faces, set()), 0)
        self.assertEqual(b["bib"]["number"], "682")

    def test_no_clear_owner_means_no_change(self) -> None:
        faces = self._faces([[("30", 0.9)]] * 2 + [[("30", 0.9)]])
        a, b = self._person([0, 1], faces), self._person([2], faces)
        self.assertEqual(bpi.give_bibs_to_owners([a, b], faces, set()), 0)


class TestMergeClustersByBib(unittest.TestCase):
    """A shared bib lowers the face bar; it must never remove it.

    Bibs get misread and an OCR crop can catch a neighbour's number, so merging
    on the bib alone would fuse different people.
    """

    def _face(self, emb, url, bib):
        return {
            "embedding": np.asarray(emb, dtype=np.float32),
            "det_score": 0.9,
            "source_url": url,
            "image_name": "x.jpg",
            "image_bibs": [],
            "near_bibs": [{"number": bib, "confidence": 0.9}] if bib else [],
            "face_hash": url,
        }

    def _run(self, faces, labels):
        emb = np.vstack([f["embedding"] for f in faces])
        return bpi.merge_clusters_by_bib(faces, np.array(labels), emb)

    def test_same_bib_and_similar_faces_merge(self) -> None:
        # Two clusters 0.6 apart: below the 0.65 clustering bar, above the 0.45 merge bar.
        a, b = [1.0, 0.0], [0.6, 0.8]
        faces = [
            self._face(a, "https://x/1", "682"), self._face(a, "https://x/2", "682"),
            self._face(b, "https://x/3", "682"), self._face(b, "https://x/4", "682"),
        ]
        labels, merges = self._run(faces, [0, 0, 1, 1])
        self.assertEqual(merges, 1)
        self.assertEqual(len(set(labels)), 1)

    def test_same_bib_but_unrelated_faces_stay_apart(self) -> None:
        # Orthogonal faces: the shared number must be a misread, not one person.
        a, b = [1.0, 0.0], [0.0, 1.0]
        faces = [
            self._face(a, "https://x/1", "00"), self._face(a, "https://x/2", "00"),
            self._face(b, "https://x/3", "00"), self._face(b, "https://x/4", "00"),
        ]
        labels, merges = self._run(faces, [0, 0, 1, 1])
        self.assertEqual(merges, 0)
        self.assertEqual(len(set(labels)), 2)

    def test_single_photo_support_is_not_enough(self) -> None:
        # Read in one photo each: too weak to justify merging even when alike.
        a, b = [1.0, 0.0], [0.6, 0.8]
        faces = [
            self._face(a, "https://x/1", "682"), self._face(a, "https://x/2", None),
            self._face(b, "https://x/3", "682"), self._face(b, "https://x/4", None),
        ]
        labels, merges = self._run(faces, [0, 0, 1, 1])
        self.assertEqual(merges, 0)

    def test_different_bibs_never_merge(self) -> None:
        a, b = [1.0, 0.0], [0.99, 0.14]  # very alike, but different numbers
        faces = [
            self._face(a, "https://x/1", "682"), self._face(a, "https://x/2", "682"),
            self._face(b, "https://x/3", "683"), self._face(b, "https://x/4", "683"),
        ]
        labels, merges = self._run(faces, [0, 0, 1, 1])
        self.assertEqual(merges, 0)

    def test_noise_labels_are_left_alone(self) -> None:
        faces = [self._face([1.0, 0.0], "https://x/1", "682")]
        labels, merges = self._run(faces, [-1])
        self.assertEqual(merges, 0)
        self.assertEqual(list(labels), [-1])


class TestPhotoUrls(unittest.TestCase):
    def test_google_urls_get_suffixes(self) -> None:
        import photo_urls as pu

        g = "https://lh3.googleusercontent.com/pw/ABC123"
        self.assertEqual(pu.photo_preview_url(g), g + "=w800-h560-no")
        self.assertEqual(pu.photo_download_url(g), g + "=d")
        self.assertTrue(pu.supports_face_crop(g))

    def test_runsignup_urls_swap_size_prefix(self) -> None:
        import photo_urls as pu

        r = "https://rsu-photos-v2-v2prod.s3.amazonaws.com/large_v3/race_1_2_abc.jpg"
        self.assertIn("/thumbs_v3/", pu.photo_preview_url(r))
        self.assertEqual(pu.photo_download_url(r), r)  # large_v3 is the download size
        self.assertFalse(pu.supports_face_crop(r))


class TestVoteBib(unittest.TestCase):
    def _f(self, url, bibs):
        return {"source_url": url, "near_bibs": [{"number": n, "confidence": c} for n, c in bibs]}

    def test_support_across_photos_beats_single_confident_read(self) -> None:
        faces = [
            self._f("https://x/1", [("682", 0.6)]),
            self._f("https://x/2", [("682", 0.7)]),
            self._f("https://x/3", [("999", 0.99)]),  # one very confident misread
        ]
        best, cands = bpi._vote_bib(faces)
        self.assertEqual(best["number"], "682")
        self.assertEqual(best["support"], 2)
        self.assertEqual([c["number"] for c in cands], ["682", "999"])

    def test_same_photo_counts_once_for_support(self) -> None:
        faces = [self._f("https://x/1", [("123", 0.9), ("123", 0.9)])]
        best, _ = bpi._vote_bib(faces)
        self.assertEqual(best["support"], 1)

    def test_no_reads_returns_none(self) -> None:
        self.assertEqual(bpi._vote_bib([self._f("https://x/1", [])]), (None, []))


class TestFaceCropsFromStoredBbox(unittest.TestCase):
    URL = "https://rsu-photos-v2-v2prod.s3.amazonaws.com/thumbs_v3/p.jpg"

    def _person(self):
        return {"representative": {"source_url": self.URL}, "_rep_face_index": 0}

    def test_stored_bbox_resolves_without_network_or_model(self) -> None:
        faces = [{
            "embedding": np.array([1.0, 0.0], dtype=np.float32),
            "bbox": [100, 120, 200, 240],
            "image_width": 1400,
            "image_height": 933,
        }]
        person = self._person()
        # Would raise on any download or model load; stored bbox must avoid both.
        resolved, attempted = bpi.compute_face_crops([person], faces)

        self.assertEqual((resolved, attempted), (1, 1))
        self.assertIn("face_box", person["representative"])

    def test_missing_bbox_falls_back_instead_of_resolving(self) -> None:
        # A report scanned before bbox was persisted must not be silently
        # resolved from nothing; it belongs to the re-detect fallback.
        import face_scanner

        faces = [{"embedding": np.array([1.0, 0.0], dtype=np.float32)}]
        person = self._person()
        with mock.patch.object(
            face_scanner, "create_insightface_app", side_effect=RuntimeError("no model")
        ) as loader:
            resolved, attempted = bpi.compute_face_crops([person], faces)

        loader.assert_called_once()  # took the fallback, not the stored path
        self.assertEqual((resolved, attempted), (0, 1))
        self.assertNotIn("face_box", person["representative"])


if __name__ == "__main__":
    unittest.main()


class TestPhotoScanUrl(unittest.TestCase):
    def test_google_is_scanned_at_a_bounded_size(self) -> None:
        import photo_urls as pu
        g = "https://lh3.googleusercontent.com/pw/ABC123"
        self.assertEqual(pu.photo_scan_url(g), g + "=s2400")
        self.assertEqual(pu.photo_download_url(g), g + "=d")  # downloads stay original

    def test_runsignup_is_scanned_as_is(self) -> None:
        import photo_urls as pu
        r = "https://rsu-photos-v2-v2prod.s3.amazonaws.com/large_v3/race_1_2_abc.jpg"
        self.assertEqual(pu.photo_scan_url(r), r)


class TestRaceBibPattern(unittest.TestCase):
    def _report(self, numbers):
        return {"images": [{
            "status": "ok", "source_url": "https://x/p.jpg", "file_name": "p.jpg",
            "faces": [{"embedding": [1.0, 0.0], "det_score": 0.9,
                       "bib_numbers_near_face": [{"number": n, "confidence": 0.9} for n in numbers]}],
        }]}

    def test_only_readings_in_the_race_format_are_kept(self) -> None:
        faces = bpi.collect_faces(self._report(["A04", "04", "2026", "E02"]), det_min=0.6,
                                  bib_pattern=r"[A-Z]\d{2}")
        self.assertEqual([b["number"] for b in faces[0]["near_bibs"]], ["A04", "E02"])

    def test_team_i_read_as_a_one_is_corrected(self) -> None:
        # Bib I06: the I and the digit 1 are nearly identical in the bib font.
        faces = bpi.collect_faces(self._report(["106", "I07", "202", "195x"]), det_min=0.6,
                                  bib_pattern=r"[A-Z]\d{2}")
        self.assertEqual([b["number"] for b in faces[0]["near_bibs"]], ["I06", "I07"])

    def test_lookalikes_only_apply_when_a_format_is_declared(self) -> None:
        faces = bpi.collect_faces(self._report(["106"]), det_min=0.6)
        self.assertEqual([b["number"] for b in faces[0]["near_bibs"]], ["106"])

    def test_no_pattern_keeps_everything(self) -> None:
        faces = bpi.collect_faces(self._report(["A04", "2026"]), det_min=0.6)
        self.assertEqual(len(faces[0]["near_bibs"]), 2)

    def test_pattern_file_beside_the_reports_is_found(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "album.json"
            report.write_text("{}")
            self.assertIsNone(bpi.race_bib_pattern([report]))
            (Path(d) / bpi.BIB_PATTERN_FILE).write_text("[A-Z]\\d{2}\n")
            self.assertEqual(bpi.race_bib_pattern([report]), r"[A-Z]\d{2}")


class TestDivisions(unittest.TestCase):
    """The relay reuses team letters across divisions, so B03 in Master and B03
    in Open are two different runners."""

    RULES = [("MIX", "Open Mix"), ("MAST", "Master"), ("STER", "Master"), ("OPEN", "Open")]

    def _report(self, reads):
        return {"images": [{
            "status": "ok", "source_url": "https://x/p.jpg", "file_name": "p.jpg",
            "faces": [{"embedding": [1.0, 0.0], "det_score": 0.9,
                       "bib_numbers_near_face": [{"number": n, "confidence": 0.9, "label": l} for n, l in reads]}],
        }]}

    def test_labels_map_to_divisions_in_rule_order(self) -> None:
        faces = bpi.collect_faces(
            self._report([("A01", "OPEN-MIX"), ("A02", "OPEN"), ("A03", "STER"), ("A04", None)]),
            det_min=0.6, division_rules=self.RULES)
        got = {b["number"]: b.get("division") for b in faces[0]["near_bibs"]}
        self.assertEqual(got, {"A01": "Open Mix", "A02": "Open", "A03": "Master", "A04": None})

    def test_division_comes_from_the_persons_own_number(self) -> None:
        member = [{"source_url": "u", "near_bibs": [
            {"number": "B03", "division": "Master"}, {"number": "B03", "division": "Master"},
            {"number": "C07", "division": "Open"}]}]
        self.assertEqual(bpi._vote_division(member, "B03"), "Master")
        self.assertIsNone(bpi._vote_division(member, "Z99"))

    def _claimant(self, members, faces, division):
        best, cands = bpi._vote_bib([faces[i] for i in members])
        return {"bib": best, "bib_candidates": cands, "division": division,
                "_members": members, "_lost": set()}

    def test_same_number_in_another_division_keeps_it(self) -> None:
        faces = [{"source_url": f"https://x/{i}", "near_bibs": [{"number": "B03", "confidence": 0.9}]}
                 for i in range(7)]
        master = self._claimant(list(range(6)), faces, "Master")
        open_runner = self._claimant([6], faces, "Open")
        self.assertEqual(bpi.give_bibs_to_owners([master, open_runner], faces, set()), 0)
        self.assertEqual(open_runner["bib"]["number"], "B03")

    def test_same_number_different_divisions_never_merge(self) -> None:
        def face(url, emb, division):
            return {"embedding": np.asarray(emb, dtype=np.float32), "source_url": url,
                    "near_bibs": [{"number": "B03", "confidence": 0.9, "division": division}]}
        a, b = [1.0, 0.0], [0.6, 0.8]   # alike enough to merge on a shared bib
        faces = [face("u1", a, "Master"), face("u2", a, "Master"),
                 face("u3", b, "Open"), face("u4", b, "Open")]
        emb = np.vstack([f["embedding"] for f in faces])
        labels, merges = bpi.merge_clusters_by_bib(faces, np.array([0, 0, 1, 1]), emb)
        self.assertEqual(merges, 0)


class TestDivisionsFile(unittest.TestCase):
    def test_rules_are_read_in_order(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "album.json"
            report.write_text("{}")
            (Path(d) / bpi.DIVISIONS_FILE).write_text(
                "# checked in order\nMIX = Open Mix\nmast = Master\n\nOPEN = Open\n")
            self.assertEqual(bpi.race_divisions([report]),
                             [("MIX", "Open Mix"), ("MAST", "Master"), ("OPEN", "Open")])

    def test_malformed_line_fails_loudly(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / "album.json"
            report.write_text("{}")
            (Path(d) / bpi.DIVISIONS_FILE).write_text("MIX Open Mix\n")
            with self.assertRaises(ValueError):
                bpi.race_divisions([report])
