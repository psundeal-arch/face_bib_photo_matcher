"""The FindMe backend, against a stand-in for FindMe's API.

The stand-in keeps the state the real service keeps -- who is signed in, which
selfies are stored -- because the behaviour worth pinning down is about that
state: a selfie is uploaded once and reused, and is gone again afterwards.
"""

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import federation as fed
import findme_backend as fm
from federation import Query, Selfie

BASE = "https://findme.example"
SELFIE = Selfie(data=b"jpeg-bytes", filename="me.jpg", content_type="image/jpeg")
REFRESH = "refresh-secret-abc"


class Response:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def json(self):
        return self._payload


class FakeFindMe:
    """Enough of FindMe to search against. Used as the `requests` session."""

    def __init__(self):
        self.calls = []            # (method, path)
        self.requests = []         # full kwargs, same order
        self.token_refreshes = 0
        self.valid_tokens = set()
        self.token_status = 200
        self.rotate_refresh_to = ""
        self.events = [
            {"id": "nyc", "name": "2026 NYC Marathon", "date": "2026-11-01", "photoCount": 28271,
             "indexState": {"status": "done", "faces": 90000, "persons": 120000}},
            {"id": "relay", "name": "MMR Relay", "date": "2026-06-20",
             "indexState": {"status": "done", "faces": 5000, "persons": 0, "photoCount": 6914}},
            {"id": "new", "name": "Just Uploaded", "date": "2026-12-12",
             "indexState": {"status": "running"}},
        ]
        self.uploads = []          # stored selfies, as the API lists them
        self.results = {
            "nyc": [
                {"photoId": "p1", "score": 10.5, "faceScore": 11.0, "personScore": 6.0,
                 "thumbUrl": "https://storage.example/t/p1?Expires=1", "webUrl": "https://storage.example/w/p1?Expires=1"},
                {"photoId": "p2", "score": 4.6, "faceScore": 4.9, "personScore": None,
                 "thumbUrl": "https://storage.example/t/p2?Expires=1", "webUrl": "https://storage.example/w/p2?Expires=1"},
            ],
            "relay": [],
        }
        self.expandable = {}       # eventId -> near-miss results
        self.injected = {}         # (method, path) -> [Response, ...] returned first
        self.extra_upload_on_search = False
        self.search_failure = None  # answered once, after the selfie is stored
        self._next_upload = 0
        self._next_run = 0

    # -- helpers for tests ------------------------------------------------

    def inject(self, method, path, *responses):
        self.injected.setdefault((method, path), []).extend(responses)

    def count(self, method, path):
        return sum(1 for call in self.calls if call == (method, path))

    def sent(self, method, path):
        return [kw for call, kw in zip(self.calls, self.requests) if call == (method, path)]

    def _store_upload(self):
        self._next_upload += 1
        upload_id = f"up-{self._next_upload}"
        self.uploads.append({"uploadId": upload_id, "url": "https://storage.example/ref", "mode": "fused",
                             "createdAt": "2026-12-13T00:00:00Z", "expiresAt": "2027-01-12T00:00:00Z"})
        return upload_id

    def _search_response(self, event_id):
        if event_id not in self.results:
            return Response(404, {"ok": False, "error": "not_found", "message": f"Unknown event '{event_id}'"})
        self._next_run += 1
        return Response(200, {
            "ok": True, "eventId": event_id, "mode": "fused", "runId": f"run-{self._next_run}",
            "results": self.results[event_id], "canExpand": event_id in self.expandable,
        })

    # -- the session interface --------------------------------------------

    def request(self, method, url, **kwargs):
        if url == fm.TOKEN_URL:
            self.calls.append((method, "TOKEN"))
            self.requests.append(kwargs)
            self.token_refreshes += 1
            if self.token_status != 200:
                return Response(self.token_status, {"error": {"message": "TOKEN_EXPIRED"}})
            token = f"id-token-{self.token_refreshes}"
            self.valid_tokens = {token}
            payload = {"id_token": token, "expires_in": "3600",
                       "refresh_token": self.rotate_refresh_to or kwargs["data"]["refresh_token"]}
            return Response(200, payload)

        assert url.startswith(BASE + "/"), f"request left the configured host: {url}"
        path = url[len(BASE):]
        self.calls.append((method, path))
        self.requests.append(kwargs)

        queued = self.injected.get((method, path))
        if queued:
            return queued.pop(0)

        bearer = (kwargs.get("headers") or {}).get("Authorization", "")
        if bearer.replace("Bearer ", "") not in self.valid_tokens:
            return Response(401, {"ok": False, "error": "unauthorized", "message": "Invalid token"})

        if (method, path) == ("GET", "/api/events"):
            return Response(200, {"ok": True, "events": self.events})
        if (method, path) == ("GET", "/api/findme/uploads"):
            return Response(200, {"ok": True, "uploads": list(self.uploads)})
        if (method, path) == ("POST", "/api/findme/search"):
            form = kwargs.get("data") or {}
            if form.get("consent") != "true":
                return Response(403, {"ok": False, "error": "consent_required", "message": "consent"})
            self._store_upload()
            if self.extra_upload_on_search:
                self._store_upload()  # the account was used elsewhere at the same moment
            if self.search_failure is not None:
                failure, self.search_failure = self.search_failure, None
                return failure
            return self._search_response(form.get("eventId"))
        if method == "POST" and path.startswith("/api/findme/uploads/") and path.endswith("/search"):
            upload_id = path.split("/")[4]
            if upload_id not in {u["uploadId"] for u in self.uploads}:
                return Response(404, {"ok": False, "error": "not_found", "message": "Reference photo not found"})
            return self._search_response((kwargs.get("json") or {}).get("eventId"))
        if method == "POST" and path.startswith("/api/findme/runs/") and path.endswith("/more"):
            run_id = path.split("/")[4]
            near = next(iter(self.expandable.values()), [])
            return Response(200, {"ok": True, "runId": run_id, "results": near})
        if method == "DELETE" and path.startswith("/api/findme/uploads/"):
            upload_id = path.split("/")[4]
            before = len(self.uploads)
            self.uploads = [u for u in self.uploads if u["uploadId"] != upload_id]
            if len(self.uploads) == before:
                return Response(404, {"ok": False, "error": "not_found", "message": "Reference photo not found"})
            return Response(200, {"ok": True, "uploadId": upload_id})
        return Response(404, {"ok": False, "error": "not_found", "message": "Route not found"})


class FindMeFixture(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.creds = Path(self.tmp.name) / "findme.json"
        self.creds.write_text(json.dumps({"api_key": "web-key", "refresh_token": REFRESH}))
        os.chmod(self.creds, 0o600)

        self.server = FakeFindMe()
        self.now = [1_000_000.0]
        self.naps = []
        self.tokens = fm.FirebaseTokenSource(self.creds, session=self.server, clock=lambda: self.now[0])
        self.backend = self.make_backend()

    def make_backend(self, **kwargs) -> fm.FindMeBackend:
        return fm.FindMeBackend(
            BASE, self.tokens, session=self.server, label="FindMe", sleep=self.naps.append, **kwargs
        )

    def events(self):
        return {e.event_id: e for e in self.backend.list_events()}

    def query(self, **kwargs) -> Query:
        kwargs.setdefault("selfies", [SELFIE])
        kwargs.setdefault("name", "Pat Runner")
        kwargs.setdefault("consent", True)
        return Query(**kwargs)


class TestSignIn(FindMeFixture):
    def test_one_token_serves_many_calls(self) -> None:
        self.backend.list_events()
        self.backend.list_events()

        self.assertEqual(self.server.token_refreshes, 1)

    def test_an_expired_token_is_replaced_before_it_is_used(self) -> None:
        self.backend.list_events()
        self.now[0] += 3600
        self.backend.list_events()

        self.assertEqual(self.server.token_refreshes, 2)

    def test_a_token_the_service_rejects_is_refreshed_and_the_call_repeated(self) -> None:
        self.backend.list_events()
        self.server.valid_tokens = set()  # revoked server-side, still cached here

        events = self.backend.list_events()

        self.assertEqual(len(events), 3)
        self.assertEqual(self.server.token_refreshes, 2)

    def test_a_refused_sign_in_says_so_without_repeating_the_secret(self) -> None:
        self.server.token_status = 400

        with self.assertRaises(fed.BackendUnavailable) as caught:
            self.backend.list_events()

        self.assertIn("TOKEN_EXPIRED", str(caught.exception))
        self.assertNotIn(REFRESH, str(caught.exception))

    def test_the_refresh_token_goes_only_to_the_sign_in_service(self) -> None:
        session = self.backend.start(self.query())
        session.search(self.events()["nyc"])
        session.close()

        for call, kwargs in zip(self.server.calls, self.server.requests):
            if call[1] != "TOKEN":
                self.assertNotIn(REFRESH, json.dumps(kwargs, default=str))

    @unittest.skipUnless(os.name == "posix", "file modes")
    def test_credentials_other_users_can_read_are_refused(self) -> None:
        os.chmod(self.creds, 0o644)

        with self.assertRaises(fed.BackendUnavailable) as caught:
            self.backend.list_events()

        self.assertIn("chmod 600", str(caught.exception))
        self.assertEqual(self.server.token_refreshes, 0)

    @unittest.skipUnless(os.name == "posix", "file modes")
    def test_a_rotated_refresh_token_is_saved_for_next_time_and_kept_private(self) -> None:
        self.server.rotate_refresh_to = "refresh-secret-new"

        self.backend.list_events()

        saved = json.loads(self.creds.read_text())
        self.assertEqual(saved, {"api_key": "web-key", "refresh_token": "refresh-secret-new"})
        self.assertEqual(stat.S_IMODE(self.creds.stat().st_mode), 0o600)

    def test_a_plain_http_site_is_never_sent_a_sign_in(self) -> None:
        with self.assertRaises(fed.BackendUnavailable):
            fm.FindMeBackend("http://findme.example", self.tokens)

    def test_the_base_url_is_an_origin_and_nothing_more(self) -> None:
        with self.assertRaises(fed.BackendUnavailable):
            fm.FindMeBackend("https://findme.example/api?x=1", self.tokens)


class TestEvents(FindMeFixture):
    def test_events_carry_their_size_and_what_they_can_be_searched_by(self) -> None:
        events = self.events()

        self.assertEqual(events["nyc"].photo_count, 28271)
        self.assertEqual(events["nyc"].capabilities, frozenset({fed.FACE, fed.OUTFIT}))
        self.assertEqual(events["relay"].photo_count, 6914)
        self.assertEqual(events["relay"].capabilities, frozenset({fed.FACE}))

    def test_an_event_with_no_faces_indexed_is_not_searchable_and_says_why(self) -> None:
        new = self.events()["new"]

        self.assertFalse(new.searchable)
        self.assertIn("running", new.note)

    def test_newest_first(self) -> None:
        self.assertEqual([e.event_id for e in self.backend.list_events()], ["new", "nyc", "relay"])

    def test_a_flaky_listing_is_tried_again(self) -> None:
        self.server.inject("GET", "/api/events", Response(503, {"ok": False, "error": "unavailable"}))

        self.assertEqual(len(self.backend.list_events()), 3)
        self.assertEqual(self.naps, [2.0])


class TestSearch(FindMeFixture):
    def test_the_first_event_uploads_the_selfie_with_consent_and_a_name(self) -> None:
        session = self.backend.start(self.query())
        result = session.search(self.events()["nyc"])

        sent = self.server.sent("POST", "/api/findme/search")[0]
        self.assertEqual(sent["data"]["eventId"], "nyc")
        self.assertEqual(sent["data"]["consent"], "true")
        self.assertEqual(sent["data"]["name"], "Pat Runner")
        self.assertEqual(sent["files"], [("file", ("me.jpg", b"jpeg-bytes", "image/jpeg"))])
        self.assertEqual([m.photo_id for m in result.matches], ["p1", "p2"])

    def test_matches_say_why_and_warn_that_their_links_expire(self) -> None:
        session = self.backend.start(self.query())
        first, second = session.search(self.events()["nyc"]).matches

        self.assertEqual(first.reasons, (fed.FACE, fed.OUTFIT))
        self.assertEqual(second.reasons, (fed.FACE,))
        self.assertEqual(first.tier, fed.CONFIDENT)
        self.assertEqual(first.score, 10.5)
        self.assertEqual(first.full_url, "https://storage.example/w/p1?Expires=1")
        self.assertTrue(first.urls_expire)

    def test_later_events_reuse_the_stored_selfie_instead_of_uploading_again(self) -> None:
        events = self.events()
        session = self.backend.start(self.query())
        session.search(events["nyc"])
        session.search(events["relay"])

        self.assertEqual(self.server.count("POST", "/api/findme/search"), 1)
        reuse = self.server.sent("POST", "/api/findme/uploads/up-1/search")
        self.assertEqual(len(reuse), 1)
        self.assertEqual(reuse[0]["json"]["eventId"], "relay")
        self.assertEqual(reuse[0]["json"]["name"], "Pat Runner")

    def test_the_stored_selfie_is_deleted_when_the_search_ends(self) -> None:
        session = self.backend.start(self.query())
        session.search(self.events()["nyc"])
        self.assertEqual(len(self.server.uploads), 1)

        session.close()

        self.assertEqual(self.server.uploads, [])

    def test_a_selfie_that_was_already_stored_there_is_left_alone(self) -> None:
        self.server._store_upload()  # the user's own, from the website
        session = self.backend.start(self.query())
        session.search(self.events()["nyc"])

        session.close()

        self.assertEqual([u["uploadId"] for u in self.server.uploads], ["up-1"])

    def test_keeping_the_reference_leaves_it_stored(self) -> None:
        backend = self.make_backend(keep_reference=True)
        session = backend.start(self.query())
        session.search(self.events()["nyc"])

        session.close()

        self.assertEqual(len(self.server.uploads), 1)
        self.assertEqual(self.server.count("DELETE", "/api/findme/uploads/up-1"), 0)

    def test_when_it_cannot_tell_which_upload_is_its_own_it_deletes_none(self) -> None:
        self.server.extra_upload_on_search = True
        events = self.events()
        session = self.backend.start(self.query())
        session.search(events["nyc"])
        session.search(events["relay"])

        session.close()

        # Nothing was claimed, so nothing was reused and nothing was deleted.
        self.assertEqual(self.server.count("POST", "/api/findme/search"), 2)
        self.assertEqual(len(self.server.uploads), 4)

    def test_several_selfies_are_sent_together_each_time_and_all_cleaned_up(self) -> None:
        events = self.events()
        other = Selfie(data=b"second", filename="me2.jpg")
        session = self.backend.start(self.query(selfies=[SELFIE, other]))
        session.search(events["nyc"])
        session.search(events["relay"])

        # FindMe stores only the first of several; reusing that alone would be
        # a weaker search than the one asked for.
        sent = self.server.sent("POST", "/api/findme/search")
        self.assertEqual([len(s["files"]) for s in sent], [2, 2])
        session.close()
        self.assertEqual(self.server.uploads, [])

    def test_a_stored_selfie_that_has_gone_is_uploaded_again(self) -> None:
        events = self.events()
        session = self.backend.start(self.query())
        session.search(events["nyc"])
        self.server.uploads = []  # expired, or removed under My Data

        result = session.search(events["relay"])

        self.assertEqual(result.status, fed.OK)
        self.assertEqual(self.server.count("POST", "/api/findme/search"), 2)

    def test_near_misses_come_back_only_when_asked_for_and_are_marked(self) -> None:
        self.server.expandable["nyc"] = [
            {"photoId": "p9", "score": 4.2, "faceScore": 4.3, "personScore": None,
             "thumbUrl": "t", "webUrl": "w", "tier": "expanded"}
        ]
        plain = self.backend.start(self.query()).search(self.events()["nyc"])
        asked = self.backend.start(self.query(include_possible=True)).search(self.events()["nyc"])

        self.assertEqual([m.photo_id for m in plain.matches], ["p1", "p2"])
        self.assertEqual([m.photo_id for m in asked.possible], ["p9"])
        self.assertEqual(len(asked.confident), 2)


class TestRefusals(FindMeFixture):
    def test_without_consent_nothing_is_sent(self) -> None:
        with self.assertRaises(fed.ConsentRequired):
            self.backend.start(self.query(consent=False))

        self.assertEqual(self.server.calls, [])

    def test_a_search_needs_a_name_and_the_configured_one_will_do(self) -> None:
        with self.assertRaises(fed.BackendError):
            self.backend.start(self.query(name=""))

        named = self.make_backend(searcher_name="Configured Name")
        session = named.start(self.query(name=""))
        session.search(self.events()["nyc"])
        self.assertEqual(self.server.sent("POST", "/api/findme/search")[0]["data"]["name"], "Configured Name")

    def test_a_bib_alone_is_not_something_findme_can_search(self) -> None:
        with self.assertRaises(fed.BackendError):
            self.backend.start(Query(bib="1234", consent=True, name="Pat"))

    def test_too_many_or_too_large_selfies_are_refused_before_upload(self) -> None:
        with self.assertRaises(fed.BackendError):
            self.backend.start(self.query(selfies=[SELFIE] * 6))
        with self.assertRaises(fed.BackendError):
            self.backend.start(self.query(selfies=[Selfie(data=b"x" * (fm.MAX_SELFIE_BYTES + 1))]))

        self.assertEqual(self.server.count("POST", "/api/findme/search"), 0)

    def test_a_minor_needs_a_guardian(self) -> None:
        with self.assertRaises(fed.BackendError):
            self.backend.start(self.query(subject_is_minor=True))

        session = self.backend.start(self.query(subject_is_minor=True, guardian_attested=True))
        session.search(self.events()["nyc"])
        form = self.server.sent("POST", "/api/findme/search")[0]["data"]
        self.assertEqual((form["subjectIsMinor"], form["guardianAttested"]), ("true", "true"))


class TestWhenFindMeSaysNo(FindMeFixture):
    def test_a_matcher_that_is_warming_up_is_waited_for(self) -> None:
        warming = Response(429, {"ok": False, "error": "matcher_warming_up", "retryAfterSec": 3})
        self.server.inject("POST", "/api/findme/search", warming, warming)
        self.backend.list_events()  # sign in, so the injected answers hit the search

        result = self.backend.start(self.query()).search(self.events()["nyc"])

        self.assertEqual(self.naps, [3.0, 3.0])
        self.assertEqual(len(result.matches), 2)

    def test_a_rate_limit_is_passed_up_with_how_long_to_wait(self) -> None:
        self.server.inject(
            "POST", "/api/findme/search",
            Response(429, {"ok": False, "error": "rate_limited", "message": "Too many searches"},
                     headers={"Retry-After": "41"}),
        )

        with self.assertRaises(fed.BackendRateLimited) as caught:
            self.backend.start(self.query()).search(self.events()["nyc"])

        self.assertEqual(caught.exception.retry_after, 41.0)

    def test_a_selfie_with_no_usable_face_is_reported_and_still_cleaned_up(self) -> None:
        # FindMe keeps the selfie of a failed search too, for its admins.
        self.server.search_failure = Response(
            422, {"ok": False, "error": "no_usable_face", "message": "No clear face",
                  "reasons": ["too_small"]},
        )
        session = self.backend.start(self.query())

        with self.assertRaises(fed.NoUsableFace) as caught:
            session.search(self.events()["nyc"])

        self.assertIn("too_small", str(caught.exception))
        self.assertEqual(len(self.server.uploads), 1)
        session.close()
        self.assertEqual(self.server.uploads, [])

    def test_a_failed_search_is_not_sent_twice(self) -> None:
        self.server.inject(
            "POST", "/api/findme/search",
            Response(502, {"ok": False, "error": "matcher_error", "message": "upstream"}),
        )

        with self.assertRaises(fed.BackendError):
            self.backend.start(self.query()).search(self.events()["nyc"])

        self.assertEqual(self.server.count("POST", "/api/findme/search"), 1)

    def test_a_selfie_that_cannot_be_deleted_is_named_so_it_can_be_removed_by_hand(self) -> None:
        session = self.backend.start(self.query())
        session.search(self.events()["nyc"])
        failure = Response(500, {"ok": False, "error": "internal", "message": "boom"})
        self.server.inject("DELETE", "/api/findme/uploads/up-1", *([failure] * 4))

        with self.assertRaises(fed.BackendError) as caught:
            session.close()

        self.assertIn("up-1", str(caught.exception))

    def test_through_the_federated_search_one_bad_event_leaves_the_rest(self) -> None:
        self.server.results.pop("relay")  # FindMe answers 404 for it

        outcome = fed.federated_search(
            [self.backend], self.query(), events=fed.event_filter(["nyc", "relay"])
        )

        by_id = {r.event.event_id: r for r in outcome.results}
        self.assertEqual(len(by_id["nyc"].matches), 2)
        self.assertEqual(by_id["relay"].status, fed.ERROR)
        self.assertEqual(self.server.uploads, [])  # cleaned up at the end regardless


if __name__ == "__main__":
    unittest.main()
