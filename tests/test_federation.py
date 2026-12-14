"""The search that spans systems, against backends that are scripted.

What matters here is what a searcher is left with when the systems disagree
or misbehave: one of them down, one rate limited, one that must not be sent a
selfie at all.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import federation as fed
from federation import (
    BackendEvent,
    BackendRateLimited,
    BackendSession,
    BackendUnavailable,
    EventResult,
    Match,
    NoUsableFace,
    Query,
    SearchBackend,
    Selfie,
)

SELFIE = Selfie(data=b"jpeg-bytes", filename="me.jpg")


def event(backend: str, event_id: str, name: str = "", **kwargs) -> BackendEvent:
    return BackendEvent(backend=backend, event_id=event_id, name=name or event_id, **kwargs)


class ScriptedSession(BackendSession):
    def __init__(self, backend: "ScriptedBackend") -> None:
        self.backend = backend

    def search(self, event: BackendEvent) -> EventResult:
        self.backend.searched.append(event.event_id)
        script = self.backend.script.get(event.event_id, [])
        step = script.pop(0) if script else 1
        if isinstance(step, BaseException):
            raise step
        matches = [
            Match(backend=self.backend.name, event_id=event.event_id, photo_id=f"{event.event_id}-{i}")
            for i in range(int(step))
        ]
        return EventResult(event, matches=matches)

    def close(self) -> None:
        self.backend.closed += 1
        if self.backend.close_error:
            raise self.backend.close_error


class ScriptedBackend(SearchBackend):
    """Answers each event from a script: a match count, or an error to raise."""

    def __init__(self, name, events, script=None, requires_consent=False, searches_by=(fed.FACE,)):
        self.searches_by = frozenset(searches_by)
        self.name = name
        self.label = name.title()
        self.requires_consent = requires_consent
        self.events = events
        self.script = {k: list(v) for k, v in (script or {}).items()}
        self.searched = []
        self.started = 0
        self.closed = 0
        self.list_error = None
        self.start_error = None
        self.close_error = None

    def list_events(self):
        if self.list_error:
            raise self.list_error
        return list(self.events)

    def start(self, query):
        if self.start_error:
            raise self.start_error
        self.started += 1
        return ScriptedSession(self)


def by_event(result):
    return {r.event.key: r for r in result.results}


class TestFederatedSearch(unittest.TestCase):
    def test_results_from_every_backend_are_returned_grouped_by_event(self) -> None:
        ours = ScriptedBackend("local", [event("local", "1", "Harvest Half")], {"1": [3]})
        theirs = ScriptedBackend("findme", [event("findme", "nyc", "NYC Marathon")], {"nyc": [2]})

        result = fed.federated_search([ours, theirs], Query(selfies=[SELFIE]))

        found = by_event(result)
        self.assertEqual(len(found["local:1"].matches), 3)
        self.assertEqual(len(found["findme:nyc"].matches), 2)
        self.assertEqual(result.total_matches(), 5)
        self.assertEqual([b.status for b in result.backends], [fed.OK, fed.OK])

    def test_a_backend_that_is_down_does_not_cost_the_others_their_results(self) -> None:
        ours = ScriptedBackend("local", [event("local", "1")], {"1": [3]})
        theirs = ScriptedBackend("findme", [event("findme", "nyc")])
        theirs.list_error = BackendUnavailable("sign-in was refused")

        result = fed.federated_search([ours, theirs], Query(selfies=[SELFIE]))

        self.assertEqual(len(by_event(result)["local:1"].matches), 3)
        report = {b.backend: b for b in result.backends}["findme"]
        self.assertEqual(report.status, fed.ERROR)
        self.assertIn("sign-in was refused", report.error)

    def test_one_failing_event_does_not_stop_the_events_after_it(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "a"), event("findme", "b")],
            {"a": [RuntimeError("502 matcher error")], "b": [4]},
        )

        result = fed.federated_search([backend], Query(selfies=[SELFIE]))

        found = by_event(result)
        self.assertEqual(found["findme:a"].status, fed.ERROR)
        self.assertEqual(len(found["findme:b"].matches), 4)
        self.assertEqual(result.backends[0].status, fed.OK)

    def test_a_selfie_is_not_sent_to_a_remote_system_without_consent(self) -> None:
        ours = ScriptedBackend("local", [event("local", "1")], {"1": [1]})
        theirs = ScriptedBackend("findme", [event("findme", "nyc")], requires_consent=True)

        result = fed.federated_search([ours, theirs], Query(selfies=[SELFIE], consent=False))

        self.assertEqual(theirs.started, 0)
        self.assertEqual(theirs.searched, [])
        report = {b.backend: b for b in result.backends}["findme"]
        self.assertEqual(report.status, fed.SKIPPED)
        self.assertEqual(len(by_event(result)["local:1"].matches), 1)

    def test_with_consent_the_remote_system_is_searched(self) -> None:
        theirs = ScriptedBackend("findme", [event("findme", "nyc")], {"nyc": [2]}, requires_consent=True)

        result = fed.federated_search([theirs], Query(selfies=[SELFIE], consent=True))

        self.assertEqual(theirs.searched, ["nyc"])
        self.assertEqual(result.total_matches(), 2)

    def test_a_bib_only_search_does_not_trouble_a_system_with_no_bib_search(self) -> None:
        ours = ScriptedBackend("local", [event("local", "1")], {"1": [2]}, searches_by=(fed.FACE, fed.BIB))
        theirs = ScriptedBackend("findme", [event("findme", "nyc")])
        theirs.list_error = AssertionError("must not be contacted")

        result = fed.federated_search([ours, theirs], Query(bib="1234"))

        report = {b.backend: b for b in result.backends}["findme"]
        self.assertEqual(report.status, fed.SKIPPED)
        self.assertIn("bib", report.error)
        self.assertEqual(result.total_matches(), 2)

    def test_only_the_chosen_events_are_searched(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "nyc", "2026 NYC Marathon"), event("findme", "bx", "Bronx 10M")],
        )

        fed.federated_search(
            [backend], Query(selfies=[SELFIE]), events=fed.event_filter(["marathon"])
        )

        self.assertEqual(backend.searched, ["nyc"])

    def test_an_event_still_being_indexed_is_reported_not_searched(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "new", searchable=False, note="not indexed yet (running)")],
        )

        result = fed.federated_search([backend], Query(selfies=[SELFIE]))

        self.assertEqual(backend.searched, [])
        only = result.results[0]
        self.assertEqual(only.status, fed.SKIPPED)
        self.assertIn("not indexed", only.error)

    def test_a_short_rate_limit_is_waited_out_once(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "a")],
            {"a": [BackendRateLimited("429 rate_limited", retry_after=12), 2]},
        )
        naps = []

        result = fed.federated_search([backend], Query(selfies=[SELFIE]), sleep=naps.append)

        self.assertEqual(naps, [12])
        self.assertEqual(len(result.results[0].matches), 2)

    def test_a_long_rate_limit_ends_that_backend_and_says_what_was_left(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "a"), event("findme", "b")],
            {"a": [BackendRateLimited("429 rate_limited", retry_after=3000)]},
        )
        naps = []

        result = fed.federated_search([backend], Query(selfies=[SELFIE]), sleep=naps.append)

        self.assertEqual(naps, [])
        self.assertEqual(backend.searched, ["a"])
        found = by_event(result)
        self.assertEqual(found["findme:a"].status, fed.ERROR)
        self.assertEqual(found["findme:b"].status, fed.SKIPPED)
        self.assertIn("rate limited", result.backends[0].error)

    def test_a_selfie_with_no_face_is_not_retried_against_every_event(self) -> None:
        backend = ScriptedBackend(
            "findme",
            [event("findme", "a"), event("findme", "b"), event("findme", "c")],
            {"a": [NoUsableFace("face too small")]},
        )

        result = fed.federated_search([backend], Query(selfies=[SELFIE]))

        self.assertEqual(backend.searched, ["a"])
        self.assertEqual([r.status for r in result.results], [fed.ERROR, fed.SKIPPED, fed.SKIPPED])

    def test_the_session_is_closed_even_when_a_search_fails(self) -> None:
        backend = ScriptedBackend(
            "findme", [event("findme", "a")], {"a": [BackendUnavailable("gone")]}
        )

        fed.federated_search([backend], Query(selfies=[SELFIE]))

        self.assertEqual(backend.closed, 1)

    def test_a_cleanup_that_fails_is_reported_and_the_results_are_kept(self) -> None:
        backend = ScriptedBackend("findme", [event("findme", "a")], {"a": [2]})
        backend.close_error = fed.BackendError("1 stored selfie(s) could not be deleted")

        result = fed.federated_search([backend], Query(selfies=[SELFIE]))

        self.assertEqual(result.total_matches(), 2)
        self.assertEqual(result.backends[0].status, fed.ERROR)
        self.assertIn("could not be deleted", result.backends[0].error)

    def test_each_result_is_handed_over_as_soon_as_it_is_ready(self) -> None:
        backend = ScriptedBackend("findme", [event("findme", "a"), event("findme", "b")])
        seen = []

        fed.federated_search(
            [backend], Query(selfies=[SELFIE]), on_result=lambda r: seen.append(r.event.event_id)
        )

        self.assertEqual(seen, ["a", "b"])

    def test_a_search_with_nothing_to_search_by_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            fed.federated_search([ScriptedBackend("local", [])], Query())


class TestEventFilter(unittest.TestCase):
    def test_no_terms_keeps_everything(self) -> None:
        self.assertTrue(fed.event_filter([])(event("findme", "x")))

    def test_an_id_must_match_exactly_but_a_name_may_match_in_part(self) -> None:
        keep = fed.event_filter(["ev_12", "relay"])
        self.assertTrue(keep(event("findme", "ev_12", "Spring 5k")))
        self.assertFalse(keep(event("findme", "ev_123", "Spring 5k")))
        self.assertTrue(keep(event("findme", "zz", "MMR Relay 2026")))

    def test_a_backend_qualified_id_picks_one_system(self) -> None:
        keep = fed.event_filter(["local:7"])
        self.assertTrue(keep(event("local", "7", "Picnic")))
        self.assertFalse(keep(event("findme", "7", "Picnic")))


if __name__ == "__main__":
    unittest.main()
