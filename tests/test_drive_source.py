import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import drive_source as ds  # noqa: E402


class FakeResponse:
    def __init__(self, status_code=200, payload=None, content=b"", text=""):
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.content = content
        self.text = text

    def json(self):
        return self._payload


class FakeSession:
    """Records what was asked for and replays canned answers in order."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.responses.pop(0) if self.responses else FakeResponse()


def client(responses):
    return ds.DriveClient(credentials=None, session=FakeSession(responses))


class TestFolderIds(unittest.TestCase):
    def test_a_pasted_folder_url(self) -> None:
        self.assertEqual(
            ds.folder_id_from("https://drive.google.com/drive/folders/1AbC_def?usp=sharing"),
            "1AbC_def",
        )

    def test_an_id_query_parameter(self) -> None:
        self.assertEqual(
            ds.folder_id_from("https://drive.google.com/open?id=1XyZ-123"), "1XyZ-123"
        )

    def test_a_bare_id_is_taken_as_is(self) -> None:
        self.assertEqual(ds.folder_id_from("  1AbC_def  "), "1AbC_def")

    def test_a_url_with_no_id_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            ds.folder_id_from("https://drive.google.com/drive/my-drive")

    def test_file_url_is_the_canonical_form(self) -> None:
        self.assertEqual(ds.file_url("abc"), "https://drive.google.com/file/d/abc/view")


class TestImageDetection(unittest.TestCase):
    def test_by_mime_type(self) -> None:
        self.assertTrue(ds.is_image({"name": "a", "mimeType": "image/jpeg"}))

    def test_heic_handed_over_as_octet_stream_still_counts(self) -> None:
        """Drive types some phone photos as octet-stream; the name is the backstop."""
        self.assertTrue(
            ds.is_image({"name": "IMG_0042.HEIC", "mimeType": "application/octet-stream"})
        )

    def test_folders_and_documents_are_not_images(self) -> None:
        self.assertFalse(ds.is_image({"name": "trip", "mimeType": ds.FOLDER_MIME}))
        self.assertFalse(ds.is_image({"name": "notes.txt", "mimeType": "text/plain"}))
        self.assertFalse(
            ds.is_image({"name": "sheet", "mimeType": "application/vnd.google-apps.spreadsheet"})
        )


class TestListing(unittest.TestCase):
    def test_paging_follows_the_token(self) -> None:
        c = client([
            FakeResponse(payload={
                "files": [{"id": "1", "name": "a.jpg", "mimeType": "image/jpeg"}],
                "nextPageToken": "T2",
            }),
            FakeResponse(payload={
                "files": [{"id": "2", "name": "b.jpg", "mimeType": "image/jpeg"}]
            }),
        ])

        got = list(ds.list_images(c, "FOLDER"))

        self.assertEqual([e["id"] for e in got], ["1", "2"])
        self.assertEqual(c._session.calls[1][2]["params"]["pageToken"], "T2")

    def test_shared_drives_are_included(self) -> None:
        """Without these two parameters a shared-drive folder lists as empty."""
        c = client([FakeResponse(payload={"files": []})])
        list(ds.list_images(c, "FOLDER"))
        params = c._session.calls[0][2]["params"]
        self.assertEqual(params["supportsAllDrives"], "true")
        self.assertEqual(params["includeItemsFromAllDrives"], "true")

    def test_subfolders_are_skipped_unless_asked_for(self) -> None:
        pages = [FakeResponse(payload={"files": [
            {"id": "sub", "name": "more", "mimeType": ds.FOLDER_MIME},
            {"id": "1", "name": "a.jpg", "mimeType": "image/jpeg"},
        ]})]
        c = client(list(pages))
        self.assertEqual([e["id"] for e in ds.list_images(c, "F")], ["1"])

        c = client(pages + [FakeResponse(payload={"files": [
            {"id": "2", "name": "b.jpg", "mimeType": "image/jpeg"}
        ]})])
        self.assertEqual([e["id"] for e in ds.list_images(c, "F", recursive=True)], ["1", "2"])

    def test_a_folder_loop_does_not_spin_forever(self) -> None:
        c = client([
            FakeResponse(payload={"files": [{"id": "F", "name": "self", "mimeType": ds.FOLDER_MIME}]}),
        ])
        self.assertEqual(list(ds.list_images(c, "F", recursive=True)), [])

    def test_the_url_list_matches_what_the_scanner_reads(self) -> None:
        entries = [{"id": "abc", "name": "IMG_1.JPG", "mimeType": "image/jpeg", "size": "100"}]
        payload = ds.url_list_payload(entries, "FOLDER", "My Album")

        self.assertEqual(payload["album_title"], "My Album")
        self.assertEqual(payload["urls"], ["https://drive.google.com/file/d/abc/view"])
        self.assertEqual(payload["files"][0]["name"], "IMG_1.JPG")
        self.assertIn("FOLDER", payload["album_url"])
        json.dumps(payload)  # must survive the round trip to disk


class TestErrors(unittest.TestCase):
    def test_a_missing_or_unshared_file_is_its_own_error(self) -> None:
        """One pulled file must not be able to end a whole scan."""
        for status in (403, 404):
            c = client([FakeResponse(status_code=status, text="gone")])
            with self.assertRaises(ds.DriveUnavailable):
                c.download("abc")

    def test_a_rejected_listing_is_a_hard_error(self) -> None:
        c = client([FakeResponse(status_code=400, text="bad query")])
        with self.assertRaises(ds.DriveError) as caught:
            c.list_children("F")
        self.assertIn("400", str(caught.exception))

    def test_rate_limiting_is_retried(self) -> None:
        c = client([
            FakeResponse(status_code=429, text="slow down"),
            FakeResponse(payload={"files": []}),
        ])
        with patch.object(ds.time, "sleep"):
            self.assertEqual(c.list_children("F"), {"files": []})

    def test_retries_eventually_give_up(self) -> None:
        c = ds.DriveClient(
            credentials=None,
            session=FakeSession([FakeResponse(status_code=503) for _ in range(3)]),
            max_retries=3,
        )
        with patch.object(ds.time, "sleep"):
            with self.assertRaises(ds.DriveError):
                c.list_children("F")

    def test_download_returns_the_bytes(self) -> None:
        c = client([FakeResponse(content=b"\xff\xd8jpeg")])
        self.assertEqual(c.download("abc"), b"\xff\xd8jpeg")
        self.assertEqual(c._session.calls[0][2]["params"]["alt"], "media")

    def test_fetching_by_url_pulls_the_id_out_of_it(self) -> None:
        c = client([FakeResponse(content=b"bytes")])
        got = ds.fetch_image_bytes("https://drive.google.com/file/d/1QrSt_uvWxyz/view", client=c)
        self.assertEqual(got, b"bytes")
        self.assertIn("/files/1QrSt_uvWxyz", c._session.calls[0][1])

    def test_fetching_a_non_drive_url_is_refused(self) -> None:
        with self.assertRaises(ds.DriveError):
            ds.fetch_image_bytes("https://lh3.googleusercontent.com/pw/abc", client=client([]))


class TestCredentials(unittest.TestCase):
    def test_no_configuration_says_what_to_set(self) -> None:
        with self.assertRaises(ds.DriveError) as caught:
            ds.load_credentials({})
        self.assertIn("service_account_file", str(caught.exception))

    def test_a_missing_key_file_is_named(self) -> None:
        with self.assertRaises(ds.DriveError) as caught:
            ds.load_credentials({"service_account_file": "/nope/key.json"})
        self.assertIn("/nope/key.json", str(caught.exception))


if __name__ == "__main__":
    unittest.main()


class TestApiKeyOnly(unittest.TestCase):
    """A folder shared with anyone who has the link needs no account."""

    def test_an_api_key_alone_is_enough_configuration(self) -> None:
        self.assertIsNone(ds.load_credentials({"api_key": "AIzaTest"}))

    def test_with_nothing_configured_the_message_names_every_option(self) -> None:
        with self.assertRaises(ds.DriveError) as caught:
            ds.load_credentials({})
        message = str(caught.exception)
        self.assertIn("drive.api_key", message)
        self.assertIn("drive.service_account_file", message)

    def test_the_key_travels_in_the_query_string(self) -> None:
        session = FakeSession([FakeResponse(200, {"files": [], "incompleteSearch": False})])
        client = ds.DriveClient(credentials=None, session=session, api_key="AIzaTest")

        client.list_children("folder123")

        _, _, kwargs = session.calls[0]
        self.assertEqual(kwargs["params"]["key"], "AIzaTest")
        self.assertNotIn("Authorization", kwargs["headers"])

    def test_a_download_carries_the_key_too(self) -> None:
        session = FakeSession([FakeResponse(200, b"\xff\xd8bytes")])
        client = ds.DriveClient(credentials=None, session=session, api_key="AIzaTest")

        client.download("file123")

        _, _, kwargs = session.calls[0]
        self.assertEqual(kwargs["params"]["key"], "AIzaTest")


class TestApiKeySources(unittest.TestCase):
    """config.yaml is committed, so the key is looked for elsewhere first."""

    def test_the_environment_wins(self) -> None:
        with patch.dict("os.environ", {"DRIVE_API_KEY": "from-env"}):
            self.assertEqual(ds.api_key_from({"api_key": "inline"}), "from-env")

    def test_a_file_outside_the_repo_is_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            key_file = Path(tmp) / "drive_api_key"
            key_file.write_text("from-file\n")
            with patch.dict("os.environ", {}, clear=False):
                os.environ.pop("DRIVE_API_KEY", None)
                self.assertEqual(
                    ds.api_key_from({"api_key_file": str(key_file), "api_key": "inline"}),
                    "from-file",
                )

    def test_a_missing_key_file_says_which_path(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("DRIVE_API_KEY", None)
            with self.assertRaises(ds.DriveError) as caught:
                ds.api_key_from({"api_key_file": "/no/such/key"})
            self.assertIn("/no/such/key", str(caught.exception))

    def test_an_inline_key_still_works(self) -> None:
        with patch.dict("os.environ", {}, clear=False):
            os.environ.pop("DRIVE_API_KEY", None)
            self.assertEqual(ds.api_key_from({"api_key": "inline"}), "inline")


class TestCommandsUseTheConfiguredClient(unittest.TestCase):
    """Every entry point must pick up the API key, not just some of them."""

    def test_listing_goes_through_the_default_client(self) -> None:
        source = Path(__file__).resolve().parents[1] / "src" / "drive_source.py"
        text = source.read_text(encoding="utf-8")
        self.assertNotIn(
            "DriveClient(load_credentials())",
            text,
            "a client built without the API key will be refused by Drive",
        )


class TestThrottleIsNotAMissingFile(unittest.TestCase):
    """Google says "slow down" with a 403, the same code as "you may not".

    Reading the first as the second marked 177 live photographs unavailable in
    one Drive scan, and the site answers 410 for those forever after.
    """

    class Response:
        def __init__(self, status, content_type="application/json", payload=None, text=""):
            self.status_code = status
            self.headers = {"content-type": content_type}
            self._payload = payload
            self.text = text

        def json(self):
            if self._payload is None:
                raise ValueError("not json")
            return self._payload

    def test_the_html_abuse_page_is_a_throttle(self):
        response = self.Response(403, "text/html; charset=UTF-8", text="<html><title>Sorry...")
        self.assertTrue(ds._is_throttle(response))

    def test_a_rate_limit_reason_is_a_throttle(self):
        for reason in ("userRateLimitExceeded", "dailyLimitExceeded", "downloadQuotaExceeded"):
            response = self.Response(403, payload={"error": {"errors": [{"reason": reason}]}})
            self.assertTrue(ds._is_throttle(response), reason)

    def test_a_permission_error_is_not_a_throttle(self):
        response = self.Response(
            403,
            payload={
                "error": {
                    "errors": [{"reason": "insufficientFilePermissions"}],
                    "message": "The user does not have sufficient permissions for this file.",
                }
            },
        )
        self.assertFalse(ds._is_throttle(response))

    def test_a_throttled_download_retries_and_then_raises_throttled(self):
        calls = []

        class Session:
            def request(self, method, url, **kwargs):
                calls.append(url)
                return TestThrottleIsNotAMissingFile.Response(
                    403, "text/html", text="<html>Sorry..."
                )

        client = ds.DriveClient(
            None, session=Session(), max_retries=3, api_key="k"
        )
        with patch.object(ds.time, "sleep"):
            with self.assertRaises(ds.DriveThrottled):
                client.download("some-file-id")
        self.assertEqual(len(calls), 3, "every try should have been made")

    def test_a_real_permission_failure_still_says_the_file_is_gone(self):
        class Session:
            def request(self, method, url, **kwargs):
                return TestThrottleIsNotAMissingFile.Response(
                    403,
                    payload={"error": {"errors": [{"reason": "insufficientFilePermissions"}]}},
                )

        client = ds.DriveClient(None, session=Session(), api_key="k")
        with self.assertRaises(ds.DriveUnavailable):
            client.download("some-file-id")

    def test_the_scan_does_not_record_a_throttled_photo_as_gone(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        import scan_url_list

        self.assertFalse(scan_url_list._is_gone(ds.DriveThrottled("slow down")))
        self.assertTrue(scan_url_list._is_gone(ds.DriveUnavailable("gone")))

    def test_the_scan_gives_up_when_refusals_keep_coming(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        import scan_url_list

        throttled = {"status": "error", "error": "Drive is throttling us after 5 tries"}
        self.assertTrue(scan_url_list._is_throttled_result(throttled))
        self.assertFalse(
            scan_url_list._is_throttled_result({"status": "unavailable", "error": "404"})
        )
        self.assertFalse(scan_url_list._is_throttled_result({"status": "ok"}))


class TestCredentialsWin(unittest.TestCase):
    """A real credential and an API key are two different quotas."""

    def test_an_api_key_is_not_sent_alongside_a_credential(self):
        ds.set_default_client(None)
        self.addCleanup(ds.set_default_client, None)
        config = {"api_key": "a-key", "service_account_file": "/does/not/matter"}
        with patch.object(ds, "drive_config", return_value=config), patch.object(
            ds, "load_credentials", return_value=object()
        ):
            client = ds.default_client()
        self.assertEqual(client.api_key, "", "the credential should speak for us")

    def test_the_api_key_is_still_used_when_there_is_no_credential(self):
        ds.set_default_client(None)
        self.addCleanup(ds.set_default_client, None)
        config = {"api_key": "a-key"}
        with patch.object(ds, "drive_config", return_value=config), patch.object(
            ds, "load_credentials", return_value=None
        ):
            client = ds.default_client()
        self.assertEqual(client.api_key, "a-key")


class TestVideosAreListedButNotScanned(unittest.TestCase):
    """The url list is what gets scanned, so videos must not be in it."""

    ENTRIES = [
        {"id": "p1", "name": "a.jpg", "mimeType": "image/jpeg", "size": "100"},
        {
            "id": "v1",
            "name": "party.mp4",
            "mimeType": "video/mp4",
            "size": "1027000000",
            "videoMediaMetadata": {"width": 1920, "height": 1080, "durationMillis": "2740000"},
        },
        {"id": "v2", "name": "clip.MOV", "mimeType": "application/octet-stream"},
    ]

    def test_a_video_is_told_apart_by_type_or_by_name(self) -> None:
        kinds = [ds.media_kind(e) for e in self.ENTRIES]
        self.assertEqual(kinds, ["image", "video", "video"])

    def test_the_scan_list_holds_only_photographs(self) -> None:
        payload = ds.url_list_payload(self.ENTRIES, "folder-1", "A party")
        self.assertEqual(payload["urls"], [ds.file_url("p1")])
        self.assertEqual([v["name"] for v in payload["videos"]], ["party.mp4", "clip.MOV"])

    def test_a_video_carries_what_the_gallery_needs(self) -> None:
        payload = ds.url_list_payload(self.ENTRIES, "folder-1", "A party")
        video = payload["videos"][0]
        self.assertEqual(video["duration_ms"], 2740000)
        self.assertEqual((video["width"], video["height"]), (1920, 1080))
        self.assertEqual(video["url"], ds.file_url("v1"))

    def test_a_video_with_no_length_is_still_listed(self) -> None:
        payload = ds.url_list_payload(self.ENTRIES, "folder-1", "A party")
        self.assertIsNone(payload["videos"][1]["duration_ms"])
