"""Reading a shared album by asking it, rather than by scrolling it."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import photos_album_api as api  # noqa: E402


SHARE = "https://photos.google.com/share/AF1QipAlbum123?key=SECRETKEY"


def item(media_id, url, *, taken=1797122927860, video_ms=None, w=4032, h=3024):
    extras = {"15": 40539}
    if video_ms is not None:
        extras[api.VIDEO_KEY] = [video_ms, None, w, h, None, 4, 134, None, [], False,
                                 None, None, None, [url]]
    return [media_id, [url, w, h], taken, "hash", -28800000, 1797214655451,
            ["AF1QipAlbumRef"], [[2]], 2, extras]


def reply(items, token):
    payload = json.dumps([None, items, token, ["AF1QipAlbum123", "Gala"], None, 0])
    envelope = json.dumps([["wrb.fr", api.RPC, payload, None, None, None, "generic"]])
    return ")]}'\n\n" + str(len(envelope)) + "\n" + envelope + "\n"


class TestReadingTheAlbumsOwnListing(unittest.TestCase):
    def test_it_takes_the_album_id_and_key_out_of_a_share_link(self) -> None:
        self.assertEqual(api.parse_share_url(SHARE), ("AF1QipAlbum123", "SECRETKEY"))

    def test_a_link_that_is_not_a_shared_album_is_refused(self) -> None:
        with self.assertRaises(api.AlbumError):
            api.parse_share_url("https://photos.google.com/photo/AF1QipX")

    def test_a_page_gives_its_items_and_where_the_next_one_starts(self) -> None:
        page = api.parse_response(reply([item("id1", "https://lh3/pw/A")], "TOKEN2"))
        self.assertEqual(len(page["items"]), 1)
        self.assertEqual(page["token"], "TOKEN2")

    def test_the_last_page_says_so_by_having_no_token(self) -> None:
        page = api.parse_response(reply([item("id9", "https://lh3/pw/Z")], None))
        self.assertIsNone(page["token"])

    def test_a_reply_we_cannot_read_is_an_error_not_an_empty_album(self) -> None:
        """Silently returning nothing would look exactly like a finished
        album, which is the failure that made scrolling untrustworthy."""
        with self.assertRaises(api.AlbumError):
            api.parse_response("")


class TestTellingAVideoFromAPhotograph(unittest.TestCase):
    def test_a_video_is_known_from_the_listing_not_from_its_url(self) -> None:
        video = item("vid", "https://lh3/pw/V", video_ms=2740000, w=1920, h=1080)
        photo = item("pic", "https://lh3/pw/P")
        self.assertTrue(api.is_video(video))
        self.assertFalse(api.is_video(photo))

    def test_a_video_carries_its_length_and_its_size(self) -> None:
        record = api.video_record(item("vid", "https://lh3/pw/V", video_ms=2740000,
                                       w=1920, h=1080))
        self.assertEqual(record["duration_ms"], 2740000)
        self.assertEqual((record["width"], record["height"]), (1920, 1080))
        self.assertEqual(record["url"], "https://lh3/pw/V")
        self.assertEqual(record["mime_type"], "video/mp4")

    def test_videos_are_kept_out_of_the_urls_the_scanner_reads(self) -> None:
        """A video's URL serves its poster frame, so a video left among the
        photo URLs would be scanned and filed as a photograph."""
        payload = api.url_list_payload(SHARE_TITLE := "Gala", SHARE, [
            item("p1", "https://lh3/pw/one"),
            item("v1", "https://lh3/pw/vid", video_ms=44597),
            item("p2", "https://lh3/pw/two"),
        ])
        self.assertEqual(payload["urls"], ["https://lh3/pw/one", "https://lh3/pw/two"])
        self.assertEqual([v["url"] for v in payload["videos"]], ["https://lh3/pw/vid"])
        self.assertEqual(payload["album_title"], SHARE_TITLE)
        self.assertEqual(payload["album_url"], SHARE)

    def test_an_item_with_no_media_url_is_skipped(self) -> None:
        payload = api.url_list_payload("Gala", SHARE, [["id", None, 0], None])
        self.assertEqual(payload["urls"], [])

    def test_when_the_album_says_so_a_photograph_carries_its_date(self) -> None:
        self.assertTrue(api.taken_at(item("p", "https://lh3/pw/x")).startswith("2026-"))
        self.assertIsNone(api.taken_at(["p", ["u"], None]))


class TestPagingThroughTheWholeAlbum(unittest.TestCase):
    class FakeSession:
        """Three pages, the last without a token."""

        def __init__(self):
            self.headers = {}
            self.pages = [
                reply([item(f"a{i}", f"https://lh3/pw/a{i}") for i in range(3)], "T1"),
                reply([item(f"b{i}", f"https://lh3/pw/b{i}") for i in range(3)], "T2"),
                reply([item("v", "https://lh3/pw/v", video_ms=1000)], None),
            ]
            self.tokens = []

        def get(self, url, timeout=0):
            return type("R", (), {
                "text": '<title>Gala - Google Photos</title>"boq_photosuiserver_1.0"',
                # Where the request landed: a share link is often a short one
                # that redirects, and that is where the key is found.
                "url": SHARE,
                "raise_for_status": lambda self: None,
            })()

        def post(self, url, params=None, data=None, timeout=0):
            sent = json.loads(json.loads(data["f.req"])[0][0][1])
            self.tokens.append(sent[1])
            body = self.pages[len(self.tokens) - 1]
            return type("R", (), {"text": body, "raise_for_status": lambda self: None})()

    def setUp(self) -> None:
        self.session = self.FakeSession()
        self._real = api._session
        api._session = lambda: self.session

    def tearDown(self) -> None:
        api._session = self._real

    def test_it_follows_the_token_until_the_album_runs_out(self) -> None:
        title, items = api.enumerate_album(SHARE)
        self.assertEqual(title, "Gala")
        self.assertEqual(len(items), 7)
        self.assertEqual(self.session.tokens, [None, "T1", "T2"])

    def test_the_result_splits_into_photographs_and_videos(self) -> None:
        title, items = api.enumerate_album(SHARE)
        payload = api.url_list_payload(title, SHARE, items)
        self.assertEqual(len(payload["urls"]), 6)
        self.assertEqual(len(payload["videos"]), 1)

    def test_an_album_that_never_stops_paging_is_an_error(self) -> None:
        """Better to say so than to return a truncated album that looks whole
        -- that is exactly how scrolling misled us."""
        with self.assertRaises(api.AlbumError):
            api.enumerate_album(SHARE, max_pages=2)


if __name__ == "__main__":
    unittest.main()


class TestWhereAGooglePhotosVideoPlays(unittest.TestCase):
    """It plays at Google Photos, because it cannot play here."""

    def setUp(self) -> None:
        import photo_urls
        self.urls = photo_urls

    def test_the_viewer_sends_the_visitor_to_the_item_in_the_album(self) -> None:
        page = self.urls.video_page_url(
            "https://lh3.googleusercontent.com/pw/AP1GczVideo",
            "https://photos.google.com/share/AF1QipAlbum123?key=SECRETKEY",
            "AF1QipItem456",
        )
        self.assertEqual(
            page,
            "https://photos.google.com/share/AF1QipAlbum123/photo/AF1QipItem456?key=SECRETKEY",
        )

    def test_without_the_album_link_it_falls_back_to_the_media_url(self) -> None:
        media = "https://lh3.googleusercontent.com/pw/AP1GczVideo"
        self.assertEqual(self.urls.video_page_url(media, "", ""), media)

    def test_there_is_no_frame_to_play_it_in(self) -> None:
        """Its page refuses to be framed and its stream is tied to whoever
        asked for it, so the viewer shows the poster and a way out."""
        self.assertEqual(
            self.urls.video_player_url("https://lh3.googleusercontent.com/pw/AP1GczVideo"),
            "",
        )

    def test_a_drive_video_still_plays_in_place(self) -> None:
        player = self.urls.video_player_url(
            "https://drive.google.com/file/d/1oasknRkTJq4GW_aXLk5gawhV0fATMeWl/view"
        )
        self.assertIn("/preview", player)


class TestAnAlbumThatAnswersWithNothing(unittest.TestCase):
    """Three albums on this site answer with no items at all. Their photos
    are gone from Google too -- none of the URLs we hold still serve. That
    is worth saying out loud, and worth not writing over a good list."""

    def setUp(self) -> None:
        import tempfile
        self.dir = tempfile.mkdtemp()
        self.out = os.path.join(self.dir, "album.urls.json")
        self.empty = [["id0", [None]], None]
        self._real = api.enumerate_album
        api.enumerate_album = lambda url, pages=400, progress=None: ("Gone", self.empty)

    def tearDown(self) -> None:
        api.enumerate_album = self._real
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_it_refuses_to_replace_a_list_that_had_urls_in_it(self) -> None:
        with open(self.out, "w", encoding="utf-8") as handle:
            json.dump({"urls": ["https://lh3/pw/one", "https://lh3/pw/two"]}, handle)
        self.assertEqual(api.main([SHARE, self.out]), 3)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(len(json.load(handle)["urls"]), 2)

    def test_it_writes_the_empty_list_when_told_to(self) -> None:
        with open(self.out, "w", encoding="utf-8") as handle:
            json.dump({"urls": ["https://lh3/pw/one"]}, handle)
        self.assertEqual(api.main([SHARE, self.out, "--allow-empty"]), 0)
        with open(self.out, encoding="utf-8") as handle:
            self.assertEqual(json.load(handle)["urls"], [])

    def test_a_first_run_may_write_an_empty_list(self) -> None:
        self.assertEqual(api.main([SHARE, self.out]), 0)


class TestAShortShareLink(unittest.TestCase):
    """What people pass round is the short link, and it carries neither the
    album id nor the key."""

    FULL = ("https://photos.google.com/share/AF1QipMyrHYfJbYFsE"
            "?key=a2VhSTRvZFp5U0tscURQaU16S3pNNVdEWmN3YWNB")

    class FakeSession:
        def __init__(self, body):
            self.body = body
            self.asked = []

        def get(self, url, timeout=0):
            self.asked.append(url)
            body = self.body

            class R:
                text = body

                def raise_for_status(self):
                    return None

            return R()

    def test_the_short_link_is_asked_where_it_points(self) -> None:
        # The page escapes the "=" the way a script would.
        escaped = self.FULL.replace("=", "\\u003d")
        session = self.FakeSession(f'junk ["{escaped}",null] junk')
        found = api.resolve_share_url(session, "https://photos.app.goo.gl/abc123")
        self.assertEqual(found, self.FULL)
        self.assertTrue(session.asked[0].endswith("?d=1"),
                        "the plain page decides where to go in its own script")

    def test_a_full_link_is_left_alone(self) -> None:
        session = self.FakeSession("")
        self.assertEqual(api.resolve_share_url(session, self.FULL), self.FULL)
        self.assertEqual(session.asked, [], "nothing to look up")

    def test_a_short_link_that_says_nothing_is_an_error(self) -> None:
        session = self.FakeSession("a page about something else")
        with self.assertRaises(api.AlbumError):
            api.resolve_share_url(session, "https://photos.app.goo.gl/abc123")

    def test_a_link_that_is_neither_is_an_error(self) -> None:
        with self.assertRaises(api.AlbumError):
            api.resolve_share_url(self.FakeSession(""), "https://example.com/album")
