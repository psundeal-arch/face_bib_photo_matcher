"""Prepared downloads must not fill the machine up."""
import os
import sys
import time
import unittest
from pathlib import Path
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "website"))

import app  # noqa: E402


class TestWherePreparedDownloadsLive(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._was = os.environ.get("DOWNLOAD_ZIP_DIR")
        os.environ["DOWNLOAD_ZIP_DIR"] = self.tmp.name
        self.addCleanup(self._restore)

    def _restore(self) -> None:
        if self._was is None:
            os.environ.pop("DOWNLOAD_ZIP_DIR", None)
        else:
            os.environ["DOWNLOAD_ZIP_DIR"] = self._was

    def zip_aged(self, name, hours):
        path = Path(self.tmp.name) / name
        path.write_bytes(b"PK\x05\x06" + b"\0" * 18)
        old = time.time() - hours * 3600
        os.utime(path, (old, old))
        return path

    def test_they_are_not_put_in_the_system_temp_directory(self) -> None:
        """On the server that is a tmpfs, so a three-gigabyte zip of
        somebody's photographs is three gigabytes of the machine's memory."""
        os.environ.pop("DOWNLOAD_ZIP_DIR", None)
        where = app.download_zip_dir()
        self.assertNotEqual(where.resolve(), Path(tempfile.gettempdir()).resolve())
        self.assertFalse(
            str(where.resolve()).startswith(str(Path(tempfile.gettempdir()).resolve()) + os.sep))

    def test_a_zip_no_job_remembers_is_swept(self) -> None:
        """Which jobs exist is remembered in the process and nowhere else, so
        a restart forgets them all -- and nothing deleted what they left."""
        stale = self.zip_aged(f"{app.ZIP_NAME_PREFIX}abc.zip", hours=5)
        app._download_jobs.clear()
        self.assertEqual(app.sweep_stale_download_zips(), 1)
        self.assertFalse(stale.exists())

    def test_a_zip_still_within_its_life_is_left_alone(self) -> None:
        fresh = self.zip_aged(f"{app.ZIP_NAME_PREFIX}def.zip", hours=0)
        app._download_jobs.clear()
        self.assertEqual(app.sweep_stale_download_zips(), 0)
        self.assertTrue(fresh.exists())

    def test_a_zip_a_live_job_is_still_filling_is_left_alone(self) -> None:
        """An old mtime means nothing while a job is writing to it."""
        being_written = self.zip_aged(f"{app.ZIP_NAME_PREFIX}ghi.zip", hours=5)
        app._download_jobs.clear()
        app._download_jobs["ghi"] = {
            "job_id": "ghi", "zip_path": str(being_written),
            "created_at": time.time(), "updated_at": time.time(),
        }
        self.addCleanup(app._download_jobs.clear)
        self.assertEqual(app.sweep_stale_download_zips(), 0)
        self.assertTrue(being_written.exists())

    def test_anything_else_in_the_directory_is_not_touched(self) -> None:
        other = Path(self.tmp.name) / "notes.txt"
        other.write_text("mine", encoding="utf-8")
        old = time.time() - 99 * 3600
        os.utime(other, (old, old))
        app._download_jobs.clear()
        app.sweep_stale_download_zips()
        self.assertTrue(other.exists())
