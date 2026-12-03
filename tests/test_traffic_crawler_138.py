import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import threading
from datetime import datetime, timezone
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from scripts import traffic_crawler_138 as crawler


CAMERA = "a" * 24
NOW = datetime.now(timezone.utc)


class CrawlerResourceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def queue(self, **kwargs):
        queue = crawler.Queue(self.root, "test/bucket", min_free_bytes=0, **kwargs)
        self.addCleanup(queue.db.close)
        return queue

    def test_spool_byte_limit_and_replacement_accounting(self):
        queue = self.queue(max_bytes=6)
        path = CAMERA + "/first.jpg"
        queue.restore(path, b"1234")
        queue.restore(path, b"123456")
        self.assertEqual((queue.disk_bytes, queue.disk_images), (6, 1))
        with self.assertRaises(crawler.StorageFull):
            queue.restore(CAMERA + "/second.jpg", b"x")
        self.assertEqual(queue.stats(), (1, 6))
        self.assertFalse((queue.pending_dir / CAMERA / "second.jpg").exists())

    def test_spool_file_count_limit(self):
        queue = self.queue(max_images=1)
        queue.restore(CAMERA + "/first.jpg", b"1")
        with self.assertRaises(crawler.StorageFull):
            queue.restore(CAMERA + "/second.jpg", b"2")
        self.assertEqual(queue.disk_images, 1)

    def test_orphans_and_partial_writes_count_towards_quota(self):
        folder = self.root / "pending" / CAMERA
        folder.mkdir(parents=True)
        (folder / "orphan.jpg").write_bytes(b"1234")
        (folder / "interrupted.part").write_bytes(b"56")
        queue = self.queue(max_bytes=6)
        with self.assertRaises(crawler.StorageFull):
            queue.restore(CAMERA + "/new.jpg", b"7")
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unbounded read")):
            self.assertEqual(queue.recover(), 1)
        self.assertEqual(queue.stats(), (1, 4))
        digest = queue.db.execute("SELECT sha256 FROM images").fetchone()[0]
        self.assertEqual(digest, hashlib.sha256(b"1234").hexdigest())

    def test_free_disk_reserve_checked_before_writing(self):
        queue = self.queue()
        queue.min_free_bytes = 100
        with patch.object(crawler.shutil, "disk_usage", return_value=SimpleNamespace(
            free=100 + crawler.DISK_WRITE_MARGIN + 3
        )):
            with self.assertRaises(crawler.StorageFull):
                queue.restore(CAMERA + "/first.jpg", b"1234")
        self.assertEqual(queue.stats(), (0, 0))
        self.assertEqual(queue.disk_bytes, 0)

    def test_cleanup_releases_quota_and_truncates_wal(self):
        queue = self.queue(max_images=600)
        for index in range(600):
            queue.restore(f"{CAMERA}/{index}.jpg", b"x")
        queue.acknowledge(queue.pending(), keep_uploaded=False)
        self.assertEqual((queue.disk_images, queue.disk_bytes), (0, 0))
        self.assertEqual(queue.stats(), (0, 0))
        self.assertEqual((self.root / "queue.sqlite3-wal").stat().st_size, 0)
        queue.restore(CAMERA + "/new.jpg", b"ok")
        self.assertEqual(queue.stats(), (1, 2))

    def test_ram_limit_includes_inflight_uploads(self):
        entered, release = threading.Event(), threading.Event()

        def upload(*args, **kwargs):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test upload timed out")

        buffer = crawler.MemoryBuffer(SimpleNamespace(batch_bucket_files=upload), "test/bucket", None,
                                      batch_images=1, max_images=2, max_bytes=6)
        try:
            buffer.stage(CAMERA, b"abc", NOW)
            self.assertTrue(entered.wait(2))
            buffer.stage(CAMERA, b"def", NOW)
            with self.assertRaises(crawler.BufferFull):
                buffer.stage(CAMERA, b"ghi", NOW)
            self.assertEqual(buffer.stats()["pending_bytes"], 6)
            self.assertEqual(buffer.stats()["inflight_images"], 1)
        finally:
            release.set()
            self.assertTrue(buffer.close(self.queue()))
        self.assertEqual(buffer.stats()["pending_bytes"], 0)

    def test_upload_splits_by_bytes_below_image_threshold(self):
        api = Mock()
        first_upload = threading.Event()
        api.batch_bucket_files.side_effect = lambda *a, **k: first_upload.set()
        buffer = crawler.MemoryBuffer(api, "test/bucket", None, batch_images=100,
                                      max_bytes=20, max_batch_bytes=4)
        try:
            buffer.stage(CAMERA, b"abc", NOW)
            buffer.stage(CAMERA, b"def", NOW)
            self.assertTrue(first_upload.wait(2), "byte threshold must trigger without 100 images")
        finally:
            self.assertTrue(buffer.close(self.queue()))
        self.assertEqual(buffer.uploaded, 2)
        for call in api.batch_bucket_files.call_args_list:
            self.assertLessEqual(sum(len(body) for body, _ in call.kwargs["add"]), 4)

    def test_failed_uploads_keep_paths_and_shutdown_reports_drops(self):
        api = Mock()
        api.batch_bucket_files.side_effect = OSError("offline")
        queue = self.queue(max_images=1)
        buffer = crawler.MemoryBuffer(api, "test/bucket", None, batch_images=100)
        buffer.stage(CAMERA, b"first", NOW)
        buffer.stage(CAMERA, b"second", NOW)
        expected = [path for path, _ in buffer.items]
        self.assertFalse(buffer.close(queue))
        self.assertEqual((buffer.saved, buffer.dropped), (1, 1))
        self.assertEqual(buffer.stats()["pending_bytes"], 0)
        self.assertEqual(queue.pending()[0][0], expected[0])
        self.assertEqual([path for _, path in api.batch_bucket_files.call_args.kwargs["add"]], expected)
        self.assertFalse(buffer.thread.is_alive())

    def test_retry_preserves_remote_paths(self):
        api = Mock()
        api.batch_bucket_files.side_effect = [OSError("partial upload"), None]
        buffer = crawler.MemoryBuffer(api, "test/bucket", None, batch_images=1, retry_seconds=0)
        buffer.stage(CAMERA, b"photo", NOW)
        with buffer.condition:
            self.assertTrue(buffer.condition.wait_for(lambda: buffer.uploaded == 1, timeout=2))
        self.assertTrue(buffer.close(self.queue()))
        self.assertEqual(api.batch_bucket_files.call_args_list[0], api.batch_bucket_files.call_args_list[1])

    def test_download_submission_stops_when_consumer_is_blocked(self):
        started = []
        lock, ready = threading.Lock(), threading.Event()
        stop = threading.Event()

        def fetcher(camera, stop):
            with lock:
                started.append(camera)
                if len(started) == 3:
                    ready.set()
            return camera, b"photo", NOW, "ok"

        results = crawler.bounded_fetch(list(range(138)), 3, fetcher, stop)
        try:
            next(results)
            self.assertTrue(ready.wait(2))
            self.assertEqual(len(started), 3)
        finally:
            stop.set()
            results.close()
        self.assertEqual(len(started), 3)

    def test_huge_jpeg_rejected_before_decode(self):
        image = Mock(format="JPEG", width=4000, height=4000)
        context = Mock()
        context.__enter__ = Mock(return_value=image)
        context.__exit__ = Mock(return_value=False)
        with patch("PIL.Image.open", return_value=context):
            self.assertFalse(crawler.validate_jpeg(b"\xff\xd8" + b"x" * 6000))
        image.load.assert_not_called()

    def test_valid_photo_and_placeholder(self):
        import random
        photo = Image.frombytes("RGB", (320, 180), random.Random(42).randbytes(320 * 180 * 3))
        encoded = io.BytesIO()
        photo.save(encoded, format="JPEG")
        self.assertTrue(crawler.validate_jpeg(encoded.getvalue()))
        blank = io.BytesIO()
        Image.new("RGB", (640, 480)).save(blank, format="JPEG")
        self.assertFalse(crawler.validate_jpeg(blank.getvalue()))

    def test_fetch_checks_declared_and_streamed_response_size(self):
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        session = Mock()
        session.get.return_value = response
        with patch.object(crawler.HTTP, "session", session, create=True):
            response.headers = {"Content-Length": str(crawler.MAX_IMAGE_BYTES + 1)}
            self.assertEqual(crawler.fetch({"id": CAMERA})[3], "response_too_large")
            response.iter_content.assert_not_called()
            response.headers = {}
            response.iter_content.return_value = [b"123456", b"78901"]
            with patch.object(crawler, "MAX_IMAGE_BYTES", 10):
                self.assertEqual(crawler.fetch({"id": CAMERA})[3], "response_too_large")

    def test_fetch_honors_stop_during_streaming(self):
        stop = threading.Event()
        response = Mock(headers={})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)

        def chunks(*args):
            stop.set()
            yield b"data"

        response.iter_content.side_effect = chunks
        session = Mock()
        session.get.return_value = response
        with patch.object(crawler.HTTP, "session", session, create=True):
            self.assertEqual(crawler.fetch({"id": CAMERA}, stop)[3], "cancelled")

    def test_fetch_has_total_stream_deadline(self):
        response = Mock(headers={})
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.iter_content.return_value = [b"data"]
        session = Mock()
        session.get.return_value = response
        with patch.object(crawler.HTTP, "session", session, create=True), patch.object(
            crawler.time, "monotonic", side_effect=[0, 31]
        ):
            self.assertEqual(crawler.fetch({"id": CAMERA})[3], "response_deadline")

    def test_upload_guard_preserves_disk_reserve(self):
        api = Mock()
        guarded = crawler.DiskGuardedApi(api, self.root, 100)
        with patch.object(crawler.shutil, "disk_usage", return_value=SimpleNamespace(free=100)):
            with self.assertRaises(crawler.StorageFull):
                guarded.batch_bucket_files("test/bucket", add=[(b"photo", "photo.jpg")], token=None)
        api.batch_bucket_files.assert_not_called()

    def test_recovery_upload_splits_by_bytes_and_keeps_unacked_files_on_error(self):
        queue = self.queue()
        queue.restore(CAMERA + "/first.jpg", b"123")
        queue.restore(CAMERA + "/second.jpg", b"456")
        api = Mock()
        with patch.object(crawler, "MAX_BATCH_BYTES", 4):
            self.assertEqual(crawler.flush(queue, api, "test/bucket", None, False), (True, 2))
        self.assertEqual(api.batch_bucket_files.call_count, 2)
        self.assertEqual(queue.disk_bytes, 0)
        queue.restore(CAMERA + "/third.jpg", b"789")
        api.batch_bucket_files.side_effect = OSError("offline")
        stop = threading.Event()
        stop.set()
        self.assertEqual(crawler.flush(queue, api, "test/bucket", None, False, stop), (False, 0))
        self.assertEqual(queue.stats(), (1, 3))

    def test_complete_cycle_flushes_final_partial_batch_and_updates_health(self):
        args = crawler.parse_args(["--data-dir", str(self.root), "--iterations", "1", "--interval", "0"])
        queue, api = self.queue(), Mock()
        cameras = [{"id": f"{index:024x}"} for index in range(20)]

        def fetcher(camera, stop):
            return camera, camera["id"].encode(), NOW, "ok"

        self.assertEqual(crawler.run_cycles(queue, cameras, args, api, None,
                                           threading.Event(), fetcher), 0)
        health = json.loads((self.root / "health.json").read_text())
        self.assertEqual(health["state"], "stopped")
        self.assertEqual(health["uploaded_images"], 20)
        self.assertEqual(health["pending_bytes"], 0)
        self.assertEqual(queue.cycle_number(), 1)

    def test_nonfinite_limits_rejected(self):
        for flag in ["--interval", "--max-ram-mb", "--max-spool-mb", "--min-free-disk-mb"]:
            for value in ["nan", "inf"]:
                with self.subTest(flag=flag, value=value), patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit):
                        crawler.parse_args([flag, value])

    def test_unwritable_health_does_not_mask_shutdown_or_return_success(self):
        args = crawler.parse_args(["--data-dir", str(self.root), "--iterations", "1"])
        queue, api = self.queue(), Mock()
        with patch.object(crawler, "atomic_write", side_effect=OSError("ENOSPC")):
            self.assertEqual(crawler.run_cycles(queue, [], args, api, None, threading.Event()), 1)
        self.assertEqual(queue.stats(), (0, 0))

    def test_exported_instructions_use_current_resource_limits(self):
        assets = crawler.embedded_assets()
        readme = assets["VPS_README.txt"].decode()
        self.assertIn("128 MiB of JPEG payload", readme)
        self.assertIn("--max-spool-mb 512", readme)
        self.assertNotIn(" > crawler.out", readme)
        self.assertEqual(len(crawler.cameras_from_assets(assets)), 138)

    def test_upload_environment_is_private_and_bounded(self):
        with patch.dict(os.environ, {}, clear=True):
            crawler.configure_upload_environment(self.root)
            self.assertEqual(os.environ["HF_XET_CACHE"], str(self.root / "hf_xet"))
            self.assertEqual(os.environ["HF_XET_HIGH_PERFORMANCE"], "0")
            self.assertEqual(int(os.environ["HF_XET_SHARD_CACHE_SIZE_LIMIT"]), 64 * 1024**2)

    def test_upload_errors_show_network_cause_without_credentials(self):
        token = "hf_FakeSecretForTestingOnly"
        cause = OSError("[Errno -3] Temporary failure in name resolution")
        error = ConnectionError(
            f"Failed https://user:proxysecret@cas-server.xethub.hf.co/private?X-Amz-Signature=signedsecret "
            f"Authorization: Bearer {token} token=anothersecret"
        )
        error.__cause__ = cause
        detail = crawler.upload_error_detail(error, token)
        self.assertIn("ConnectionError", detail)
        self.assertIn("cas-server.xethub.hf.co", detail)
        self.assertIn("Temporary failure in name resolution", detail)
        for secret in (token, "proxysecret", "signedsecret", "anothersecret", "/private"):
            self.assertNotIn(secret, detail)

    def test_upload_error_detail_has_bounded_length_and_handles_cause_cycle(self):
        error = OSError("x" * 5000)
        error.__cause__ = error
        self.assertLess(len(crawler.upload_error_detail(error)), 700)

    def test_recovery_log_includes_detail_and_retains_failed_photos(self):
        queue = self.queue()
        path = CAMERA + "/first.jpg"
        queue.restore(path, b"photo")
        api = Mock()
        api.batch_bucket_files.side_effect = ConnectionError("certificate verify failed: hf_FakeSecret")
        stop = threading.Event()
        stop.set()
        with self.assertLogs(crawler.LOG, level="ERROR") as output:
            self.assertEqual(crawler.flush(queue, api, "test/bucket", "hf_FakeSecret", False, stop),
                             (False, 0))
        self.assertIn("certificate verify failed", " ".join(output.output))
        self.assertNotIn("hf_FakeSecret", " ".join(output.output))
        self.assertEqual(queue.stats(), (1, 5))
        self.assertTrue((queue.pending_dir / path).exists())

    def diagnostic_api(self, role="write"):
        api = Mock(endpoint="https://huggingface.co")
        api.whoami.return_value = {"name": "test", "auth": {"accessToken": {"role": role}}}
        api.bucket_info.return_value = SimpleNamespace(id="test/bucket")
        return api

    def test_diagnostics_check_read_access_and_transport_without_uploads(self):
        api = self.diagnostic_api()
        response = Mock(status_code=403)
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        session = Mock()
        session.head.return_value = response
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        with patch("requests.Session", return_value=session):
            report = crawler.diagnose_upload(api, "test/bucket", "hf_FakeSecret")
        self.assertTrue(report["preflight_ok"])
        self.assertFalse(report["upload_verified"])
        api.batch_bucket_files.assert_not_called()
        session.post.assert_not_called()
        self.assertEqual(session.head.call_count, 5)
        self.assertNotIn("hf_FakeSecret", json.dumps(report))

    def test_diagnostics_distinguish_read_token_and_blocked_xet(self):
        api = self.diagnostic_api(role="read")
        session = Mock()
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        session.head.side_effect = ConnectionError("DNS failed")
        with patch("requests.Session", return_value=session):
            report = crawler.diagnose_upload(api, "test/bucket", "hf_FakeSecret")
        self.assertFalse(report["preflight_ok"])
        self.assertIn("read-only", report["checks"]["token"]["error"])
        self.assertFalse(report["checks"]["cas-server.xethub.hf.co"]["https_reachable"])
        self.assertTrue(report["checks"]["bucket_read_access"]["ok"])

    def test_diagnostics_redact_api_failures_but_continue_network_checks(self):
        api = self.diagnostic_api()
        api.whoami.side_effect = ConnectionError("failed with hf_FakeSecret")
        api.bucket_info.side_effect = ConnectionError("bucket unavailable")
        session = Mock()
        session.__enter__ = Mock(return_value=session)
        session.__exit__ = Mock(return_value=False)
        session.head.side_effect = ConnectionError("network unreachable")
        with patch("requests.Session", return_value=session):
            report = crawler.diagnose_upload(api, "test/bucket", "hf_FakeSecret")
        self.assertFalse(report["preflight_ok"])
        self.assertNotIn("hf_FakeSecret", json.dumps(report))
        self.assertEqual(session.head.call_count, 5)


if __name__ == "__main__":
    unittest.main()
