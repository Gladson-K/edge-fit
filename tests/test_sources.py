import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from edgefit.sources import SourceError, _SafeRedirectHandler, detect_kind, resolve_source


class FakeResponse:
    def __init__(self, data: bytes, url: str = "https://example.test/model.onnx"):
        self._data = io.BytesIO(data)
        self.headers = {"Content-Length": str(len(data))}
        self.url = url

    def read(self, n=-1):
        return self._data.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeOpener:
    def __init__(self, response):
        self.response = response

    def open(self, req, timeout=None):
        return self.response


PUBLIC = [(2, 1, 6, "", ("93.184.216.34", 0))]


class TestSources(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.model = self.dir / "m.onnx"
        self.data = b"onnx-fake-weights"
        self.model.write_bytes(self.data)
        self.digest = hashlib.sha256(self.data).hexdigest()

    def tearDown(self):
        self.tmp.cleanup()

    def test_local_source_hash_and_kind(self):
        src = resolve_source(str(self.model))
        self.assertEqual(src.sha256, self.digest)
        self.assertEqual(src.kind, "onnx")
        self.assertFalse(src.downloaded)

    def test_local_hash_mismatch(self):
        with self.assertRaises(SourceError):
            resolve_source(str(self.model), expected_sha256="0" * 64)

    def test_size_limit(self):
        with self.assertRaises(SourceError):
            resolve_source(str(self.model), max_bytes=2)

    def test_missing_file(self):
        with self.assertRaises(SourceError):
            resolve_source(str(self.dir / "nope.onnx"))

    def test_url_requires_opt_in(self):
        with self.assertRaises(SourceError) as ctx:
            resolve_source("https://example.test/model.onnx")
        self.assertIn("--allow-download", str(ctx.exception))

    def test_http_rejected(self):
        with patch("socket.getaddrinfo", return_value=PUBLIC):
            with self.assertRaises(SourceError):
                resolve_source("http://example.test/model.onnx", allow_download=True)

    def test_private_host_rejected(self):
        with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 0))]):
            with self.assertRaises(SourceError):
                resolve_source("https://evil.test/model.onnx", allow_download=True)

    def test_download_with_pinned_hash(self):
        cache = self.dir / "cache"
        with patch("socket.getaddrinfo", return_value=PUBLIC), patch(
            "edgefit.sources._opener", return_value=FakeOpener(FakeResponse(self.data))
        ):
            src = resolve_source(
                "https://example.test/model.onnx",
                allow_download=True,
                expected_sha256=self.digest,
                cache_dir=str(cache),
            )
        self.assertTrue(src.downloaded)
        self.assertEqual(src.sha256, self.digest)
        self.assertTrue(Path(src.path).is_file())

    def test_download_hash_mismatch_removes_file(self):
        cache = self.dir / "cache"
        with patch("socket.getaddrinfo", return_value=PUBLIC), patch(
            "edgefit.sources._opener", return_value=FakeOpener(FakeResponse(self.data))
        ):
            with self.assertRaises(SourceError):
                resolve_source(
                    "https://example.test/model.onnx",
                    allow_download=True,
                    expected_sha256="0" * 64,
                    cache_dir=str(cache),
                )
        self.assertFalse((cache / "model.onnx").exists())

    def test_redirect_to_private_host_rejected(self):
        handler = _SafeRedirectHandler()
        with patch("socket.getaddrinfo", return_value=[(2, 1, 6, "", ("127.0.0.1", 0))]):
            with self.assertRaises(SourceError):
                handler.redirect_request(None, None, 302, "Found", {}, "https://127.0.0.1/model.onnx")

    def test_redirect_to_http_rejected(self):
        with self.assertRaises(SourceError):
            _SafeRedirectHandler().redirect_request(
                None, None, 302, "Found", {}, "http://example.test/model.onnx"
            )

    def test_detect_kind(self):
        self.assertEqual(detect_kind(self.model), "onnx")
        pt = self.dir / "m.pt"
        pt.write_bytes(b"x")
        self.assertEqual(detect_kind(pt), "torch")


if __name__ == "__main__":
    unittest.main()
