"""Tests for the optional local web API (skipped if web extras are not installed)."""
import os
import tempfile
import unittest
from pathlib import Path

try:
    from fastapi.testclient import TestClient

    from edgefit.samples import make_cnn
    from edgefit.web.app import app
except ImportError:  # pragma: no cover - optional dependency
    TestClient = None
    app = None
    make_cnn = None


@unittest.skipIf(TestClient is None, "install the 'web'/'dev' extras to run web tests")
class WebApiTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._old_job_dir = os.environ.get("EDGEFIT_WEB_JOB_DIR")
        os.environ["EDGEFIT_WEB_JOB_DIR"] = str(Path(self.tmp.name) / "jobs")
        self.addCleanup(self._restore_env, "EDGEFIT_WEB_JOB_DIR", self._old_job_dir)

        model = Path(self.tmp.name) / "cnn.onnx"
        make_cnn(model)
        self.model_bytes = model.read_bytes()
        self.client = TestClient(app)

    @staticmethod
    def _restore_env(name, value):
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value

    def _upload(self, path, filename="model.onnx", **data):
        return self.client.post(
            path,
            files={"file": (filename, self.model_bytes, "application/octet-stream")},
            data=data,
        )

    def test_health_and_metadata(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json()["status"], "ok")

        targets = self.client.get("/api/targets")
        self.assertEqual(targets.status_code, 200)
        self.assertTrue(any(t["name"] == "npu-int8" for t in targets.json()))

        methods = self.client.get("/api/methods")
        self.assertEqual(methods.status_code, 200)
        self.assertTrue(any(m["id"] == "fp32" and m["available"] for m in methods.json()))

        openhw = self.client.get("/api/hardware?category=openhw")
        self.assertEqual(openhw.status_code, 200)
        self.assertTrue(all(t["category"] == "openhw" for t in openhw.json()))

    def test_index_served(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("EdgeFit", res.text)
        self.assertIn("/static/app.js", res.text)

    def test_analyze(self):
        res = self._upload("/api/analyze", target="npu-int8")
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["report"]["target"], "npu-int8")
        self.assertIn("findings", data["report"])
        self.assertIn("EdgeFit report", data["markdown"])

    def test_analyze_rejects_non_onnx_name(self):
        res = self._upload("/api/analyze", filename="model.txt", target="npu-int8")
        self.assertEqual(res.status_code, 400)

    def test_analyze_rejects_unknown_target(self):
        res = self._upload("/api/analyze", target="does-not-exist")
        self.assertEqual(res.status_code, 400)

    def test_upload_size_limit(self):
        old = os.environ.get("EDGEFIT_WEB_MAX_UPLOAD_MB")
        os.environ["EDGEFIT_WEB_MAX_UPLOAD_MB"] = "1"
        self.addCleanup(self._restore_env, "EDGEFIT_WEB_MAX_UPLOAD_MB", old)
        res = self.client.post(
            "/api/analyze",
            files={"file": ("big.onnx", b"x" * (2 * 1024 * 1024), "application/octet-stream")},
            data={"target": "npu-int8"},
        )
        self.assertEqual(res.status_code, 413)

    def test_run_fp32_and_download_artifact(self):
        res = self._upload(
            "/api/run",
            method="fp32",
            target="",
            calib="none",
            samples="2",
            profile_level="off",
        )
        self.assertEqual(res.status_code, 200, res.text)
        data = res.json()
        self.assertEqual(data["quant"]["method"], "fp32")
        self.assertEqual(data["quant"]["source"], "model.onnx")
        self.assertNotIn(self.tmp.name, data["quant"]["output"])
        names = [a["name"] for a in data["artifacts"]]
        self.assertIn("model.fp32.onnx", names)

        artifact = next(a for a in data["artifacts"] if a["name"] == "model.fp32.onnx")
        download = self.client.get(artifact["url"])
        self.assertEqual(download.status_code, 200)
        self.assertGreater(len(download.content), 0)

    def test_run_rejects_unknown_method(self):
        res = self._upload(
            "/api/run",
            method="not-a-method",
            target="",
            calib="random",
            samples="2",
            profile_level="off",
        )
        self.assertEqual(res.status_code, 400)

    def test_missing_artifact(self):
        self.assertEqual(self.client.get("/api/jobs/" + "0" * 32 + "/missing.onnx").status_code, 404)


if __name__ == "__main__":
    unittest.main()
