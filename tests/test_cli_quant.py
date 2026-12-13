import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from edgefit.cli import main
from edgefit.samples import make_cnn

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class TestQuantizeCLI(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.model = make_cnn(self.dir / "cnn.onnx")

    def tearDown(self):
        self.tmp.cleanup()

    def test_fp32_json(self):
        code, out, _ = run("quantize", str(self.model), "--method", "fp32", "-f", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["method"], "fp32")
        self.assertTrue(Path(data["output"]).is_file())

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_w8a8_gate(self):
        code, _, _ = run(
            "quantize", str(self.model), "--method", "w8a8", "--samples", "2",
            "--fail-on-accuracy", "0.5", "-o", str(self.dir / "q.onnx"),
        )
        self.assertEqual(code, 0)
        code, _, err = run(
            "quantize", str(self.model), "--method", "w8a8", "--samples", "2",
            "--fail-on-accuracy", "1.1", "-o", str(self.dir / "q2.onnx"),
        )
        self.assertEqual(code, 1)
        self.assertIn("FAIL", err)

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_run_offline_profile(self):
        code, out, _ = run(
            "run", str(self.model), "--method", "w8a8", "--profile-level", "off",
            "--output-dir", str(self.dir / "out"), "--samples", "2",
        )
        self.assertEqual(code, 0)
        self.assertIn("EdgeFit quantization", out)
        self.assertTrue((self.dir / "out" / "cnn.w8a8.onnx").is_file())

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_run_latency_gate(self):
        code, _, err = run(
            "run", str(self.model), "--method", "w8a8", "--profile-level", "basic",
            "--output-dir", str(self.dir / "out2"), "--samples", "2",
            "--fail-on-latency", "0.000001",
        )
        self.assertEqual(code, 1)
        self.assertIn("host latency", err)

    def test_url_without_allow_download_fails(self):
        code, _, err = run("quantize", "https://example.test/m.onnx", "--method", "fp32")
        self.assertEqual(code, 2)
        self.assertIn("allow-download", err)


if __name__ == "__main__":
    unittest.main()
