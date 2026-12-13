import json
import tempfile
import unittest
from pathlib import Path

from edgefit.profiling import profile_model
from edgefit.quant import quantize
from edgefit.quant.validate import evaluate_accuracy
from edgefit.report_profile import (
    render_profile_json,
    render_profile_markdown,
    render_profile_text,
    render_quant_markdown,
)
from edgefit.samples import make_cnn

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


@unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
class TestProfiling(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cnn = make_cnn(self.dir / "cnn.onnx")

    def tearDown(self):
        self.tmp.cleanup()

    def test_profile_layers_and_renderers(self):
        rep = profile_model(self.cnn, runs=2, warmup=1, threads=1)
        self.assertGreater(rep.wall_ms_mean, 0)
        self.assertTrue(rep.layers)
        self.assertGreater(sum(x.percent for x in rep.layers), 99.0)
        self.assertTrue(any(x.op for x in rep.layers))

        text = render_profile_text(rep)
        self.assertIn("LAYER", text)
        md = render_profile_markdown(rep)
        self.assertIn("Per-layer profile", md)
        payload = json.loads(render_profile_json(rep))
        self.assertEqual(payload["runs"], 2)
        self.assertTrue(payload["layers"])

    def test_profile_with_reference_accuracy(self):
        q = quantize(self.cnn, str(self.dir / "q.onnx"), method_id="w8a8", calib="random", sample_count=2)
        acc = evaluate_accuracy(self.cnn, q.output, samples=2)
        rep = profile_model(q.output, runs=1, warmup=0)
        text = render_profile_text(rep, q, accuracy=acc)
        self.assertIn("min cosine", text)
        md = render_profile_markdown(rep, q, accuracy=acc)
        self.assertIn("min cosine", md)

    def test_quant_markdown(self):
        q = quantize(self.cnn, str(self.dir / "q.onnx"), method_id="fp32", validate=False)
        md = render_quant_markdown(q)
        self.assertIn("# EdgeFit quantization", md)


if __name__ == "__main__":
    unittest.main()
