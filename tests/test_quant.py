import tempfile
import unittest
from pathlib import Path

import onnx

from edgefit.analyzer import analyze_model
from edgefit.quant import QuantError, quantize
from edgefit.quant.registry import all_methods, available_methods, capability_matrix, get_method
from edgefit.quant.validate import compare_outputs, evaluate_accuracy, make_inputs, run_model
from edgefit.samples import make_cnn, make_transformer_block

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cnn = make_cnn(self.dir / "cnn.onnx")
        self.tf = make_transformer_block(self.dir / "tf.onnx")

    def tearDown(self):
        self.tmp.cleanup()


class TestRegistry(unittest.TestCase):
    def test_ids_present(self):
        ids = {m.id for m in all_methods()}
        for expected in ("w8a8", "w8a8-op", "w8a8-dyn", "w8a16", "w4a16", "w4a8", "w16a16", "fp8", "fp16", "mixed"):
            self.assertIn(expected, ids)

    def test_unknown_method(self):
        with self.assertRaises(QuantError):
            get_method("nope")

    def test_capability_matrix_serialisable(self):
        matrix = capability_matrix()
        self.assertTrue(all("available" in row and "reason" in row for row in matrix))

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_available_methods_with_ort(self):
        ids = {m.id for m in available_methods()}
        self.assertIn("w8a8", ids)
        self.assertNotIn("smoothquant", ids)


class TestQuantize(Base):
    def test_fp32_passthrough(self):
        q = quantize(self.cnn, str(self.dir / "o.onnx"), method_id="fp32", validate=False)
        self.assertTrue(Path(q.output).is_file())
        onnx.checker.check_model(onnx.load(q.output))
        self.assertEqual(q.opset, 13)

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_w8a8_accuracy(self):
        q = quantize(self.cnn, str(self.dir / "o.onnx"), method_id="w8a8", calib="random", sample_count=2)
        onnx.checker.check_model(onnx.load(q.output))
        self.assertIsNotNone(q.accuracy, q.accuracy_error)
        self.assertGreater(q.accuracy["min_cosine"], 0.99)

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_multiple_methods_produce_models(self):
        for method in ("w8a8-dyn", "w8a8-op", "w8a16", "w4a8", "mixed"):
            with self.subTest(method=method):
                out = self.dir / f"{method}.onnx"
                q = quantize(self.cnn, str(out), method_id=method, calib="random", sample_count=2, validate=False)
                self.assertTrue(out.is_file())
                onnx.checker.check_model(onnx.load(str(out)))
                self.assertGreater(q.size_bytes, 0)

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_static_requires_calibration(self):
        with self.assertRaises(QuantError):
            quantize(self.cnn, str(self.dir / "o.onnx"), method_id="w8a8", calib="none", validate=False)

    @unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
    def test_planned_method_rejected(self):
        with self.assertRaises(QuantError):
            quantize(self.cnn, str(self.dir / "o.onnx"), method_id="smoothquant", validate=False)

    def test_quantized_model_analyzes(self):
        q = quantize(self.cnn, str(self.dir / "o.onnx"), method_id="fp32", validate=False)
        stats = analyze_model(q.output)
        self.assertGreater(stats.params, 0)


@unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
class TestValidation(Base):
    def test_self_comparison_is_identity(self):
        acc = evaluate_accuracy(self.cnn, self.cnn, samples=2)
        self.assertGreater(acc["min_cosine"], 0.999999)
        self.assertLess(acc["mean_rmse"], 1e-9)

    def test_compare_outputs(self):
        feeds = make_inputs(self.cnn, count=1)[0]
        ref = run_model(self.cnn, feeds)
        again = run_model(self.cnn, feeds)
        cmp = compare_outputs(ref, again)
        self.assertGreater(cmp["min_cosine"], 0.999999)

    def test_transformer_w8a8(self):
        q = quantize(self.tf, str(self.dir / "tf.w8a8.onnx"), method_id="w8a8", calib="random", sample_count=2)
        self.assertTrue(Path(q.output).is_file())


if __name__ == "__main__":
    unittest.main()
