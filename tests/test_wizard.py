import tempfile
import unittest
from pathlib import Path

from edgefit.profiles import builtin_names
from edgefit.quant.registry import available_methods
from edgefit.samples import make_cnn
from edgefit.wizard import run_wizard

try:
    import onnxruntime  # noqa: F401
    HAVE_ORT = True
except ImportError:
    HAVE_ORT = False


def scripted(lines):
    it = iter(lines)

    def _input(_prompt):
        return next(it)

    return _input


@unittest.skipUnless(HAVE_ORT, "onnxruntime not installed")
class TestWizard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.model = make_cnn(self.dir / "cnn.onnx")

    def tearDown(self):
        self.tmp.cleanup()

    def test_scripted_quantize(self):
        targets = builtin_names()
        target_idx = str(targets.index("npu-int8") + 1)
        methods = available_methods()
        method_idx = str(next(i for i, m in enumerate(methods) if m.id == "w8a8") + 1)
        lines = [str(self.model), target_idx, method_idx, "1", "no", "no", str(self.dir / "out")]

        def _input(prompt):
            value = lines.pop(0)
            return value

        code = run_wizard(input_fn=_input, output_fn=lambda *_: None)
        self.assertEqual(code, 0)
        out = self.dir / "out" / "cnn.w8a8.onnx"
        self.assertTrue(out.is_file())

    def test_wizard_eof_returns_error(self):
        def _input(_prompt):
            raise EOFError

        self.assertEqual(run_wizard(input_fn=_input, output_fn=lambda *_: None), 2)

    def test_wizard_rejects_empty_source(self):
        lines = [""]
        code = run_wizard(input_fn=lambda _p: lines.pop(0), output_fn=lambda *_: None)
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
