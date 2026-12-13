import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import onnx

from edgefit.analyzer import analyze_model
from edgefit.cli import main
from edgefit.profiles import ProfileError, builtin_names, load_builtin, load_file
from edgefit.rules import evaluate
from edgefit.samples import make_cnn, make_transformer_block


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(list(argv))
    return code, out.getvalue(), err.getvalue()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.cnn = make_cnn(self.dir / "cnn.onnx")
        self.cnn_dyn = make_cnn(self.dir / "cnn_dyn.onnx", dynamic_batch=True)
        self.tf = make_transformer_block(self.dir / "tf.onnx")

    def tearDown(self):
        self.tmp.cleanup()


class TestAnalyzer(Base):
    def test_cnn_facts(self):
        s = analyze_model(self.cnn)
        self.assertEqual(s.opset, 13)
        self.assertEqual(s.params, 8 * 27 + 8 + 80 + 10)
        self.assertEqual(s.macs, 8 * 32 * 32 * 27 + 10 * 8)  # conv + gemm
        self.assertEqual(s.op_counts["Conv"], 1)
        self.assertFalse(s.inputs[0].dynamic)

    def test_dynamic_input_detected(self):
        self.assertTrue(analyze_model(self.cnn_dyn).inputs[0].dynamic)

    def test_missing_and_corrupt_file(self):
        code, _, err = run("analyze", str(self.dir / "nope.onnx"))
        self.assertEqual(code, 2)
        bad = self.dir / "bad.onnx"
        bad.write_bytes(b"not an onnx file")
        code, _, err = run("analyze", str(bad))
        self.assertEqual(code, 2)
        self.assertIn("error:", err)


class TestRules(Base):
    def test_static_cnn_is_ready_on_npu(self):
        r = evaluate(analyze_model(self.cnn), load_builtin("npu-int8"))
        self.assertEqual(r.verdict, "ready")
        self.assertEqual([f for f in r.findings if f.severity == "error"], [])

    def test_transformer_blocked_on_int8_npu(self):
        r = evaluate(analyze_model(self.tf), load_builtin("npu-int8"))
        titles = " ".join(f.title for f in r.findings)
        self.assertEqual(r.verdict, "blocked")
        self.assertIn("LayerNormalization", titles)
        self.assertIn("Erf", titles)
        self.assertTrue(any(f.code == "EF009" for f in r.findings))

    def test_dynamic_shape_is_error_on_npu_warn_on_cpu(self):
        s = analyze_model(self.cnn_dyn)
        npu = [f for f in evaluate(s, load_builtin("npu-int8")).findings if f.code == "EF002"][0]
        cpu = [f for f in evaluate(s, load_builtin("cpu-int8")).findings if f.code == "EF002"][0]
        self.assertEqual((npu.severity, cpu.severity), ("error", "warn"))

    def test_mcu_size_limit(self):
        p = load_builtin("mcu")
        p.max_model_mb = 0.000001
        r = evaluate(analyze_model(self.cnn), p)
        self.assertTrue(any(f.code == "EF006" for f in r.findings))

    def test_score_never_negative(self):
        p = load_builtin("mcu")
        p.supported_ops = ["Identity"]
        self.assertGreaterEqual(evaluate(analyze_model(self.tf), p).score, 0)


class TestProfiles(unittest.TestCase):
    def test_all_builtins_valid(self):
        self.assertTrue({"cpu-int8", "mcu", "npu-fp16", "npu-int8"}.issubset(set(builtin_names())))
        for n in builtin_names():
            self.assertTrue(load_builtin(n).supported_ops)

    def test_unknown_target(self):
        with self.assertRaises(ProfileError):
            load_builtin("nope")

    def test_custom_profile_validation(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "p.json"
            f.write_text(json.dumps({"name": "x", "precision": "int8", "supported_ops": ["Conv"], "bogus": 1}))
            with self.assertRaises(ProfileError):
                load_file(f)
            f.write_text(json.dumps({"name": "x", "precision": "int8", "supported_ops": ["Conv"]}))
            self.assertEqual(load_file(f).name, "x")


class TestCLI(Base):
    def test_json_output_and_exit_codes(self):
        code, out, _ = run("analyze", str(self.tf), "-f", "json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["verdict"], "blocked")
        self.assertEqual(run("analyze", str(self.tf), "--fail-on", "error")[0], 1)
        self.assertEqual(run("analyze", str(self.cnn), "--fail-on", "error")[0], 0)
        self.assertEqual(run("analyze", str(self.tf), "--fail-under", "90")[0], 1)

    def test_custom_profile_via_cli(self):
        prof = self.dir / "mine.json"
        prof.write_text(json.dumps({"name": "mine", "precision": "fp16", "supported_ops": ["Conv"]}))
        code, out, _ = run("analyze", str(self.cnn), "--profile", str(prof), "-f", "json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["target"], "mine")

    def test_markdown_output_file(self):
        out = self.dir / "r.md"
        self.assertEqual(run("analyze", str(self.tf), "-f", "md", "-o", str(out))[0], 0)
        self.assertIn("# EdgeFit report", out.read_text())

    def test_compare_and_targets_and_demo(self):
        code, out, _ = run("compare", str(self.cnn))
        self.assertIn("npu-int8", out)
        self.assertIn("mcu", run("targets")[1])
        self.assertEqual(run("demo", str(self.dir / "demo"))[0], 0)
        self.assertTrue((self.dir / "demo" / "transformer_block.onnx").exists())

    def test_fix_shapes_resolves_dynamic_input(self):
        fixed = self.dir / "fixed.onnx"
        self.assertEqual(run("fix-shapes", str(self.cnn_dyn), str(fixed), "--batch", "1")[0], 0)
        self.assertFalse(analyze_model(fixed).inputs[0].dynamic)
        onnx.checker.check_model(onnx.load(str(fixed)))
        _, out, _ = run("analyze", str(fixed), "-f", "json")
        self.assertFalse(any(f["code"] == "EF002" for f in json.loads(out)["findings"]))

    def test_fix_shapes_errors(self):
        o = str(self.dir / "o.onnx")
        self.assertEqual(run("fix-shapes", str(self.cnn_dyn), o)[0], 2)
        self.assertEqual(run("fix-shapes", str(self.cnn_dyn), o, "--shape", "ghost=1,2")[0], 2)
        self.assertEqual(run("fix-shapes", str(self.cnn_dyn), o, "--shape", "input=1,3")[0], 2)


if __name__ == "__main__":
    unittest.main()
