import io
import json
import unittest
from contextlib import redirect_stdout

from edgefit.cli import main
from edgefit.profiles import builtin_names, list_profiles, load_builtin, open_hardware_names
from edgefit.quant.registry import capability_matrix

CORE = {"cpu-int8", "mcu", "npu-fp16", "npu-int8"}


class TestHardwareProfiles(unittest.TestCase):
    def test_core_targets_present(self):
        self.assertTrue(CORE.issubset(set(builtin_names())))

    def test_many_open_hardware_targets(self):
        names = open_hardware_names()
        self.assertGreaterEqual(len(names), 10)
        for expected in (
            "openhw-riscv-int8",
            "openhw-esp32-int8",
            "openhw-coral-int8",
            "openhw-k210-int8",
            "openhw-gap9-int8",
            "openhw-neat-sky130",
            "openhw-ethos-u-int8",
        ):
            self.assertIn(expected, names)

    def test_extends_merges_supported_ops(self):
        child = load_builtin("openhw-riscv-int8")
        parent = load_builtin("mcu")
        self.assertEqual(child.supported_ops, parent.supported_ops)
        self.assertEqual(child.category, "openhw")

    def test_all_profiles_validate(self):
        profiles = list_profiles()
        self.assertGreaterEqual(len(profiles), 14)
        for p in profiles:
            self.assertTrue(p.supported_ops, p.name)
            self.assertGreater(p.peak_tops, 0)

    def test_neat_power_budget(self):
        p = load_builtin("openhw-neat-sky130")
        self.assertEqual(p.power_budget_uw, 10)
        self.assertFalse(p.verified)

    def test_capability_matrix_has_all_methods(self):
        ids = {row["id"] for row in capability_matrix()}
        self.assertIn("w8a8", ids)
        self.assertIn("w4a16", ids)
        self.assertIn("fp8", ids)


class TestHardwareCLI(unittest.TestCase):
    def _run(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(list(argv))
        return code, out.getvalue()

    def test_hardware_json(self):
        code, out = self._run("hardware", "--category", "openhw", "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertGreaterEqual(len(data), 10)
        self.assertTrue(all(row["category"] == "openhw" for row in data))

    def test_methods_all(self):
        code, out = self._run("methods", "--all")
        self.assertEqual(code, 0)
        self.assertIn("smoothquant", out)
        self.assertIn("w8a8", out)


if __name__ == "__main__":
    unittest.main()
