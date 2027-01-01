import builtins
import subprocess
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draw  # noqa: E402


class TestEnsureDeps(unittest.TestCase):
    def _run_with_modules(self, installed_versions: dict[str, str | None]):
        orig_import = builtins.__import__
        installed_pkgs = []

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "pip":
                return types.ModuleType("pip")
            if name in installed_versions:
                ver = installed_versions[name]
                if ver is None:
                    raise ImportError(f"No module named {name!r}")
                mod = types.ModuleType(name)
                mod.__version__ = ver
                return mod
            return orig_import(name, globals, locals, fromlist, level)

        def fake_check_call(cmd, env=None):
            installed_pkgs.extend(cmd[4:])
            return 0

        with mock.patch("builtins.__import__", side_effect=fake_import), mock.patch.object(
            subprocess, "check_call", side_effect=fake_check_call
        ):
            err = draw.确保依赖()
        return err, installed_pkgs

    def test_detects_missing_einops_and_scipy(self):
        err, pkgs = self._run_with_modules({
            "torch": "2.7.1+cu126",
            "transformers": "4.44.2",
            "einops": None,
            "scipy": None,
            "PIL": "11.0.0",
            "numpy": "2.1.0",
            "safetensors": "0.4.5",
            "peft": "0.13.0",
        })
        self.assertIsNone(err)
        self.assertIn("einops", pkgs)
        self.assertIn("scipy", pkgs)

    def test_detects_outdated_torch_and_transformers(self):
        err, pkgs = self._run_with_modules({
            "torch": "2.6.0+cu124",
            "transformers": "4.36.2",
            "einops": "0.8.0",
            "scipy": "1.14.0",
            "PIL": "11.0.0",
            "numpy": "2.1.0",
            "safetensors": "0.4.5",
            "peft": "0.13.0",
        })
        self.assertIsNone(err)
        self.assertTrue(any(p.startswith("torch>=") for p in pkgs), f"expected torch>= in {pkgs}")
        self.assertTrue(any(p.startswith("transformers>=") for p in pkgs), f"expected transformers>= in {pkgs}")

    def test_all_satisfied_skips_pip(self):
        err, pkgs = self._run_with_modules({
            "torch": "2.7.1+cu126",
            "transformers": "5.2.0",
            "einops": "0.8.0",
            "scipy": "1.14.0",
            "PIL": "11.0.0",
            "numpy": "2.1.0",
            "safetensors": "0.4.5",
            "peft": "0.13.0",
        })
        self.assertIsNone(err)
        self.assertEqual(pkgs, [])


if __name__ == "__main__":
    unittest.main()
