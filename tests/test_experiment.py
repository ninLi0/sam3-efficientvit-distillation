"""Fast CPU checks for experiment selection and score reporting."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_experiment as experiment
from distill import cpu_inputs


class RunnerTests(unittest.TestCase):
    def test_default_does_not_use_recorded_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "distill"
            bundle.mkdir(parents=True)
            (bundle / "cpu-inputs.json").write_text("{}")
            arms = {"released": np.array([[0.7]]), "self": np.array([[0.75]]),
                    "sam3": np.array([[0.8]])}
            with (patch.object(experiment, "ROOT", root),
                  patch.object(sys, "argv", ["run_experiment.py"]),
                  patch.object(experiment, "portable_scores", return_value=[("example", ["a"], arms)]) as cpu,
                  patch.object(experiment, "read_scores", side_effect=AssertionError),
                  contextlib.redirect_stdout(io.StringIO())):
                experiment.main()
            cpu.assert_called_once()
            self.assertIsNone(cpu.call_args.args[0])
            result = json.loads(next(root.glob("runs/*/summary.json")).read_text())
            self.assertEqual(result["scope"], "sample")
            self.assertNotIn("scores_sha256", result)
            gain = result["datasets"]["example"]["sam3_minus_control"]["self"]
            self.assertAlmostEqual(gain["points"], 5.0)
            self.assertNotIn("ci95", gain)

    def test_missing_package_never_falls_back_to_saved_results(self):
        with (tempfile.TemporaryDirectory() as directory,
              patch.object(experiment, "ROOT", Path(directory)),
              patch.object(sys, "argv", ["run_experiment.py"]),
              patch.object(experiment, "read_scores", side_effect=AssertionError),
              contextlib.redirect_stderr(io.StringIO()) as err,
              self.assertRaises(SystemExit) as error):
            experiment.main()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("CPU inputs are missing", err.getvalue())

    def test_reject_mixed_modes(self):
        for flag in ("--live", "--full", "--controls", "--released-only"):
            with (self.subTest(flag=flag),
                  patch.object(sys, "argv", ["run_experiment.py", "--recorded", flag]),
                  contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit) as error):
                experiment.main()
            self.assertEqual(error.exception.code, 2)

    def test_download_checks_integrity_and_reuses_valid_files(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            source, dest = folder / "input", folder / "cached"
            source.write_bytes(b"expected")
            want = experiment.fingerprint(source)
            dest.write_bytes(b"incomplete")
            self.assertEqual(cpu_inputs.fetch(source.as_uri(), dest, want), dest)
            self.assertEqual(dest.read_bytes(), b"expected")
            with patch.object(cpu_inputs, "urlopen", side_effect=AssertionError):
                self.assertEqual(cpu_inputs.fetch(source.as_uri(), dest, want), dest)

    def test_invalid_download_cannot_replace_an_existing_file(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(cpu_inputs.time, "sleep"):
            folder = Path(directory)
            source, dest = folder / "input", folder / "cached"
            source.write_bytes(b"wrong data")
            dest.write_bytes(b"previous file")
            with self.assertRaisesRegex(RuntimeError, "SHA-256 mismatch"):
                cpu_inputs.fetch(source.as_uri(), dest, "0" * 64)
            self.assertEqual(dest.read_bytes(), b"previous file")
            self.assertEqual(set(folder.iterdir()), {source, dest})
