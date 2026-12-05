import importlib
import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import MagicMock, patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "gcp"
sys.path.insert(0, str(SCRIPTS))
MODULES = ("torch", "numpy", "sentence_transformers", "google.cloud", "google.api_core.exceptions")
with patch.dict(sys.modules, {name: MagicMock() for name in MODULES}):
    worker = importlib.import_module("profile_l4")


class ProfileTests(unittest.TestCase):
    def measure(self, early_exit, samples):
        def sampler(*args, stdout):
            stdout.write(samples)
            process = MagicMock()
            process.poll.return_value = early_exit
            return process

        with patch.object(worker.subprocess, "Popen", side_effect=sampler), patch.object(
            worker, "encode", return_value=[[1]]
        ):
            return worker.measure(None, ["text"], 1)

    def test_partial_samples_preserve_speed(self):
        result = self.measure(1, "90\n80\n")
        self.assertEqual(result["telemetry_status"], "incomplete")
        self.assertIsNone(result["mean_gpu_util_percent"])
        self.assertGreater(result["chunks_per_second"], 0)

    def test_empty_samples_preserve_memory(self):
        result = self.measure(1, "")
        self.assertEqual(result["telemetry_status"], "unavailable")
        self.assertIn("peak_torch_allocated_bytes", result)

    def test_full_measurement(self):
        result = self.measure(None, "80\n100\n")
        self.assertEqual(result["telemetry_status"], "complete")
        self.assertEqual(result["mean_gpu_util_percent"], 90)

    def test_resume_rejects_environment_change(self):
        blob = MagicMock()
        blob.download_as_bytes.return_value = b'{"image_uri":"a"}'
        self.assertTrue(worker.completed(blob, {"image_uri": "a"}))
        with self.assertRaises(ValueError):
            worker.completed(blob, {"image_uri": "b"})

    def test_config_uses_immutable_image(self):
        cmd = [sys.executable, str(SCRIPTS / "l4_profile_config.py"), "--input-sha256", "0" * 64,
               "--bucket", "bucket", "--run-id", "trial", "--budget-usd", "1",
               "--service-account", "runner", "--image"]
        self.assertNotEqual(subprocess.run(cmd + ["tag"], capture_output=True).returncode, 0)
        uri = "registry/image@sha256:" + "1" * 64
        task = json.loads(subprocess.check_output(cmd + [uri]))["taskGroups"][0]["taskSpec"]
        container = task["runnables"][0]["container"]
        self.assertEqual(container["imageUri"], uri)
        subprocess.run(["bash", "-n"], input=container["commands"][1], text=True, check=True)
