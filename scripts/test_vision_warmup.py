"""Offline startup tests. No checkpoint, PyTorch, socket, Docker or SSH required."""
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


class VisionStartupTest(unittest.TestCase):
    def setUp(self):
        torch = MagicMock()
        torch.inference_mode.return_value = lambda fn: fn
        modules = {"torch": torch, "torch.nn": torch.nn, "torch.nn.functional": torch.nn.functional,
                   "PIL": MagicMock(), "vision": MagicMock(__file__="vision.py"),
                   "image_processor": MagicMock(__file__="image_processor.py")}
        spec = importlib.util.spec_from_file_location("encoder", ROOT / "tools/vision/vision_encoder.py")
        enc = self.enc = importlib.util.module_from_spec(spec)
        argv = ["encoder", "--model", str(ROOT / "tools/vision")]
        with patch.dict(sys.modules, modules), patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()):
            spec.loader.exec_module(enc)
        events = self.events = []
        enc.log = MagicMock()
        enc.load = lambda: events.append("load")
        enc.Image.new.return_value.save.side_effect = lambda buf, **kw: buf.write(b"png")
        enc.measure = MagicMock(return_value=("patches", "types", "grid"))
        span = MagicMock()
        span.shape = (206, 5120)
        span.view.return_value.cpu.return_value.numpy.return_value.tobytes.side_effect = lambda: events.append("copy")

        def encode(*args):
            self.assertIsNot(threading.current_thread(), threading.main_thread())
            events.append("encode")
            return span, "grid"

        enc.encode = MagicMock(side_effect=encode)
        torch.cuda.synchronize.side_effect = lambda: events.append("sync")
        enc.gc = MagicMock()
        enc.gc.collect.side_effect = lambda: events.append("collect")
        torch.cuda.empty_cache.side_effect = lambda: events.append("empty")
        enc.S = MagicMock(side_effect=lambda *args: events.append("bind") or MagicMock())

    def start(self, **env):
        with patch.dict(os.environ, env, clear=True):
            self.enc.main()

    def test_default_and_disabled_only_load_weights(self):
        for env in ({}, {"VISION_WARMUP": "0"}):
            self.events.clear()
            self.start(VISION_PRELOAD="1", **env)
            self.assertEqual(self.events, ["load", "bind"])
        self.enc.Image.new.assert_not_called()

    def test_no_preload_stays_lazy(self):
        self.start(VISION_WARMUP="1")
        self.assertEqual(self.events, ["bind"])

    def test_one_local_image_and_cleanup_before_bind(self):
        self.start(VISION_PRELOAD="1", VISION_WARMUP="1")
        self.assertEqual(self.events, ["load", "encode", "sync", "copy", "collect", "empty", "bind"])
        self.enc.Image.new.assert_called_once_with("RGB", (640, 480))
        self.enc.measure.assert_called_once_with(b"png")
        self.enc.encode.assert_called_once_with("patches", "types", "grid")

    def test_failed_warmup_never_listens(self):
        self.enc.encode.side_effect = RuntimeError("encoder failed")
        with self.assertRaisesRegex(RuntimeError, "encoder failed"):
            self.start(VISION_PRELOAD="1", VISION_WARMUP="1")
        self.enc.S.assert_not_called()


class VisionLaunchTest(unittest.TestCase):
    def launch(self, **settings):
        # Exercise the launcher's validation and sidecar block with an isolated config.
        source = (ROOT / "start.sh").read_text()
        checks = source[source.index("DRY=0"):source.index("\nnccl_extra_collect")]
        launch = source[source.index('if [[ "${VISION:-1}"', source.index('step 3 "')):source.index('ATTIC_VOL_R1=""')]
        fakes = """
VISION_BIND=local
worker_host() { echo worker; }
ss() { echo LISTEN; }
tar() { :; }
docker() { if [[ $1 == run ]]; then echo "head $*" >&2; fi; }
worker() { if [[ $2 == "docker run "* ]]; then echo "worker $2" >&2; fi; }
"""
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "scripts").mkdir()
            shutil.copy(ROOT / "scripts/config.sh", Path(d) / "scripts")
            env = dict(PATH=os.environ["PATH"], HOME=d, IMAGE="test", **settings)
            return subprocess.run(["bash", "-euc", "source scripts/config.sh\n" + checks + fakes + launch],
                                  cwd=d, env=env, text=True, capture_output=True)

    def test_both_placements(self):
        for worker, location in (("0", "head"), ("1", "worker")):
            for env in ({}, {"VISION_WARMUP": "0"}, {"VISION_WARMUP": "1"}):
                with self.subTest(worker=worker, env=env):
                    result = self.launch(VISION_ON_WORKER=worker, **env)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertTrue(result.stderr.startswith(location + " "), result.stderr)
                    self.assertIn("-e VISION_PRELOAD=1", result.stderr)
                    self.assertEqual("-e VISION_WARMUP=1" in result.stderr, env.get("VISION_WARMUP") == "1")
                    dry = self.launch(VISION_ON_WORKER=worker, DRY_RUN="1", **env)
                    self.assertEqual(dry.returncode, 0, dry.stderr)
                    self.assertIn("warmup=" + env.get("VISION_WARMUP", "0"), dry.stdout)
                    self.assertEqual(dry.stderr, "")

    def test_invalid_setting_and_vision_off(self):
        bad = self.launch(VISION_WARMUP="yes")
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("VISION_WARMUP must be 0 or 1", bad.stderr)
        off = self.launch(VISION="0", VISION_WARMUP="1")
        self.assertEqual(off.returncode, 0)
        self.assertEqual(off.stderr, "")


if __name__ == "__main__":
    unittest.main()
