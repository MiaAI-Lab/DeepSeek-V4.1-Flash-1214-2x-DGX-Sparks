"""Check opt-in text scheduling without contacting either node."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class PrefillPieces(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        scripts = self.root / "scripts"
        scripts.mkdir()
        source = Path(__file__).resolve().parent
        for name in ("config.sh", "nodes.sh", "memavail.sh", "prepare.sh", "generate_assets.sh"):
            shutil.copyfile(source / name, scripts / name)
        shutil.copyfile(source.parent / "start.sh", self.root / "start.sh")

    def run_bash(self, command, **settings):
        env = dict(PATH=os.environ["PATH"], HOME=str(self.root), IMAGE="test-image", **settings)
        return subprocess.run(["bash", "-euc", command], env=env, cwd=self.root,
                              capture_output=True, text=True, timeout=5)

    def settings(self, **settings):
        result = self.run_bash("""
            source scripts/config.sh
            source scripts/nodes.sh
            image_ident() { echo test-image; }
            prepared_state
            dsv41_engine_env opts
            printf '%s\\n' "${opts[@]}"
        """, **settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        marker, *values = result.stdout.splitlines()
        return marker, values

    def test_defaults_keep_native_vision_and_whole_prompts(self):
        marker, flags = self.settings()
        self.assertEqual((marker, flags), self.settings(PREFILL_PIECES="0"))
        self.assertNotIn("prefill_pieces=", marker)
        self.assertIn("TF_DSV41_IMAGES=native", flags)
        self.assertIn("TF_DSV41_BIAS_VL=1", flags)
        self.assertFalse(any(f.startswith("TF_DSV41_PREFILL_PIECES=") for f in flags))

    def test_both_ranks_and_the_asset_planner_use_the_same_text_settings(self):
        marker, flags = self.settings(VISION="0", IMAGES_MODE="0", PREFILL_PIECES="1")
        self.assertIn("prefill_pieces=1", marker)
        self.assertNotEqual(marker, self.settings(VISION="0", IMAGES_MODE="0")[0])
        for opt in ("IMAGES=0", "BIAS_VL=0", "OWN_PREFILL=1", "PREFILL_PIECES=1"):
            self.assertEqual(flags.count("TF_DSV41_" + opt), 1)
        self.assertFalse(any(f.startswith("TF_DSV41_VISION_") for f in flags))
        self.assertEqual(len(flags), len({f.split("=", 1)[0] for f in flags}))

    def test_explicit_environment_wins_over_local(self):
        local = self.root / "scripts" / "local.sh"
        local.write_text("PREFILL_PIECES=1\nVISION=0\nIMAGES_MODE=0\n")
        self.assertIn("TF_DSV41_PREFILL_PIECES=1", self.settings()[1])
        marker, flags = self.settings(PREFILL_PIECES="0", VISION="1", IMAGES_MODE="native")
        self.assertNotIn("prefill_pieces=", marker)
        self.assertIn("TF_DSV41_IMAGES=native", flags)

    def test_reject_incompatible_settings_before_preparation_or_restart(self):
        cases = [
            (dict(PREFILL_PIECES="1"), "VISION=0 and IMAGES_MODE=0"),
            (dict(PREFILL_PIECES="1", VISION="0"), "VISION=0 and IMAGES_MODE=0"),
            (dict(PREFILL_PIECES="1", IMAGES_MODE="0"), "VISION=0 and IMAGES_MODE=0"),
            (dict(PREFILL_PIECES="1", VISION="0", IMAGES_MODE="0", OWN_PREFILL="0"), "OWN_PREFILL=1"),
            (dict(PREFILL_PIECES="true"), "must be 0 or 1"),
        ]
        for command in ("bash start.sh restart", "bash scripts/prepare.sh", "bash scripts/generate_assets.sh",
                        "source scripts/config.sh && dsv41_engine_env opts"):
            for env, message in cases:
                with self.subTest(command=command, settings=env):
                    result = self.run_bash(command, **env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(message, result.stderr)


if __name__ == "__main__":
    unittest.main()
