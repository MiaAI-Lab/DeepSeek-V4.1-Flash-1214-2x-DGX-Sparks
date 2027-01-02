"""Exercise PREFILL_FAST without contacting either node."""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_prefill_rows


class PrefillFast(unittest.TestCase):
    setUp = test_prefill_rows.PrefillRows.setUp
    run_bash = test_prefill_rows.PrefillRows.run_bash

    def env(self, **settings):
        result = self.run_bash("""
            source scripts/config.sh
            check_prefill_rows
            dsv41_engine_env opts
            printf '%s\\n' "${opts[@]}"
        """, **settings)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout.splitlines()

    def test_off_adds_nothing(self):
        stock = self.env()
        self.assertEqual(self.env(PREFILL_FAST="0"), stock)
        for name in ("PF_COMPACT", "PF_SPLIT", "PF_PAIR", "PF_SWAP", "ENGRAM_BULK"):
            self.assertFalse([v for v in stock if v.startswith("TF_DSV41_" + name + "=")])

    def test_on_only_adds(self):
        stock, fast = self.env(), self.env(PREFILL_FAST="1")
        self.assertEqual(set(stock) - set(fast), {"NCCL_BUFFSIZE=2097152"})
        self.assertEqual(len(set(fast) - set(stock)), 14)
        names = [v.split("=", 1)[0] for v in fast]
        self.assertEqual(len(names), len(set(names)))

    def test_level_two_adds_the_lossy_pair(self):
        one, two = self.env(PREFILL_FAST="1"), self.env(PREFILL_FAST="2")
        self.assertEqual(set(two) - set(one), {"TF_DSV41_PF_Y16=1", "TF_DSV41_PF_TOPP=0.85"})
        self.assertEqual(set(one) - set(two), set())

    def test_segments(self):
        fast = self.env(PREFILL_FAST="1")
        self.assertFalse([v for v in fast if v.startswith("TF_DSV41_PF_SEGMENTS=")])
        for count in ("2", "3", "4"):
            self.assertEqual(set(self.env(PREFILL_FAST="1", PF_SEGMENTS=count)) - set(fast), {"TF_DSV41_PF_SEGMENTS=" + count})
        for settings, message in (
            (dict(PREFILL_FAST="1", PF_SEGMENTS="5"), "PF_SEGMENTS must be 2, 3 or 4"),
            (dict(PF_SEGMENTS="4"), "PF_SEGMENTS=4 needs PREFILL_FAST=1 or 2"),
        ):
            result = self.run_bash("bash start.sh restart", **settings)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(message, result.stderr)

    def test_reject_before_restart(self):
        for name, value in (
            ("PF_4K", "1"), ("PF_TBO", "1"), ("PF_OVERLAP", "2"), ("PF_OVERLAP_SITE", "1"),
            ("PF_MOE_FP8", "1"), ("PF_ROUTER_TC", "1"), ("PF_ROUTER_SPLIT", "1"), ("PF_SEARCH_SPLIT", "1"),
            ("ENGRAM_WKV_FP8", "1"), ("ENGRAM_ASYNC", "1"), ("PREFETCH_LATE", "1"),
            ("GM_V2", "0"), ("GM_GU2", "1"),
        ):
            with self.subTest(name=name):
                result = self.run_bash("bash start.sh restart", PREFILL_FAST="1", **{name: value})
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("PREFILL_FAST=1 does not work with " + name + "=" + value, result.stderr)


if __name__ == "__main__":
    unittest.main()
