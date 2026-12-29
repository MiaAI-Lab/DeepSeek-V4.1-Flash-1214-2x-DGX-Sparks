"""Offline exit status checks for the prompt reuse probe."""
import contextlib
import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
with patch.dict(os.environ, {"API_KEY": "", "API_KEY_FILE": os.devnull}):
    import prompt_reuse


class PromptReuseTests(unittest.TestCase):
    def probe(self, warm, *, cold=0, require=True):
        # The sub-task before each follow-up has its own counter.
        counters = [cold]
        for value in warm:
            counters.extend([0, value])
        replies = [({"content": "ok"}, 100, count, 0.1) for count in counters]
        args = ["prompt_reuse.py", "10"] + (["--require-counter"] if require else [])
        with patch.object(sys, "argv", args), patch.object(prompt_reuse, "chat", side_effect=replies):
            with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as result:
                prompt_reuse.main()
        return result.exception.code, out.getvalue()

    def test_cold_and_subtask_counters_cannot_establish_reuse(self):
        for warm in [(None, None, None), (90, None, 100)]:
            with self.subTest(warm=warm):
                self.assertEqual(self.probe(warm)[0], 2)
                code, output = self.probe(warm, require=False)
                self.assertEqual(code, 0)
                self.assertIn("NO COUNTER", output)
                self.assertNotIn("prompt_reuse: OK", output)

    def test_complete_warm_measurements_do_not_need_a_cold_counter(self):
        self.assertEqual(self.probe([90, 91, 100], cold=None)[0], 0)

    def test_measured_failure_takes_precedence_over_missing_data(self):
        for require in (True, False):
            self.assertEqual(self.probe([None, 89, 100], require=require)[0], 1)
