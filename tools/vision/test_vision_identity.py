#!/usr/bin/env python3
"""Unit tests for the vision sidecar's identity (tools/vision/vision_encoder.py), which the engine's
prepared-image cache (patch 0111, VISION_PREPARED_CACHE_MIB) keys on.

Plain host Python: the encoder is loaded with the torch/PIL stubs of test_vision_cache.py.
"""

import json
import struct
import sys
import tempfile
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # run from anywhere: test_vision_cache sits beside it
from test_vision_cache import ENCODER_PATH, _load_encoder  # noqa: E402


class _Socket:
    """One connection: the framed requests to read, and everything the handler sends back."""

    def __init__(self, *requests):
        self._in = b"".join(struct.pack("<I", len(r)) + r for r in (json.dumps(q).encode() for q in requests))
        self.out = b""

    def recv(self, n):
        chunk, self._in = self._in[:n], self._in[n:]
        return chunk

    def sendall(self, data):
        self.out += data

    @staticmethod
    def framed(out):
        """The first reply's header bytes."""
        (n,) = struct.unpack("<I", out[:4])
        return out[4:4 + n]

    def replies(self):
        out, replies = self.out, []
        while out:
            (n,) = struct.unpack("<I", out[:4])
            hdr = json.loads(out[4:4 + n])
            (blob,) = struct.unpack("<Q", out[4 + n:12 + n])
            replies.append((hdr, blob))
            out = out[12 + n + blob:]
        return replies


def _ask_raw(mod, *requests):
    sock = _Socket(*requests)
    handler = mod.H.__new__(mod.H)
    handler.request = sock
    handler.handle()
    return sock.out


def _ask(mod, *requests):
    sock = _Socket()
    sock.out = _ask_raw(mod, *requests)
    return sock.replies()


class VisionIdentityTests(unittest.TestCase):
    def setUp(self):
        self.model = Path(tempfile.mkdtemp())
        (self.model / "config.json").write_text('{"hidden_size": 5120}')
        (self.model / "model.safetensors.index.json").write_text('{"weight_map": {}}')

    def load(self, *extra):
        return _load_encoder(["--model", str(self.model), *extra])

    def test_identity_reply_without_a_lock_or_the_idle_timer(self):
        mod = self.load()
        last = mod._last
        with mod._lock, mod._video_lock:  # an encode in progress must not delay it
            done = []
            t = threading.Thread(target=lambda: done.append(_ask(mod, {"identity": True}, {"ping": True})))
            t.start()
            t.join(5)
        self.assertTrue(done, "the identity request waited for a lock")
        (ident, blob), (pong, _) = done[0]
        self.assertEqual(ident, {"ok": True, "identity": mod._IDENTITY})
        # the exact bytes the engine parses (vision_sidecar.zig), within its 256-byte header cap
        wire = b'{"ok": true, "identity": "' + mod._IDENTITY.encode() + b'"}'
        self.assertEqual(_Socket.framed(_ask_raw(mod, {"identity": True})), wire)
        self.assertLessEqual(len(wire), 256)
        self.assertEqual(blob, 0)
        self.assertRegex(mod._IDENTITY, r"^[0-9a-f]{64}$")
        self.assertEqual(pong, {"ok": True})
        self.assertEqual(mod._last, last)

    def test_each_start_is_a_new_identity(self):
        self.assertNotEqual(self.load()._IDENTITY, self.load()._IDENTITY)

    def test_code_checkpoint_and_arguments_are_part_of_it(self):
        mod = self.load()
        before = mod._identity(0)
        self.assertEqual(before, mod._identity(0))
        (self.model / "model.safetensors.index.json").write_text('{"weight_map": {"vision.x": "b.safetensors"}}')
        after_index = mod._identity(0)
        self.assertNotEqual(after_index, before)
        (self.model / "config.json").unlink()
        self.assertNotEqual(mod._identity(0), after_index)  # a missing file is a different identity, not an error
        mod.ip.__file__ = str(self.model / "image_processor.py")
        Path(mod.ip.__file__).write_text("# one\n")
        one = mod._identity(0)
        Path(mod.ip.__file__).write_text("# two\n")
        self.assertNotEqual(mod._identity(0), one)
        mod.a.max_rows = 1
        self.assertNotEqual(mod._identity(0), mod._identity(1))

    def test_idle_unload_and_the_reload_after_it_change_it(self):
        mod = self.load("--idle-unload-s", "1")
        first = mod._IDENTITY
        mod._model = object()
        mod._last = 0
        self.assertTrue(mod.maybe_unload_idle())
        self.assertIsNone(mod._model)
        unloaded = mod._IDENTITY
        self.assertNotEqual(unloaded, first)
        self.assertEqual(_ask(mod, {"identity": True})[0][0]["identity"], unloaded)
        self.assertFalse(mod.maybe_unload_idle())  # nothing loaded: nothing changes
        self.assertEqual(mod._IDENTITY, unloaded)


if __name__ == "__main__":
    unittest.main()
