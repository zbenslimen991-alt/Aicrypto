import hashlib
import json
import random
import string
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from aicrypto.state import load_state, save_state


class StateChunkTests(unittest.TestCase):
    def test_large_state_is_split_below_limit_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            rng = random.Random(17)
            state = {"signals": [{"payload": "".join(
                         rng.choice(string.ascii_letters + string.digits) for _ in range(200)
                     )} for _ in range(20)],
                     "closed_samples": [{"x": [0.1, 0.2]} for _ in range(10)]}
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 512):
                save_state(path, state)
                manifest = json.loads(path.read_text(encoding="utf-8"))
                parts = [path.parent / name for name in manifest["parts"]]
                self.assertGreater(len(parts), 1)
                self.assertTrue(all(part.stat().st_size <= 512 for part in parts))
                self.assertEqual(load_state(path), state)

    def test_large_state_uses_verified_compression_and_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            state = {"payload": ("market-history-" * 10000)}
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 512):
                save_state(path, state)
                manifest = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(manifest["__storage_format__"], "aicrypto_chunked_json_v2")
                self.assertIn(manifest["compression"], ("zlib", "none"))
                self.assertEqual(load_state(path), state)

    def test_legacy_v1_chunk_manifest_remains_readable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            payload = b'{"legacy":true}'
            part_name = "runtime.json.legacy.part0001"
            (path.parent / part_name).write_bytes(payload)
            manifest = {
                "__storage_format__": "aicrypto_chunked_json_v1",
                "size_bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "parts": [part_name],
            }
            path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertEqual(load_state(path), {"legacy": True})

    def test_rewrite_removes_obsolete_chunks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "runtime.json"
            with patch("aicrypto.state.MAX_STATE_FILE_BYTES", 64):
                save_state(path, {"payload": "a" * 500})
                old_parts = set(path.parent.glob("runtime.json.*.part[0-9][0-9][0-9][0-9]"))
                self.assertTrue(old_parts)
                save_state(path, {"small": True})
                self.assertEqual(load_state(path), {"small": True})
                self.assertFalse(list(path.parent.glob("runtime.json.*.part[0-9][0-9][0-9][0-9]")))


if __name__ == "__main__":
    unittest.main()
