"""Atomic, transparent persistence for large runtime state files.

Large JSON states are stored as ordered byte chunks plus a small manifest.
load_state() reassembles and validates the original JSON transparently.
"""
import hashlib
import json
import os
import zlib
from pathlib import Path

MAX_STATE_FILE_BYTES = 70 * 1024 * 1024
LEGACY_CHUNK_MARKER = "aicrypto_chunked_json_v1"
CHUNK_MARKER = "aicrypto_chunked_json_v2"


def _default_state(initial_equity):
    return {"equity": initial_equity, "signals": [], "closed_samples": [],
            "features": [], "patterns": [], "stats": {"cycles": 0}}


def _chunk_path(path, index, generation):
    return path.with_name(f"{path.name}.{generation}.part{index:04d}")


def _read_state_bytes(path):
    raw = path.read_bytes()
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return raw

    storage_format = manifest.get("__storage_format__") if isinstance(manifest, dict) else None
    if storage_format not in (LEGACY_CHUNK_MARKER, CHUNK_MARKER):
        return raw

    parts = manifest.get("parts")
    if not isinstance(parts, list) or not parts or not all(
        isinstance(name, str) and name == Path(name).name for name in parts
    ):
        raise ValueError("Invalid chunked runtime state manifest")

    chunks = []
    for name in parts:
        chunk_path = path.parent / name
        if not chunk_path.is_file():
            raise FileNotFoundError(f"Runtime state chunk is missing: {name}")
        chunks.append(chunk_path.read_bytes())
    combined = b"".join(chunks)
    if len(combined) != int(manifest.get("size_bytes", -1)):
        raise ValueError("Runtime state chunks have an unexpected total size")
    digest = hashlib.sha256(combined).hexdigest()
    if digest != manifest.get("sha256"):
        raise ValueError("Runtime state chunk checksum mismatch")

    # Version 1 stored raw JSON chunks. Version 2 stores independently
    # checksummed compressed bytes (or raw bytes when compression is not useful).
    if storage_format == LEGACY_CHUNK_MARKER:
        return combined
    compression = manifest.get("compression", "none")
    if compression == "zlib":
        try:
            payload = zlib.decompress(combined)
        except zlib.error as exc:
            raise ValueError("Runtime state decompression failed") from exc
    elif compression == "none":
        payload = combined
    else:
        raise ValueError("Unsupported runtime state compression")
    if len(payload) != int(manifest.get("payload_size_bytes", -1)):
        raise ValueError("Runtime state payload has an unexpected size")
    if hashlib.sha256(payload).hexdigest() != manifest.get("payload_sha256"):
        raise ValueError("Runtime state payload checksum mismatch")
    return payload


def load_state(path, initial_equity=1000.):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not p.exists():
        return _default_state(initial_equity)
    try:
        return json.loads(_read_state_bytes(p).decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        # Never silently replace a valid chunk manifest when one of its parts
        # is unavailable; _read_state_bytes raises ValueError/FileNotFoundError
        # for that case and the scanner must stop rather than lose history.
        try:
            p.replace(p.with_suffix(".corrupt.json"))
        except OSError:
            pass
        return _default_state(initial_equity)


def save_state(path, state):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    old_parts = list(p.parent.glob(f"{p.name}.*.part[0-9][0-9][0-9][0-9]"))

    if len(payload) < MAX_STATE_FILE_BYTES:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_bytes(payload)
        os.replace(tmp, p)
        for part in old_parts:
            part.unlink(missing_ok=True)
        return

    compressed = zlib.compress(payload, level=6)
    if len(compressed) < len(payload):
        stored_payload = compressed
        compression = "zlib"
    else:
        stored_payload = payload
        compression = "none"

    generation = hashlib.sha256(stored_payload).hexdigest()[:16]
    part_names = []
    new_parts = []
    for index, start in enumerate(range(0, len(stored_payload), MAX_STATE_FILE_BYTES), 1):
        part = _chunk_path(p, index, generation)
        tmp_part = part.with_suffix(part.suffix + ".tmp")
        tmp_part.write_bytes(stored_payload[start:start + MAX_STATE_FILE_BYTES])
        os.replace(tmp_part, part)
        part_names.append(part.name)
        new_parts.append(part)

    manifest = {
        "__storage_format__": CHUNK_MARKER,
        "size_bytes": len(stored_payload),
        "sha256": hashlib.sha256(stored_payload).hexdigest(),
        "payload_size_bytes": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "compression": compression,
        "parts": part_names,
    }
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(manifest, separators=(",", ":")), encoding="utf-8")
    # Publish the manifest only after every chunk is safely in place.
    os.replace(tmp, p)
    for part in old_parts:
        if part not in new_parts:
            part.unlink(missing_ok=True)
