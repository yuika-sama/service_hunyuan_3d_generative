"""Chunking and streaming event helpers for Runpod Serverless."""

from __future__ import annotations

import base64
import hashlib
from typing import Any, Dict, Generator, List

from .config import CHUNK_SIZE_BYTES


def chunk_bytes(data: bytes, chunk_size: int = CHUNK_SIZE_BYTES) -> List[bytes]:
    """Split bytes into chunks of specified size."""
    return [data[i : i + chunk_size] for i in range(0, len(data), chunk_size)]


def stream_file_events(
    data: bytes,
    file_format: str = "glb",
    chunk_size: int = CHUNK_SIZE_BYTES,
) -> Generator[Dict[str, Any], None, None]:
    """Yield file_meta followed by base64-encoded file_chunk events."""
    fmt = file_format.lower()
    sha256_hash = hashlib.sha256(data).hexdigest()
    chunks = chunk_bytes(data, chunk_size)

    yield {
        "type": "file_meta",
        "name": f"model.{fmt}",
        "format": fmt,
        "size": len(data),
        "chunks": len(chunks),
        "sha256": sha256_hash,
    }

    for idx, chunk in enumerate(chunks):
        yield {
            "type": "file_chunk",
            "index": idx,
            "data": base64.b64encode(chunk).decode("utf-8"),
        }
