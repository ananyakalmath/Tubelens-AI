"""
Checksum-based directory integrity verification.

Used to prove, not just assume, that a directory tree was not modified by
some operation — fingerprint it before, fingerprint it after, and compare.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DirectoryFingerprint:
    file_count: int
    combined_md5: str   # a single hash summarizing every file's own md5 + relative path

    def matches(self, other: "DirectoryFingerprint") -> bool:
        return self.file_count == other.file_count and self.combined_md5 == other.combined_md5


def _file_md5(path: Path, chunk_size: int = 1 << 16) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint_directory(root: Path) -> DirectoryFingerprint:
    """Recursively fingerprint every file under `root`.

    The combined hash is order-independent (built from a sorted list of
    "relative_path:file_md5" entries), so it only depends on the actual
    file contents and their relative paths — not on filesystem iteration
    order or the time the fingerprint was taken.
    """
    entries = []
    file_count = 0
    for path in root.rglob("*"):
        if path.is_file():
            file_count += 1
            rel = str(path.relative_to(root))
            entries.append(f"{rel}:{_file_md5(path)}")
    entries.sort()
    combined = hashlib.md5("\n".join(entries).encode("utf-8")).hexdigest()
    return DirectoryFingerprint(file_count=file_count, combined_md5=combined)
