"""Keep memory low on small servers (Render's free plan has 512 MB)."""

from __future__ import annotations

import ctypes

try:
    _libc = ctypes.CDLL("libc.so.6")        # Linux (Render) only
except OSError:
    _libc = None


def release_memory() -> None:
    """Hand memory freed by OpenCV back to the system, so it doesn't pile up."""
    if _libc is not None:
        try:
            _libc.malloc_trim(0)
        except Exception:  # noqa: BLE001
            pass
