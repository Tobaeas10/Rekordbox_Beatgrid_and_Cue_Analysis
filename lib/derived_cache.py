"""Short-lived on-disk cache of expensive per-track intermediates (decoded audio, 1 ms band envelopes) shared by the steps of ONE launcher run (wip30).
Grid, genre and cue step run in different worker processes but decode and filter the same file again and again; with the cache the second and third step read
a .npz/.npy file instead (tens of ms instead of 0.3-1.5 s per item). The cache is OFF unless the launcher switched it on (environment RB_DERIVED_CACHE=1, inherited
by the worker processes), keys include file path, size and modification time (a changed file is never served stale), the total size is capped (oldest files
go first) and the launcher deletes the whole folder when it ends. Every failure falls back to computing the value (the cache can never break a run)."""

import hashlib
import os
import time
from pathlib import Path

import numpy as np

from lib import paths

ENV_FLAG = "RB_DERIVED_CACHE"
DIRECTORY = paths.CACHE / "derived"
MAX_BYTES = 2 * 1024**3


def enabled():
    return os.environ.get(ENV_FLAG) == "1"


def enable():
    os.environ[ENV_FLAG] = "1"


def disable_and_clear():
    os.environ.pop(ENV_FLAG, None)
    clear()


def key(path, *parts):
    """Stable file name stem for (file identity, parts) or None when the file cannot be stat'ed."""
    try:
        status = os.stat(path)
    except OSError:
        return None
    text = "|".join([str(Path(path)), str(status.st_size), str(status.st_mtime_ns)] + [str(part) for part in parts])
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()[:24]


def load(name):
    """dict of arrays (npz) or None."""
    if not enabled():
        return None
    try:
        with np.load(DIRECTORY / (name + ".npz"), allow_pickle=False) as archive:
            return {field: archive[field] for field in archive.files}
    except Exception:
        return None


def save(name, **arrays):
    if not enabled():
        return
    try:
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        temporary = DIRECTORY / f"{name}.{os.getpid()}.tmp"
        with open(temporary, "wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, DIRECTORY / (name + ".npz"))
        prune()
    except Exception:
        pass


def prune(max_bytes=MAX_BYTES):
    """Delete the oldest files until the folder is below max_bytes."""
    try:
        files = sorted(((f.stat().st_mtime, f.stat().st_size, f) for f in DIRECTORY.glob("*.npz")), key=lambda item: item[0])
        total = sum(size for _, size, _ in files)
        for _, size, file in files:
            if total <= max_bytes:
                break
            file.unlink(missing_ok=True)
            total -= size
    except Exception:
        pass


def clear():
    try:
        for file in list(DIRECTORY.glob("*.npz")) + list(DIRECTORY.glob("*.tmp")):
            file.unlink(missing_ok=True)
    except Exception:
        pass
