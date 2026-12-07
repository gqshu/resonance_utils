"""Helpers shared by every deploy: timestamps and file hashes. Packs themselves are written by
`resonance_utils.pack.writer`."""

import datetime
import hashlib


def now_utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
