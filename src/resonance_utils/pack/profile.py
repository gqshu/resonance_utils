"""Encoding and the app's track profile, for pack tracks.

Ported from the app's `tools/prepare_soundscapes.py`, which this replaces. The profile mirrors the app's
`TrackProfile.analyze` / `fromEnvelopes` (Kotlin) and is measured on the *encoded* file, so the app never
has to decode a track to analyse it:

    body_db      median short-term RMS of the body (three 3 s spots at 30/50/70 %), dBFS
    body_dba     the same, A-weighted: what the app level-matches on
    start/end    the span between the track's own fade-in and fade-out, in frames

Needs macOS: `afconvert` / `afinfo` encode and decode AAC.
"""

import os
import struct
import subprocess
import tempfile

import numpy as np

RATE = 44_100
WINDOW = RATE // 4          # 250 ms envelope windows
SMOOTH = 8                  # judge edges on a 2 s average
FADE_THRESHOLD_DB = 3.0
MAX_TRIM_S = 25
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac", ".aif", ".aiff"}


def decode(path, tmp):
    """int16 samples shaped (frames, channels) at 44.1 kHz, keeping the source channel count."""
    info = subprocess.run(["afinfo", path], capture_output=True, text=True).stdout
    channels = 1 if "1 ch" in info else 2
    wav = os.path.join(tmp, "decoded.wav")
    subprocess.run(["afconvert", "-f", "WAVE", "-d", f"LEI16@{RATE}", "-c", str(channels), path, wav],
                   check=True, capture_output=True)
    data = open(wav, "rb").read()
    i = 12
    while i < len(data):
        chunk, size = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        if chunk == b"data":
            usable = size - size % (2 * channels)
            return np.frombuffer(data[i + 8:i + 8 + usable], dtype="<i2").reshape(-1, channels)
        i += 8 + size + (size & 1)
    raise RuntimeError(f"no audio data decoded from {path}")


def encode_m4a(src, dst, kbps=96):
    """AAC .m4a at 44.1 kHz; a mono source stays mono at two thirds of the bitrate."""
    info = subprocess.run(["afinfo", src], capture_output=True, text=True).stdout
    bitrate = kbps * 1000 if "1 ch" not in info else kbps * 1000 * 2 // 3
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    subprocess.run(["afconvert", "-f", "m4af", "-d", f"aac@{RATE}", "-b", str(bitrate), "-q", "127", "-s", "0",
                    src, dst], check=True, capture_output=True)
    return dst


def _full_level_after(edge_db, floor):
    """Windows to skip until the next 2 s average is at full level (len(edge) if it never is)."""
    if len(edge_db) == 0:
        return 0
    k = min(SMOOTH, len(edge_db))
    power = 10 ** (edge_db / 10)
    smooth = 10 * np.log10(np.convolve(power, np.ones(k) / k, mode="valid") + 1e-18)
    hits = np.nonzero(smooth >= floor)[0]
    return int(hits[0]) if len(hits) else len(edge_db)


def _a_weight(f):
    """IEC 61672 A-weighting as linear amplitude gain (1 at 1 kHz)."""
    f2 = np.asarray(f, np.float64) ** 2
    ra = 12194.0 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194.0 ** 2))
    return ra * 10 ** (2.0 / 20)


_A = _a_weight(np.fft.rfftfreq(WINDOW, 1 / RATE)) ** 2


def _a_db(seg):
    """A-weighted RMS level of a window (both channels), dBFS(A)."""
    X = np.fft.rfft(seg, axis=0)
    power = (np.abs(X) ** 2 * _A[:len(X), None]).sum(axis=0)
    power[1:-1 if len(seg) % 2 == 0 else None] *= 2           # one-sided spectrum
    return 10 * np.log10(power.sum() / (len(seg) ** 2 * seg.shape[1]) + 1e-18)


def profile_samples(samples):
    """Profile of float samples (frames, channels) in -1..1 at 44.1 kHz."""
    if samples.shape[1] == 1:
        samples = np.repeat(samples, 2, axis=1)  # the app plays mono as dual-mono
    frames = len(samples)

    def env(from_frame, windows, level=lambda seg: 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)):
        out = []
        for w in range(windows):
            seg = samples[from_frame + w * WINDOW:from_frame + (w + 1) * WINDOW]
            if len(seg) < WINDOW // 2:
                break
            out.append(level(seg))
        return np.array(out)

    edge = int(min(MAX_TRIM_S * RATE, frames // 4) // WINDOW)
    head = env(0, edge)
    body = np.concatenate([env(int(frames * p), 12) for p in (0.3, 0.5, 0.7)])
    tail = env(frames - edge * WINDOW, edge)
    ordered = np.sort(body if len(body) else np.concatenate([head, tail]))
    body_db = float(ordered[len(ordered) // 2])
    body_a = np.sort(np.concatenate([env(int(frames * p), 12, _a_db) for p in (0.3, 0.5, 0.7)]))
    body_dba = float(body_a[len(body_a) // 2]) if len(body_a) else body_db
    floor = body_db - FADE_THRESHOLD_DB
    start = min(_full_level_after(head, floor) * WINDOW, MAX_TRIM_S * RATE)
    end = max(frames - _full_level_after(tail[::-1], floor) * WINDOW, frames - MAX_TRIM_S * RATE)
    if end - start < frames // 2:
        start, end = 0, frames
    return dict(duration_frames=frames, body_db=round(body_db, 2), body_dba=round(body_dba, 2),
                start_frame=int(start), end_frame=int(end))


def profile(path):
    """The app's TrackProfile for an encoded file."""
    with tempfile.TemporaryDirectory() as tmp:
        return profile_samples(decode(path, tmp).astype(np.float64) / 32768)


def from_app_profile(p):
    """A `profiles.json` entry (the app's camelCase) in pack form."""
    return dict(duration_frames=p["durationFrames"], body_db=p["bodyDb"], body_dba=p.get("bodyDbA"),
                start_frame=p["startFrame"], end_frame=p["endFrame"])
