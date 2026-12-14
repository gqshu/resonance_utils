"""Samples: what a prompt sounds like, so a seed is judged by ear, not by reading it.

    ss seed <type> render [ID...] [--takes 3] [--seconds 30]

Each prompt record (candidate or seed) gets `takes` short Stable Audio 3 renders of its current
prompt, with the type's SA3 tag slate appended (seed/prompt.py). Take k uses seed k, so a sample is
reproducible. Clips are rendered TRIM_S longer at both ends and trimmed (SA3 fades in and out),
levelled to the same loudness so they compare fairly, and stored as AAC under
files/samples/<stem>_<prompt hash>_s<k>.m4a (git-ignored with the rest of files/).

The record keeps a `samples` list: {file, seed, prompt_hash, model, seconds, metrics, at}; the
portal flags a take whose metrics say it will sound empty (measure()). Editing the
prompt changes its hash, so the next render makes new samples and the old ones stay listed as
belonging to an earlier prompt. Feedback on one sample is stored under `<record id>#<file stem>`.
"""

import hashlib
import os
import shutil
import subprocess
import tempfile
import threading

from .profiles import PROFILES
from .prompt import sa3_prompt
from .store import now

TRIM_S = 3.0
DIT, STEPS = "medium", 8
_GPU = threading.Lock()            # one SA3 process at a time (each takes ~4 GB)


def settings(type_id):
    """(cfg, negative) of a type's samples (profile `cfg`, `negative`; the negative only counts at cfg > 1)."""
    p = PROFILES[type_id]
    cfg = float(p.get("cfg", 1.0))
    return cfg, (p.get("negative") if cfg != 1.0 else None)


def prompt_hash(type_id, prompt):
    """Changes with anything that changes the audio: the prompt, its slate, cfg and negative."""
    cfg, neg = settings(type_id)
    key = sa3_prompt(type_id, prompt) + (f"|cfg{cfg:g}|{neg}" if cfg != 1.0 else "")
    return hashlib.sha1(key.encode()).hexdigest()[:8]


def measure(x, fs):
    """What a listener notices first, per take: seconds more than 15 dB under the median level
    (heard as silence), the level range in dB, and the share of energy under 150 Hz (inaudible
    on small speakers)."""
    import numpy as np
    m = x.mean(1)
    n = len(m) // fs
    if n < 2:
        return {}
    r = 20 * np.log10(np.sqrt((m[:n * fs].reshape(n, fs) ** 2).mean(1)) + 1e-9)
    r -= np.median(r)
    sp = np.abs(np.fft.rfft(m)) ** 2
    f = np.fft.rfftfreq(len(m), 1 / fs)
    return dict(quiet_s=int((r < -15).sum()), range_db=round(float(r.max() - r.min()), 1),
                low_share=round(float(sp[f < 150].sum() / (sp.sum() + 1e-12)), 2))


def sample_id(rec_id, sample):
    return f"{rec_id}#{os.path.splitext(os.path.basename(sample['file']))[0]}"


def current(rec):
    """The samples of the record's current prompt."""
    if not rec.get("prompt"):
        return []
    h = prompt_hash(rec["type"], rec["prompt"])
    return [s for s in rec.get("samples", []) if s.get("prompt_hash") == h]


def _encode(x, out):
    """x (n, 2) at 48 kHz → out (.m4a AAC with afconvert on macOS, else .wav)."""
    from ..core.audio_io import write_wav24
    if out.endswith(".wav") or not shutil.which("afconvert"):
        out = os.path.splitext(out)[0] + ".wav"
        write_wav24(out, x)
        return out
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "x.wav")
        write_wav24(wav, x)
        subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "160000", wav, out + ".part"],
                       check=True, capture_output=True)
    os.replace(out + ".part", out)
    return out


def render(store, item_id, takes=3, seconds=30.0, gen=None, log=print):
    """Renders the missing samples of one prompt record's current prompt; returns the record.
    `gen(prompt, out_wav, seconds, seed)` defaults to core.sa3.generate (tests pass a fake)."""
    from ..core import sa3
    from ..core.audio_io import FS, normalise, read_wav
    rec, _ = store.find(item_id)
    if rec is None:
        raise SystemExit(f"no seed or candidate {item_id!r} for {store.type}")
    if not rec.get("prompt"):
        raise SystemExit(f"{item_id} has no prompt to render")
    text = sa3_prompt(store.type, rec["prompt"])
    h = prompt_hash(store.type, rec["prompt"])
    have = {s["seed"] for s in current(rec)}
    stem = item_id.split(".", 1)[1].replace(".", "_")
    cfg, neg = settings(store.type)
    gen = gen or (lambda p, out, secs, seed: sa3.generate(p, out, secs, seed, DIT, STEPS, cfg, neg, log=log))
    os.makedirs(os.path.join(store.files, "samples"), exist_ok=True)
    made = []
    for k in range(1, takes + 1):
        if k in have:
            continue
        log(f"  {item_id}: take {k}/{takes}")
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, "raw.wav")
            with _GPU:
                gen(text, raw, seconds + 2 * TRIM_S, k)
            x = read_wav(raw)
        t = int(TRIM_S * FS)
        x = x[t:len(x) - t] if len(x) > 2 * t + FS else x
        metrics = measure(x, FS)
        x = normalise(x)
        out = _encode(x, os.path.join(store.files, "samples", f"{stem}_{h}_s{k}.m4a"))
        made.append(dict(file=os.path.relpath(out, store.files), seed=k, prompt_hash=h,
                         model=sa3.model_tag(DIT, STEPS, cfg), seconds=round(len(x) / FS, 1), metrics=metrics, at=now()))
    if made:
        rec = store.add_samples(item_id, made)
    return rec


def pending(store, include_seeds=True):
    """The prompt records that lack samples of their current prompt: new candidates and active seeds."""
    recs = [c for c in store.candidates() if c["status"] == "new"]
    if include_seeds:
        recs += [s for s in store.seeds() if s["status"] == "active"]
    return [r for r in recs if r.get("prompt") and not current(r)]
