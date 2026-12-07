"""Variants of a seed track: change the melody's key; keep the pace, the voices and the form.

Dimension: the key (the minor key's root; the seed is pitch-shifted, formants preserved), plus the SA3
take for variety. Fixed by the seed, not varied here:
    pace           every variant keeps the seed's slow pace (checked below)
    voice gender   choose a male, female or duet seed: SA3 only changes voices at a sigma where it trembles
    voice level    the seed's: prompting quieter vs more present voices moved the 1-4 kHz vocal band by under
                   0.3 dB, in no consistent direction (6 Dec 2026, sigma 0.4-0.5)

Steps:
    1. pitch-shift to the target key (Rubber Band, formants preserved; GPL, offline only, never in the app)
    2. re-render with Stable Audio 3 audio-to-audio at sigma <= MAX_SIGMA (above it SA3 brings back its
       tremble and busier, faster-feeling harmony); the prompt names the key
    3. match the seed's level; score: key landed, pace (gate), closeness, tremble
    4. a take that fails the pace gate is re-rendered with the next SA3 seed, up to `retries` times

SA3 medium takes at most 380 s, so long seeds go in windows joined by equal-power crossfades, from one
global gain so the windows keep their relative level.
"""

import dataclasses
import hashlib
import json
import os
import subprocess

import numpy as np

from ..core import sa3

SR = 44100
WINDOW_S, XFADE_S = 300, 10
MAX_SIGMA = 0.5
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}
SPELL = {"C#": "Db", "D#": "Eb", "F#": "Gb", "G#": "Ab", "A#": "Bb"}   # how prompts name the key

VOICES = "slow wordless chanting voices"
STYLE = ("beautiful meditative new age music, {voices}, no lyrics, very slow and unhurried, {bpm:g} BPM, "
         "warm and peaceful, soothing melodic, {key} minor pentatonic, warm string pads, soft drones, long reverb, "
         "healing")
NEGATIVE = ("fast tempo, energetic, busy, driving rhythm, rushed, scary, horror, dissonant, mechanical, noise, "
            "distortion, lyrics, spoken word, drum kit, EDM, major key, upbeat")

# Pace gate, against the seed (same span): the pulse no more than 3 % faster than the seed's (read at the
# nearest of its half, own or double tempo; a weak pulse that reads slower is fine), and no busier:
# harmonic change and note onsets at most this much above the seed's.
PACE = dict(tempo_tol=0.03, chroma_change_max=1.25, onsets_max=1.15)


def pc(name):
    name = FLATS.get(name, name)
    if name not in NAMES:
        raise SystemExit(f"unknown key {name!r}")
    return NAMES.index(name)


def spell(name):
    n = FLATS.get(name, name)
    return SPELL.get(n, n)


def semitones(from_root, to_root):
    """Smallest shift from one key root to another, in -6..+5 semitones."""
    d = (pc(to_root) - pc(from_root)) % 12
    return d - 12 if d > 5 else d


@dataclasses.dataclass
class VaryParams:
    seed_id: str
    key: str                      # target root of the (minor) key, e.g. "C", "Eb"
    sigma: float = 0.4            # SA3 init-noise level, at most MAX_SIGMA
    cfg: float = 3.0
    take: int = 1                 # SA3 seed for the take
    start_s: float = 0.0          # excerpt of the seed (for quick exploration); end 0 = to the end
    end_s: float = 0.0

    def __post_init__(self):
        if self.sigma > MAX_SIGMA:
            raise SystemExit(f"sigma {self.sigma:g} > {MAX_SIGMA:g}: above it SA3 trembles and the pace drifts")

    def variant_id(self):
        blob = json.dumps(dataclasses.asdict(self), sort_keys=True)
        span = f"_{self.start_s:g}-{self.end_s:g}s" if self.end_s else ""
        return (f"{self.seed_id}__{spell(self.key)}m_s{self.sigma:g}_t{self.take}{span}_"
                f"{hashlib.sha1(blob.encode()).hexdigest()[:6]}")


def prompts(p: VaryParams, bpm):
    return STYLE.format(voices=VOICES, key=spell(p.key), bpm=round(bpm)), NEGATIVE


def pace(fp, seed_fp, c=PACE):
    """Pace gate: (ok, reasons)."""
    why = []
    t, ts = fp["tempo_bpm"], seed_fp["tempo_bpm"]
    ratio = min((t / (ts * k) for k in (0.5, 1, 2)), key=lambda r: abs(np.log(r)))
    if ratio > 1 + c["tempo_tol"]:
        why.append(f"faster pulse: {t:.1f} vs seed {ts:.1f} BPM")
    if fp["chroma_change_2s"] > seed_fp["chroma_change_2s"] * c["chroma_change_max"]:
        why.append(f"harmony moves faster ({fp['chroma_change_2s']:.2f} vs {seed_fp['chroma_change_2s']:.2f})")
    if fp["onsets_per_min"] > seed_fp["onsets_per_min"] * c["onsets_max"]:
        why.append(f"busier ({fp['onsets_per_min']:.0f} vs {seed_fp['onsets_per_min']:.0f} onsets/min)")
    return not why, why


def pitch_shift(x, sr, steps):
    """x (n, 2) -> same length, pitch moved by `steps` semitones, formants preserved."""
    if steps == 0:
        return x
    import pylibrb as rb
    O = rb.Option
    st = rb.RubberBandStretcher(sr, 2, O.PROCESS_REALTIME | O.ENGINE_FINER | O.CHANNELS_TOGETHER |
                                O.FORMANT_PRESERVED, initial_pitch_scale=float(2 ** (steps / 12)))
    block = 4096
    st.set_max_process_size(block)
    src = np.ascontiguousarray(x.T.astype(np.float32))
    st.process(np.zeros((2, st.get_preferred_start_pad()), np.float32))
    delay = st.get_start_delay()
    out = []
    for i in range(0, src.shape[1], block):
        st.process(np.ascontiguousarray(src[:, i:i + block]), final=i + block >= src.shape[1])
        while st.available() > 0:
            out.append(st.retrieve(st.available()))
    while st.available() > 0:
        out.append(st.retrieve(st.available()))
    y = np.concatenate(out, 1).T.astype(np.float64)[delay:delay + len(x)]
    if len(y) < len(x):
        y = np.vstack([y, np.zeros((len(x) - len(y), 2))])
    return y


def _write16(path, y):
    import soundfile as sf
    sf.write(path, np.clip(y, -1, 1), SR, subtype="PCM_16")


def render_a2a(x, prompt, negative, sigma, take, cfg, work, log=print):
    """Windowed SA3 audio-to-audio over x (n, 2) at 44.1 kHz. Returns the joined take."""
    import soundfile as sf
    g = 0.9 / max(1e-9, float(np.abs(x).max()))
    n, w, xf = len(x), WINDOW_S * SR, XFADE_S * SR
    starts = list(range(0, max(1, n - xf), w - xf))
    parts = []
    for i, s in enumerate(starts):
        seg = x[s:min(n, s + w)] * g
        init, out = os.path.join(work, f"init_{i}.wav"), os.path.join(work, f"take_{take}_{i}.wav")
        _write16(init, seg)
        if not os.path.exists(out):
            cmd = sa3.command(prompt, out, len(seg) / SR, take * 100 + i, cfg=cfg, negative=negative,
                              init_wav=init, init_noise=sigma)
            r = subprocess.run(cmd, cwd=sa3.sa3_dir(), capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"sa3 failed on window {i}:\n{r.stderr[-2000:]}")
        y, ysr = sf.read(out, always_2d=True)
        assert ysr == SR, ysr
        parts.append(y[:len(seg)] / g)
        log(f"    window {i + 1}/{len(starts)} ({len(seg) / SR:.0f} s)")
    y = parts[0]
    for p in parts[1:]:
        k = min(xf, len(y), len(p))
        t = np.linspace(0, np.pi / 2, k)[:, None]
        y = np.concatenate([y[:-k], y[-k:] * np.cos(t) + p[:k] * np.sin(t), p[k:]])
    return y


def vary(p: VaryParams, out_root, refs=(), retries=2, log=print):
    import soundfile as sf

    from . import seeds
    from .fingerprint import compare, fingerprint
    seed = seeds.get(p.seed_id)
    x, sr = sf.read(seed["path"], always_2d=True)
    assert sr == SR, f"seed {p.seed_id} is {sr} Hz; re-add it with `seeds add`"
    a, b = int(p.start_s * SR), int(p.end_s * SR) if p.end_s else len(x)
    x = x[a:b]
    vid = p.variant_id()
    out = os.path.join(out_root, vid)
    os.makedirs(out, exist_ok=True)
    steps = semitones(seed["key_root"], p.key)
    prompt, negative = prompts(p, seed["tempo_bpm"])
    log(f"{vid}\n  {seed['key_root']} -> {spell(p.key)}: {steps:+d} semitones; sigma {p.sigma:g}")
    shifted = pitch_shift(x, SR, steps)
    seed_fp = fingerprint(x, SR)
    attempts = []
    for k in range(retries + 1):
        take = p.take + k
        y = render_a2a(shifted, prompt, negative, p.sigma, take, p.cfg, out, log)
        y *= np.sqrt(np.mean(x ** 2) / max(np.mean(y ** 2), 1e-20))         # the seed's level
        y = y / max(1.0, float(np.abs(y).max()) / 0.98)
        fp = fingerprint(y, SR)
        ok, why = pace(fp, seed_fp)
        attempts.append(dict(take=take, pace_ok=ok, pace_issues=why))
        log(f"  take {take}: pace {'ok' if ok else 'FAILED: ' + '; '.join(why)}")
        if ok:
            break
    wav = os.path.join(out, vid + ".wav")
    sf.write(wav, y, SR, subtype="PCM_24")
    for f in os.listdir(out):                                             # keep the take, drop windows
        if f.startswith(("init_", "take_")):
            os.remove(os.path.join(out, f))
    result = dict(id=vid, params=dataclasses.asdict(p), seed=seed["id"], semitones=steps, prompt=prompt,
                  negative=negative, key_landed=fp["key"], key_target=spell(p.key),
                  key_ok=pc(fp["key"]["root"]) == pc(p.key) and fp["key"]["mode"] == "minor",
                  pace_ok=attempts[-1]["pace_ok"], attempts=attempts, final_take=attempts[-1]["take"],
                  fingerprint=fp, vs_seed=compare(fp, seed_fp), scores={})
    for name, ref in refs:
        result["scores"][name] = compare(fp, ref)
    with open(os.path.join(out, "variant.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    return result
