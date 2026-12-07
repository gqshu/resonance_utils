"""Eleven Music composition plans for soul tracks.

The reference ("Eternal Soul", 14.6 min) measured: D# minor pentatonic (82 % of melody notes),
open fifths and sus chords with no real progression, 94 % sustained (harmonic) energy, long
reverb tails, dark (centroid ~670 Hz, little above 8 kHz), wide but stable stereo, a weak
~70 BPM pulse, and a wave form: sparse intro, a wave where sub-bass and a soft pulse enter, a
breakdown, a second wave, a fade. A form here is a list of sections; each becomes one chunk.
"""

import dataclasses
import hashlib
import json

FORMS = {
    # one wave, for cheap tests (~3,600 credits)
    "wave_4m": [
        ("[Intro]", 40, ["solo {lead} over a soft warm drone", "free time", "sparse", "lots of space"]),
        ("[Drift]", 50, ["a warm string pad enters", "slow {lead} phrases", "gentle", "floating"]),
        ("[Build]", 40, ["the pad grows fuller", "a soft low pulse begins", "deep sub bass enters",
                         "slowly swelling"]),
        ("[Wave]", 60, ["full warm arrangement", "deep sub bass", "soft low frame drum pulse",
                        "{lead} melody rises gently", "emotional", "calm and cinematic"]),
        ("[Release]", 50, ["the pulse fades away", "pad and {lead} only", "settling", "fading into silence"]),
    ],
    # the reference's full two-wave arc (~13,000 credits)
    "two_wave_14m": [
        ("[Intro]", 60, ["solo {lead} over a soft warm drone", "free time", "sparse", "lots of space"]),
        ("[Drift]", 120, ["a warm string pad enters", "slow {lead} phrases", "gentle", "floating"]),
        ("[Build]", 90, ["the pad grows fuller", "a soft low pulse begins", "slowly swelling"]),
        ("[Wave]", 120, ["full warm arrangement", "deep sub bass", "soft low frame drum pulse",
                         "{lead} melody rises gently", "emotional", "calm and cinematic"]),
        ("[Wave Sustain]", 90, ["the full arrangement holds", "deep sub bass", "soft pulse", "{lead} melody"]),
        ("[Breakdown]", 120, ["pulse and sub bass drop out", "pad and {lead} only", "intimate", "spacious"]),
        ("[Second Build]", 60, ["the pad swells again", "a soft low pulse returns"]),
        ("[Second Wave]", 120, ["full warm arrangement", "deep sub bass", "soft low frame drum pulse",
                                "{lead} melody at its warmest", "emotional", "calm and cinematic"]),
        ("[Release]", 90, ["the pulse fades away", "pad and {lead} only", "settling", "fading into silence"]),
    ],
}

LEADS = ["chanting voices", "guzheng", "bamboo flute", "erhu", "felt piano", "harp", "handpan"]

# The reference has slow wordless chanting, male and female: voices are wanted, words are not.
NEGATIVE = ["lyrics", "words", "spoken word", "rap", "pop vocals", "solo diva", "drum kit", "snare", "hi-hats",
            "EDM", "drops", "risers", "glitch", "stutter", "tremolo", "sudden changes", "major key",
            "bright", "happy", "upbeat", "scary", "horror", "dissonant",
            "mechanical"]


@dataclasses.dataclass
class SoulParams:
    seed: int = 1
    form: str = "wave_4m"
    key_root: str = "Eb"
    bpm: float = 70
    lead: str = "chanting voices"
    pad: str = "warm string pad"

    def as_dict(self):
        return dataclasses.asdict(self)


def track_id(p: SoulParams):
    blob = json.dumps(dict(p.as_dict(), plan=build_plan(p)), sort_keys=True)
    return f"soul_{p.lead.replace(' ', '-')}_{p.key_root}m_{p.bpm:g}_{hashlib.sha1(blob.encode()).hexdigest()[:8]}"


def build_plan(p: SoulParams):
    if p.form not in FORMS:
        raise SystemExit(f"unknown form {p.form!r}; choose from {list(FORMS)}")
    base = ["wordless vocals, no lyrics", "meditative ambient", f"{p.key_root} minor pentatonic", f"{p.bpm:g} BPM", "slow",
            "warm", "soft", "open fifths", "slow wordless chanting by male and female voices",
            f"sustained {p.pad}", "long reverb", "wide stereo"]
    chunks = []
    for tag, secs, styles in FORMS[p.form]:
        chunks.append(dict(text=tag, duration_ms=int(secs * 1000),
                           positive_styles=base + [s.format(lead=p.lead) for s in styles],
                           negative_styles=list(NEGATIVE), context_adherence="high"))
    return dict(chunks=chunks)
