"""resonance_utils: soundscape generation for the resonance EEG-adaptive app.

One command, `ss`, drives every soundscape type:

    ss list [type]                 types, or what a type can generate
    ss gen <type> ...              build into build/<type>/<id>/
    ss deploy [<type>|all] ...     collect ready builds into deploy/<type>/ + deploy/index.json
    ss migrate                     move a pre-0.3 build/ and deploy/ into the per-type layout

Types (core/types.py registry):
    nature      seamless texture loops with a baked slow swell (the app's nature tracks)
    instrument  tempo-ramped instrumental beds (the app's instrument tracks; in development)
    soul        wordless-chant ambient: seed tracks and SA3 key variants

Packages:
    core       audio I/O, analysis, loops, carrier slots, ElevenLabs client, cache, deploy helpers
    nature      the nature pipeline (bed, swell, tone, scenarios)
    instrument  the instrument pipeline
    soul        the soul pipeline
    pack        the packs the app loads
    legacy     the earlier tools (real-time EEG SwellEngine, ocean_gen, bed-builder)
"""

__version__ = "0.3.0"


def __getattr__(name):                     # lazy re-exports of the pre-0.3 top-level API
    if name in ("build_bed", "generate_takes", "screen"):
        from .nature import bed
        return getattr(bed, name)
    if name == "apply_swell":
        from .nature.swell import apply_swell
        return apply_swell
    if name in ("mix_tone", "render_tone_stems"):
        from .nature import tone
        return getattr(tone, name)
    raise AttributeError(name)


__all__ = ["build_bed", "generate_takes", "screen", "apply_swell", "render_tone_stems", "mix_tone",
           "__version__"]
