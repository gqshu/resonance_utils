"""Seed registry: finished tracks that variants are rendered from.

    sources/soul/seeds/manifest.json     committed: id, file, source, key, bpm, shippable, notes
    sources/soul/seeds/<id>.wav          the audio (git-ignored)

    python -m resonance_utils.soul.seeds list
    python -m resonance_utils.soul.seeds add PATH --id ID --source "suno: <title>" --voices male|female|both [--shippable]

`add` copies the audio in (as 16-bit 44.1 kHz WAV, what SA3 reads), measures key and tempo with the
fingerprint, and writes the manifest entry. A seed made from a commercial recording (the reference)
is for exploration only: keep shippable false. Suno seeds are shippable only if made on a paid plan.
"""

import argparse
import json
import os
import sys

ROOT = os.path.join("sources", "soul", "seeds")
MANIFEST = os.path.join(ROOT, "manifest.json")


def load(root=ROOT):
    path = os.path.join(root, "manifest.json")
    if not os.path.exists(path):
        return {"schema_version": 1, "seeds": []}
    return json.load(open(path))


def get(seed_id, root=ROOT):
    for s in load(root)["seeds"]:
        if s["id"] == seed_id:
            return dict(s, path=os.path.join(root, s["file"]))
    raise SystemExit(f"no seed {seed_id!r} in {os.path.join(root, 'manifest.json')}; "
                     f"have {[s['id'] for s in load(root)['seeds']]}")


def add(src, seed_id, source, shippable=False, notes="", root=ROOT, voices=None):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    from .fingerprint import fingerprint
    x, sr = sf.read(src, always_2d=True)
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    if sr != 44100:
        from math import gcd
        g = gcd(44100, sr)
        x = resample_poly(x, 44100 // g, sr // g, axis=0)
    x = x[:, :2] / max(1e-9, float(np.abs(x).max())) * 0.9
    os.makedirs(root, exist_ok=True)
    fname = seed_id + ".wav"
    sf.write(os.path.join(root, fname), x, 44100, subtype="PCM_16")
    fp = fingerprint(x, 44100)
    m = load(root)
    m["seeds"] = [s for s in m["seeds"] if s["id"] != seed_id]
    m["seeds"].append(dict(id=seed_id, file=fname, source=source, shippable=bool(shippable), notes=notes, voices=voices,
                           duration_s=fp["duration_s"], key_root=fp["key"]["root"], mode=fp["key"]["mode"],
                           key_corr=fp["key"]["corr"], tempo_bpm=fp["tempo_bpm"]))
    with open(os.path.join(root, "manifest.json"), "w") as fh:
        json.dump(m, fh, indent=1)
    return m["seeds"][-1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("add")
    a.add_argument("path")
    a.add_argument("--id", required=True)
    a.add_argument("--source", required=True)
    a.add_argument("--shippable", action="store_true")
    a.add_argument("--notes", default="")
    a.add_argument("--voices", choices=["male", "female", "both"], help="who sings in the seed")
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for s in load()["seeds"]:
            print(f"{s['id']:28s} {s['key_root']} {s['mode']:5s} {s['tempo_bpm']:5.1f} BPM {s['duration_s']:6.0f} s  "
                  f"voices {s.get('voices') or '?':6s} "
                  f"{'shippable' if s['shippable'] else 'explore only'}  {s['source']}")
    else:
        print(json.dumps(add(args.path, args.id, args.source, args.shippable, args.notes, voices=args.voices), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
