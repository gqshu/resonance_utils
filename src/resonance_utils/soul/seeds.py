"""Soul's finished seed tracks, which variants are rendered from: the adopted seeds of soul's seed
store (seed/store.py), so soul is scouted, reviewed and traced like every other type.

    sources/soul/seeds/manifest.json     committed: the seed store's manifest (schema 1)
    sources/soul/seeds/files/<id>.wav    the audio (git-ignored; older checkouts keep it one level up)

    python -m resonance_utils.soul.seeds list
    python -m resonance_utils.soul.seeds add PATH --id ID --source "suno: <title>" --voices male|female|both [--shippable]

`add` copies the audio in (as 16-bit 44.1 kHz WAV, what SA3 reads), measures key and tempo with the
fingerprint, and adds an accepted, adopted seed `soul.<source>.<id>`. A seed made from a
commercial recording (the reference) is for exploration only: keep shippable false. Suno seeds are
shippable only if made on a paid plan.

load() and get() give the generator (vary.py) and deploy (pack.py) the flat form they read:
{id (the short id), file, path, source, shippable, notes, voices, duration_s, key_root, mode,
key_corr, tempo_bpm}. Only accepted (active) adopted seeds are listed: archiving a seed in the
portal excludes it from new variants and from deploy.
"""

import argparse
import json
import os
import sys
import time

ROOT = os.path.join("sources", "soul", "seeds")
MANIFEST = os.path.join(ROOT, "manifest.json")
FIELDS = ("voices", "duration_s", "key_root", "mode", "key_corr", "tempo_bpm", "notes")


def short_id(record_id):
    """soul.suno.my-seed -> my-seed (the id variants and builds are named after)."""
    return record_id.split(".", 2)[2] if record_id.count(".") >= 2 else record_id


def _read(root):
    path = os.path.join(root, "manifest.json")
    if not os.path.exists(path):
        return {"schema": 1, "type": "soul", "seeds": []}
    with open(path) as fh:
        m = json.load(fh)
    if "schema" not in m:                       # the old flat manifest (schema_version): convert on read
        m = {"schema": 1, "type": "soul", "seeds": [_record(s) for s in m.get("seeds", [])]}
    return m


def _record(s, source_name=None):
    """A flat seed (old manifest, or add()) as a seed-store record."""
    src = s.get("source") or ""
    name = source_name or (src.split(":")[0].strip().lower().split()[0] if src else "manual")
    name = "".join(ch for ch in name if ch.isalnum() or ch in "_-") or "manual"
    return dict(id=f"soul.{name}.{s['id']}", type="soul", kind="adopted", name=s["id"], target={}, prompt=None,
                prompt_history=[], file=s["file"], preview_url=None,
                source=dict(name=name, ref=src, url=None, author=None),
                license=dict(name="see source", url=None, shippable=bool(s.get("shippable"))),
                provenance={k: s.get(k) for k in FIELDS}, tracks=[], status="active",
                created=time.strftime("%Y-%m-%dT%H:%M:%S"))


def _flat(rec, root):
    p = rec.get("provenance") or {}
    path = os.path.join(root, "files", rec["file"])
    if not os.path.exists(path) and os.path.exists(os.path.join(root, rec["file"])):
        path = os.path.join(root, rec["file"])
    return dict(id=short_id(rec["id"]), record_id=rec["id"], file=rec["file"], path=path,
                source=(rec.get("source") or {}).get("ref") or (rec.get("source") or {}).get("name"),
                shippable=bool((rec.get("license") or {}).get("shippable")), **{k: p.get(k) for k in FIELDS})


def load(root=ROOT):
    """{"seeds": [flat seed]}: the accepted, adopted seeds."""
    return {"seeds": [_flat(r, root) for r in _read(root)["seeds"]
                      if r.get("kind") == "adopted" and r.get("status", "active") == "active"]}


def get(seed_id, root=ROOT):
    """A seed by its short id or its record id."""
    for s in load(root)["seeds"]:
        if seed_id in (s["id"], s["record_id"]):
            return s
    raise SystemExit(f"no accepted soul seed {seed_id!r} in {os.path.join(root, 'manifest.json')}; "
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
    os.makedirs(os.path.join(root, "files"), exist_ok=True)
    fname = seed_id + ".wav"
    sf.write(os.path.join(root, "files", fname), x, 44100, subtype="PCM_16")
    fp = fingerprint(x, 44100)
    flat = dict(id=seed_id, file=fname, source=source, shippable=bool(shippable), notes=notes, voices=voices,
                duration_s=fp["duration_s"], key_root=fp["key"]["root"], mode=fp["key"]["mode"],
                key_corr=fp["key"]["corr"], tempo_bpm=fp["tempo_bpm"])
    m = _read(root)
    rec = _record(flat)
    m["seeds"] = [s for s in m["seeds"] if short_id(s["id"]) != seed_id] + [rec]
    tmp = os.path.join(root, "manifest.json.tmp")
    with open(tmp, "w") as fh:
        json.dump(m, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, os.path.join(root, "manifest.json"))
    return _flat(rec, root)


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
