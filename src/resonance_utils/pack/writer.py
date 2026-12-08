"""Write and check soundscape packs (docs/soundscape_spec.md in the app repo, §2).

    <pack>/pack.json
    <pack>/types/<type>.json
    <pack>/tracks/<type>/<track_id>.m4a
    <pack>/tracks/<type>/<track_id>.json

One pack per type: deploy/packs/<type>/ holds the type's spec and every track of it.

    with PackWriter(out, "nature", merge=True) as w:  # builds in <out>.partial; merge keeps the old tracks
        w.add_type(TYPES["nature"])
        w.add_track("nature", "nature.airplane.v2.0p2Hz", src, variation={...}, instance="airplane.v2",
                    loop=True, carriers_hz=[110, 220, 440], license=dict(source=..., shippable=True))
        w.finish()                                    # pack.json (version = previous + 1), swapped into out
    validate(out)                                     # [] if the pack is consistent

finish() also rewrites <packs root>/index.json, the list of packs beside it.
"""

import json
import os
import re
import shutil

from .. import __version__
from ..core.deploy import now_utc, sha256
from . import profile as prof
from .catalog import BOUND_BY, SCHEMA

TRACK_ID = re.compile(r"^[a-z0-9_]+(\.[A-Za-z0-9_\-]+)+$")


class PackWriter:
    def __init__(self, out, pack_id, version=None, allow_unshippable=False, merge=False):
        self.final, self.id, self.allow_unshippable = out, pack_id, allow_unshippable
        man = os.path.join(out, "pack.json")
        previous = None
        if os.path.isdir(out) and os.listdir(out):
            if not os.path.exists(man):
                raise SystemExit(f"refusing to write a pack into {out}/: it has files but no pack.json")
            with open(man) as fh:
                previous = json.load(fh)
            if previous.get("id") != pack_id:
                raise SystemExit(f"{out}/ holds pack {previous.get('id')!r}, not {pack_id!r}")
        self.version = version or (previous["version"] + 1 if previous else 1)
        # Written beside the old pack and swapped in by finish(): a failed build leaves the old one.
        self.out = out.rstrip("/") + ".partial"
        if os.path.exists(self.out):
            shutil.rmtree(self.out)
        os.makedirs(self.out)
        self.types, self.tracks = {}, {}
        self.carried = set()       # tracks kept from the previous version; adding one again replaces it
        if merge and previous:
            for sub in ("types", "tracks"):
                if os.path.isdir(os.path.join(out, sub)):
                    shutil.copytree(os.path.join(out, sub), os.path.join(self.out, sub))
            for f in previous["files"]:
                if f["path"].startswith("types/") and f["path"].endswith(".json"):
                    with open(os.path.join(out, f["path"])) as fh:
                        spec = json.load(fh)
                    self.types[spec["id"]] = spec
                elif f["path"].startswith("tracks/") and f["path"].endswith(".json"):
                    with open(os.path.join(out, f["path"])) as fh:
                        m = json.load(fh)
                    self.tracks[m["id"]] = m
            self.carried = set(self.tracks)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and self.out != self.final and os.path.exists(self.out):
            shutil.rmtree(self.out)                       # a failed build leaves nothing behind
        return False

    def add_type(self, spec, log=print):
        """Add or replace a type spec. Tracks kept from the previous version that the new spec no
        longer allows (a value dropped from a dimension) are removed, and listed. Returns their ids."""
        problems = check_type(spec)
        if problems:
            raise SystemExit(f"type {spec.get('id')}: " + "; ".join(problems))
        self.types[spec["id"]] = spec
        _write_json(os.path.join(self.out, "types", spec["id"] + ".json"), spec)
        dropped = sorted(t for t in self.carried if self.tracks[t]["type"] == spec["id"] and check_track(self.tracks[t], spec))
        for t in dropped:
            self.remove(t)
        if dropped:
            log(f"  DROP   {len(dropped)} track(s) the new {spec['id']} spec no longer allows: " + ", ".join(dropped))
        return dropped

    def add_track(self, type_id, track_id, src, *, variation, instance, loop=False, encode=None,
                  profile=None, carriers_hz=None, troughs_s=None, beat_grid=None, license, extra=None):
        """Add one track. src is copied as is if it is already .m4a and encode is None; otherwise it
        is encoded at `encode` kbps (default 96). The profile is measured on the pack's file unless
        given (a profile from the app's profiles.json is reused only for an unchanged copy)."""
        if type_id not in self.types:
            raise SystemExit(f"{track_id}: add type {type_id!r} first")
        if not TRACK_ID.match(track_id) or not track_id.startswith(type_id + "."):
            raise SystemExit(f"bad track id {track_id!r}: <type>.<name>[.<more>], letters, digits, _ and -")
        if track_id in self.tracks and track_id not in self.carried:
            raise SystemExit(f"duplicate track id {track_id}")
        if track_id in self.carried:
            self.remove(track_id)
        if not license.get("shippable") and not self.allow_unshippable:
            raise SystemExit(f"{track_id} is not shippable ({license.get('source')}); "
                             "pass --allow-unshippable for an exploration pack")
        tdir = os.path.join(self.out, "tracks", type_id)
        os.makedirs(tdir, exist_ok=True)
        audio = track_id + ".m4a"
        dst = os.path.join(tdir, audio)
        if encode is None and src.lower().endswith(".m4a"):
            shutil.copyfile(src, dst)
        else:
            profile = None                                  # a new encode: measure it
            prof.encode_m4a(src, dst, encode or 96)
        p = profile or prof.profile(dst)
        meta = dict(id=track_id, type=type_id, instance=instance, variation=variation, audio=audio,
                    duration_frames=p["duration_frames"],
                    loudness=dict(body_db=p["body_db"], body_dba=p.get("body_dba")),
                    span=dict(start_frame=p["start_frame"], end_frame=p["end_frame"]),
                    loop=loop)
        if carriers_hz:
            meta["carriers_hz"] = list(carriers_hz)
        if troughs_s:
            meta["troughs_s"] = list(troughs_s)
        meta["beat_grid"] = beat_grid
        meta["license"] = license
        if extra:
            meta.update(extra)
        problems = check_track(meta, self.types[type_id])
        if problems:
            raise SystemExit(f"{track_id}: " + "; ".join(problems))
        _write_json(os.path.join(tdir, track_id + ".json"), meta)
        self.tracks[track_id] = meta
        return meta

    def remove(self, track_id):
        m = self.tracks.pop(track_id)
        self.carried.discard(track_id)
        for name in (m["audio"], track_id + ".json"):
            path = os.path.join(self.out, "tracks", m["type"], name)
            if os.path.exists(path):
                os.remove(path)

    def finish(self):
        files = []
        for root, _, names in os.walk(self.out):
            for n in sorted(names):
                path = os.path.join(root, n)
                rel = os.path.relpath(path, self.out).replace(os.sep, "/")
                if rel != "pack.json":
                    files.append(dict(path=rel, bytes=os.path.getsize(path), sha256=sha256(path)))
        man = dict(schema=SCHEMA, id=self.id, version=self.version, generated_at=now_utc(),
                   generator=f"resonance_utils {__version__}", min_app_schema=SCHEMA,
                   types=sorted({m["type"] for m in self.tracks.values()} | set(self.types)),
                   files=sorted(files, key=lambda f: f["path"]))
        _write_json(os.path.join(self.out, "pack.json"), man)
        if os.path.exists(self.final):
            shutil.rmtree(self.final)
        os.replace(self.out, self.final)
        self.out = self.final
        write_index(os.path.dirname(os.path.abspath(self.final)))
        return man


def write_index(packs_root):
    """<packs root>/index.json: every pack beside it, with its version and size (what the app fetches first)."""
    packs = []
    for d in sorted(os.listdir(packs_root)):
        mp = os.path.join(packs_root, d, "pack.json")
        if d.endswith(".partial") or not os.path.isfile(mp):
            continue
        with open(mp) as fh:
            m = json.load(fh)
        packs.append(dict(id=m["id"], version=m["version"], schema=m["schema"], path=f"{d}/pack.json",
                          sha256=sha256(mp), bytes=sum(f["bytes"] for f in m["files"]), types=m["types"]))
    idx = dict(schema=SCHEMA, generated_at=now_utc(), packs=packs)
    _write_json(os.path.join(packs_root, "index.json"), idx)
    return idx


def _write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write("\n")


def check_type(spec):
    p = []
    for k in ("id", "revision", "label", "layer", "dimensions", "playback"):
        if k not in spec:
            p.append(f"missing {k}")
    if spec.get("layer") not in ("bed", "music"):
        p.append(f"layer {spec.get('layer')!r} is not bed or music")
    if "en" not in spec.get("label", {}):
        p.append("label has no en")
    for d in spec.get("dimensions", []):
        if d.get("bound_by") not in BOUND_BY:
            p.append(f"dimension {d.get('id')}: bound_by {d.get('bound_by')!r} not in {sorted(BOUND_BY)}")
        if not d.get("values"):
            p.append(f"dimension {d.get('id')}: no values")
        if d.get("bound_by") == "user" and any("label" not in v for v in d["values"] if isinstance(v, dict)):
            p.append(f"dimension {d['id']}: a user-chosen value needs a label")
    return p


def _dim_values(d):
    return [v["id"] if isinstance(v, dict) else v for v in d["values"]]


def check_track(meta, spec):
    p = []
    dims = {d["id"]: d for d in spec["dimensions"]}
    for k, v in meta["variation"].items():
        if k not in dims:
            p.append(f"variation has unknown dimension {k!r}")
        elif v not in _dim_values(dims[k]):
            p.append(f"{k}={v!r} is not a value of {spec['id']}.{k}")
    sp = meta["span"]
    if not 0 <= sp["start_frame"] < sp["end_frame"] <= meta["duration_frames"]:
        p.append(f"span {sp} outside 0..{meta['duration_frames']}")
    g = meta.get("beat_grid")
    if g is not None and not {"bpm", "t0", "alpha", "beta"} <= set(g):
        p.append("beat_grid needs bpm, t0, alpha, beta")
    return p


def validate(pack_dir):
    """Problems with the pack at pack_dir; [] if it is consistent."""
    p = []
    try:
        with open(os.path.join(pack_dir, "pack.json")) as fh:
            man = json.load(fh)
    except (OSError, ValueError) as e:
        return [f"pack.json: {e}"]
    if man.get("schema") != SCHEMA:
        p.append(f"schema {man.get('schema')} (this tool writes {SCHEMA})")
    listed = {f["path"]: f for f in man.get("files", [])}
    on_disk = {os.path.relpath(os.path.join(r, n), pack_dir).replace(os.sep, "/")
               for r, _, ns in os.walk(pack_dir) for n in ns} - {"pack.json"}
    for missing in sorted(set(listed) - on_disk):
        p.append(f"listed but missing: {missing}")
    for extra in sorted(on_disk - set(listed)):
        p.append(f"not listed: {extra}")
    for path in sorted(set(listed) & on_disk):
        full = os.path.join(pack_dir, path)
        if os.path.getsize(full) != listed[path]["bytes"] or sha256(full) != listed[path]["sha256"]:
            p.append(f"changed since packing: {path}")
    types = {}
    for path in listed:
        if path.startswith("types/") and path.endswith(".json"):
            with open(os.path.join(pack_dir, path)) as fh:
                spec = json.load(fh)
            types[spec["id"]] = spec
            p += [f"{path}: {x}" for x in check_type(spec)]
    ids = set()
    for path in sorted(listed):
        if path.startswith("tracks/") and path.endswith(".json"):
            with open(os.path.join(pack_dir, path)) as fh:
                meta = json.load(fh)
            if meta["id"] in ids:
                p.append(f"duplicate track id {meta['id']}")
            ids.add(meta["id"])
            if f"tracks/{meta['type']}/{meta['audio']}" not in listed:
                p.append(f"{path}: audio {meta['audio']} not in the pack")
            if meta["type"] in types:
                p += [f"{path}: {x}" for x in check_track(meta, types[meta["type"]])]
            elif meta["type"] not in man.get("types", []):
                p.append(f"{path}: type {meta['type']} not defined or listed")
    return p
