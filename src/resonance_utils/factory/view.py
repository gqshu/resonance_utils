"""What each type has at each stage, in the shapes the portal shows.

Seeds come from the type's seed store (seed/store.py) when it has a scout profile (jazz, temple,
universe). The older types keep their seeds where their generators read them, and are shown
read-only here until they move into the seed store:

    nature, transit   the scenes of nature/scenarios.py (ElevenLabs prompts, SA3 prompts and the
                      reference recordings each scene is rendered from)
    soul              sources/soul/seeds/manifest.json (soul/seeds.py)
    instrument        none: its beds are procedural (instrument/)

Builds are whatever the type's generator left under build/<type>/; the pack is deploy/packs/<type>/.
Audio is referred to by its path from the repo root and served by the portal from sources/,
build/ and deploy/packs/ only.
"""

import glob
import json
import os

from ..pack.catalog import TYPES

AUDIO = (".m4a", ".mp3", ".wav", ".ogg", ".flac")
MEDIA_ROOTS = ("sources", "build", "deploy/packs")
PACKS = "deploy/packs"
BUILD = "build"


def _json(path, default=None):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def media_path(rel):
    """The absolute path of an audio file under one of MEDIA_ROOTS, or None."""
    if not rel.lower().endswith(AUDIO):
        return None
    p = os.path.realpath(rel)
    for root in MEDIA_ROOTS:
        base = os.path.realpath(root)
        if p.startswith(base + os.sep) and os.path.isfile(p):
            return p
    return None


def _audio(path, label=None):
    """An audio file, with its sidecar JSON's QC and metrics when it has one (seed/gen.py takes)."""
    a = dict(path=os.path.relpath(path), label=label or os.path.splitext(os.path.basename(path))[0])
    side = _json(os.path.splitext(path)[0] + ".json")
    if isinstance(side, dict) and "qc" in side:
        a.update(qc=side["qc"], metrics=side.get("metrics", {}), seconds=side.get("seconds"))
    return a


def seeded(t):
    from ..seed.store import seeded_types
    return t in seeded_types()


def _dims(t):
    return [dict(id=d["id"], bound_by=d["bound_by"], values=[v["id"] if isinstance(v, dict) else v for v in d["values"]])
            for d in TYPES[t]["dimensions"]]


def _scenes(t):
    for d in TYPES[t]["dimensions"]:
        if d["id"] == "scene":
            return [v["id"] if isinstance(v, dict) else v for v in d["values"]]
    return []


# ---- seeds ----
def legacy_seeds(t):
    """Read-only seed records of the types that keep their seeds with their generator."""
    out = []
    if t in ("nature", "transit"):
        from ..nature.scenarios import SA3_SCENES, SCENARIOS, prompt_for, variant_names
        for scene in _scenes(t):
            if scene in SCENARIOS:
                for v in variant_names(scene):
                    out.append(dict(id=f"{t}.scenarios.{scene}.{v}", kind="prompt", name=f"{scene} · ElevenLabs prompt {v}",
                                    target=dict(scene=scene), prompt=prompt_for(scene, v), audio=[],
                                    source=dict(name="nature/scenarios.py", ref=f"SCENARIOS[{scene!r}]"),
                                    license=dict(name="original prompt", shippable=True)))
            sa3 = SA3_SCENES.get(scene)
            if sa3:
                refs = [r for r in sa3.get("refs", sa3.get("init", []))]
                out.append(dict(id=f"{t}.scenarios.{scene}.sa3", kind="reference", name=f"{scene} · SA3 from {len(refs)} recordings",
                                target=dict(scene=scene), prompt=sa3["prompt"],
                                audio=[_audio(r) for r in refs if os.path.exists(r)],
                                missing=[r for r in refs if not os.path.exists(r)],
                                source=dict(name="nature/scenarios.py", ref=f"SA3_SCENES[{scene!r}]"),
                                license=dict(name="CC0 references (sources/nature/refs/freesound/credits.json)", shippable=True)))
    elif t == "soul":
        man = _json("sources/soul/seeds/manifest.json", {}) or {}
        for s in man.get("seeds", []):
            f = os.path.join("sources/soul/seeds", s.get("file", ""))
            out.append(dict(id=f"soul.seed.{s['id']}", kind="adopted", name=s["id"], prompt=None,
                            target=dict(key=f"{s.get('key_root')} {s.get('mode', '')}".strip()),
                            audio=[_audio(f)] if os.path.isfile(f) else [],
                            source=dict(name="soul/seeds.py", ref=s.get("source")),
                            license=dict(name="see source", shippable=bool(s.get("shippable"))),
                            provenance={k: v for k, v in s.items() if k not in ("id", "file")}))
    return out


def _lineage(t):
    from .lineage import index
    return index(t)


def _seed_lineage(idx, sid):
    """What came from a seed (a scene seed of nature counts what came from its scene)."""
    n = dict(builds=[], takes=[], tracks=[])
    for k, x in idx["seeds"].items():
        if k == sid or sid.startswith(k + "."):
            for f in n:
                n[f] += x[f]
    return dict(builds=len(n["builds"]), takes=len(n["takes"]), tracks=len(n["tracks"]),
                excluded=idx["excluded"].get(sid))


def seeds(t):
    from ..seed.store import SeedStore
    s = SeedStore(t)
    idx = _lineage(t)
    if seeded(t):
        from ..seed.render import prompt_hash

        def mark(recs):
            return [dict(r, _hash=prompt_hash(t, r["prompt"]) if r.get("prompt") else None,
                         lineage=_seed_lineage(idx, r["id"])) for r in recs]
        return dict(mode="store", candidates=mark(s.candidates()), seeds=mark(s.seeds()), feedback=s.feedback())
    return dict(mode="list", items=[dict(r, lineage=_seed_lineage(idx, r["id"])) for r in legacy_seeds(t)],
                feedback=s.feedback())


# ---- builds ----
def builds(t):
    """Every folder under build/<type>/ (two levels down) that holds audio: one build each, with
    its report (report.json, variant.json or the first JSON beside the audio)."""
    from ..seed.store import SeedStore
    root = os.path.join(BUILD, t)
    items = []
    for d in sorted(glob.glob(os.path.join(root, "*")) + glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.isdir(d) or os.path.basename(d) in ("raw", "takes", "cache"):
            continue
        audio = sorted(f for f in os.listdir(d) if f.lower().endswith(AUDIO))
        if not audio:
            continue
        rep = next((os.path.join(d, n) for n in ("report.json", "variant.json") if os.path.isfile(os.path.join(d, n))),
                   next(iter(sorted(glob.glob(os.path.join(d, "*.json")))), None))
        report = _json(rep, {}) if rep else {}
        if isinstance(report, dict) and "takes_wanted" in report:      # seed/gen.py: what matters first
            report = dict(status=report["status"], passed=f"{report['takes_passed']}/{report['takes_wanted']}",
                          rendered=report["takes_rendered"], seed=report["seed_id"], seconds=report["seconds"],
                          loop=report["loop"], model=report["model"], shippable=report.get("shippable"))
        items.append(dict(id=f"{t}.build.{os.path.relpath(d, root).replace(os.sep, '.')}", name=os.path.relpath(d, root),
                          audio=[_audio(os.path.join(d, f)) for f in audio],
                          report={k: v for k, v in report.items() if not isinstance(v, (list, dict))} if isinstance(report, dict) else {},
                          mtime=os.path.getmtime(d)))
    items.sort(key=lambda x: -x["mtime"])
    idx = _lineage(t)
    for it in items:
        b = idx["builds"].get(it["id"], {})
        it["lineage"] = dict(seed=b.get("seed"), excluded=idx["excluded"].get(it["id"]),
                             tracks=[k for k, x in idx["tracks"].items() if x["build"] == it["id"]])
        for a in it["audio"]:
            a["take_id"] = f"{it['id']}#{a['label']}"
            a["excluded"] = idx["excluded"].get(a["take_id"])
    return dict(items=items, feedback=SeedStore(t).feedback())


# ---- pack ----
def pack(t):
    from ..seed.store import SeedStore
    d = os.path.join(PACKS, t)
    man = _json(os.path.join(d, "pack.json"))
    items = []
    for f in sorted(glob.glob(os.path.join(d, "tracks", t, "*.json"))):
        tr = _json(f, {})
        a = os.path.join(os.path.dirname(f), tr.get("audio", ""))
        items.append(dict(id=tr.get("id"), name=tr.get("id"), instance=tr.get("instance"), variation=tr.get("variation", {}),
                          loop=tr.get("loop"), license=tr.get("license", {}),
                          seconds=round(tr["duration_frames"] / 44100, 1) if tr.get("duration_frames") else None,
                          audio=[_audio(a, "track")] if os.path.isfile(a) else []))
    idx = _lineage(t)
    for it in items:
        x = idx["tracks"].get(it["id"], {})
        it["lineage"] = dict(seed=x.get("seed"), build=x.get("build"), take=x.get("take"),
                             excluded=idx["excluded"].get(it["id"]))
    return dict(items=items, feedback=SeedStore(t).feedback(), n_excluded=sum(1 for i in items if i["lineage"]["excluded"]),
                version=(man or {}).get("version"), generated_at=(man or {}).get("generated_at"))


# ---- summary ----
def counts(t):
    from ..seed.store import SeedStore
    if seeded(t):
        s = SeedStore(t)
        n_seeds = sum(x["status"] == "active" for x in s.seeds())
        waiting = sum(c["status"] == "new" for c in s.candidates())
    else:
        n_seeds, waiting = len(legacy_seeds(t)), 0
    root = os.path.join(BUILD, t)
    n_builds = sum(1 for d in glob.glob(os.path.join(root, "*")) + glob.glob(os.path.join(root, "*", "*"))
                   if os.path.isdir(d) and any(f.lower().endswith(AUDIO) for f in os.listdir(d)))
    n_pack = len(glob.glob(os.path.join(PACKS, t, "tracks", t, "*.json")))
    return dict(seeds=n_seeds, waiting=waiting, builds=n_builds, pack=n_pack)


def types():
    from ..seed.profiles import PROFILES
    return [dict(id=t, label=s["label"], layer=s["layer"], dims=_dims(t), seeded=seeded(t),
                 subject_dim=PROFILES.get(t, {}).get("subject_dim"), counts=counts(t)) for t, s in TYPES.items()]
