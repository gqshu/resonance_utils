"""Import the audio the app bundles today into the nature and instrument packs (a one-time import;
step 1 of the migration in the app's docs/soundscape_spec.md).

    assets/backgrounds/*.m4a     nature, scene from keywords in the file name (as the app's
                                 soundscapeForFileName does); no swell
    assets/napscenes/*.m4a       nature, <scene>[_v<k>]_<rate>Hz: scene, instance v<k> (v0 unnumbered),
                                 swell_hz; seamless loops built for the 110/220/440 Hz carriers
    assets/energizer/*.m4a       instrument, energy rising; beat grid from am_grid.json where there is one
    assets/napmusic/*.m4a        instrument, energy calm

The audio is copied byte for byte, and each track keeps the profile in its folder's profiles.json
(only if the file size still matches; otherwise it is measured again). The tracks are merged into the
packs: tracks the generators deployed stay, and imported ones with the same id are replaced.
"""

import json
import os
import re

from .catalog import TYPES
from .profile import from_app_profile
from .writer import PackWriter

# The app's Soundscape keywords, in its order: the first match wins ("rain-on-tree" is rain).
NATURE_KEYWORDS = [
    ("rain", ("rain", "lluvia")),
    ("ocean", ("ocean", "wave")),
    ("stream", ("stream", "river", "creek", "brook")),
    ("forest", ("forest",)),
    ("snow", ("snow",)),
]
NAP_LOOP = re.compile(r"(.+?)(?:_v(\d+))?_(\d+(?:p\d+)?)Hz\.\w+$")
NAP_CARRIERS_HZ = [110.0, 220.0, 440.0]


def scene_for_file(name):
    words = [w for w in re.split(r"[^a-z0-9]+", os.path.splitext(name)[0].lower()) if w]
    for scene, keys in NATURE_KEYWORDS:
        if any(w.startswith(k) for w in words for k in keys):
            return scene
    return None


def slug(name):
    return re.sub(r"[^a-z0-9]+", "-", os.path.splitext(name)[0].lower()).strip("-")


def _audio(folder):
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(".m4a")) if os.path.isdir(folder) else []


def _profiles(folder):
    path = os.path.join(folder, "profiles.json")
    return json.load(open(path)) if os.path.exists(path) else {}


def plan(assets):
    """Every track of the base pack: (type, track_id, src, kwargs for PackWriter.add_track)."""
    out, skipped = [], []

    def add(folder, name, type_id, track_id, **kw):
        src = os.path.join(assets, folder, name)
        p = _profiles(os.path.join(assets, folder)).get(name)
        kw["profile"] = from_app_profile(p) if p and p["bytes"] == os.path.getsize(src) else None
        kw["license"] = dict(source=f"app assets/{folder}/{name} (bundled before packs)", shippable=True)
        out.append((type_id, track_id, src, kw))

    for name in _audio(os.path.join(assets, "backgrounds")):
        scene = scene_for_file(name)
        if scene is None:
            skipped.append(f"backgrounds/{name}: no scene keyword")
            continue
        s = slug(name)
        add("backgrounds", name, "nature", f"nature.{scene}.{s}", variation={"scene": scene},
            instance=f"{scene}.{s}")
    for name in _audio(os.path.join(assets, "napscenes")):
        m = NAP_LOOP.match(name)
        if not m:
            skipped.append(f"napscenes/{name}: not <scene>[_v<k>]_<rate>Hz")
            continue
        scene, k, rate = m.group(1), int(m.group(2) or 0), m.group(3)
        add("napscenes", name, "nature", f"nature.{scene}.v{k}.{rate}Hz",
            variation={"scene": scene, "swell_hz": float(rate.replace("p", "."))},
            instance=f"{scene}.v{k}", loop=True, carriers_hz=NAP_CARRIERS_HZ)
    grids_path = os.path.join(assets, "energizer", "am_grid.json")
    grids = json.load(open(grids_path)) if os.path.exists(grids_path) else {}
    for name in _audio(os.path.join(assets, "energizer")):
        s = slug(name)
        g = grids.get(name)
        add("energizer", name, "instrument", f"instrument.rising.{s}", variation={"energy": "rising"},
            instance=s, beat_grid={k: g[k] for k in ("bpm", "t0", "alpha", "beta", "residualMs") if k in g} if g else None)
    for name in _audio(os.path.join(assets, "napmusic")):
        s = slug(name)
        add("napmusic", name, "instrument", f"instrument.calm.{s}", variation={"energy": "calm"}, instance=s)
    return out, skipped


def build(assets, packs_root, log=print):
    """Merge today's app audio into <packs_root>/nature and <packs_root>/instrument. Returns their pack.json."""
    tracks, skipped = plan(assets)
    for sk in skipped:
        log(f"  skipped {sk}")
    mans = {}
    for type_id in ("nature", "instrument"):
        mine = [t for t in tracks if t[0] == type_id]
        measured = sum(kw["profile"] is None for *_, kw in mine)
        out = os.path.join(packs_root, type_id)
        with PackWriter(out, type_id, merge=True) as w:
            w.add_type(TYPES[type_id])
            for _, tid, src, kw in mine:
                w.add_track(type_id, tid, src, **kw)
            mans[type_id] = man = w.finish()
        by = {}
        for m in w.tracks.values():
            v = m["variation"].get("scene") or m["variation"].get("energy")
            by[v] = by.get(v, 0) + 1
        log(f"{type_id} pack v{man['version']}: {len(mine)} imported ({measured} measured, the rest from "
            f"profiles.json), {len(w.tracks)} in the pack, {sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB -> {out}")
        log("  " + ", ".join(f"{v} {n}" for v, n in sorted(by.items())))
    return mans
