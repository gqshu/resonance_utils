"""Lineage: which seed every build, take and pack track came from, and what is excluded.

    seed  ->  build (a folder under build/<type>/)  ->  take (one audio file in it)  ->  pack track

Ids: a seed is its record id (<type>.<source>.<ref>); a build is <type>.build.<folder>; a take is
<build id>#<file stem>; a pack track is its track id. How each generator's output points back:

    seeded types (seed/gen.py)   report.json and take_s<k>.json name the seed id; deployed tracks
                                 carry lineage {seed, build, take}
    soul                         variant.json and the track's `seed` name the short seed id
    nature, transit              the build folder and the track's variation name the scene; the
                                 scene's seeds are <type>.scenarios.<scene>.*

Excluding anything excludes everything downstream of it: a seed's builds, takes and tracks. A
seed in a seed store is excluded by archiving it (status archived); anything else, or a seed
too, by an `excluded` flag in sources/<type>/seeds/feedback.json. Deploys skip excluded builds and
takes; tracks already in a pack are removed by `ss lineage <type> prune` (a new pack version).

    ss lineage <type> [ID]                 the tree, with what is excluded and why
    ss lineage <type> exclude ID... [--note TEXT]
    ss lineage <type> include ID...
    ss lineage <type> prune                remove excluded tracks from deploy/packs/<type>/
"""

import argparse
import glob
import json
import os
import sys

from ..pack.catalog import TYPES
from ..seed.store import SeedStore
from .view import AUDIO, BUILD, PACKS, _json

ENGINE_SUFFIXES = ("_sa3", "_ref")


def _scene_seed(t, scene):
    return f"{t}.scenarios.{scene}"


def _soul_ids():
    """short soul seed id -> record id, every record (archived ones too)."""
    from ..soul import seeds
    return {seeds.short_id(r["id"]): r["id"] for r in seeds._read(seeds.ROOT)["seeds"]}


def _build_seed(t, build_dir, report):
    if isinstance(report, dict) and report.get("seed_id"):
        return report["seed_id"]
    if t == "soul":
        v = _json(os.path.join(build_dir, "variant.json"), {}) or {}
        sid = v.get("seed") or os.path.basename(build_dir).split("__")[0]
        return _soul_ids().get(sid, f"soul.unknown.{sid}")
    if t in ("nature", "transit"):
        name = os.path.basename(build_dir)
        for s in ENGINE_SUFFIXES:
            if name.endswith(s):
                name = name[:-len(s)]
        return _scene_seed(t, name)
    return None


def _track_seed(t, tr):
    lin = tr.get("lineage") or {}
    if lin.get("seed"):
        return lin["seed"]
    if t == "soul" and tr.get("seed"):
        return _soul_ids().get(tr["seed"], f"soul.unknown.{tr['seed']}")
    if t in ("nature", "transit") and (tr.get("variation") or {}).get("scene"):
        return _scene_seed(t, tr["variation"]["scene"])
    return None


def index(t):
    """{seeds: {seed id: {builds, takes, tracks}}, builds: {...}, tracks: {...}, excluded: {id: why}}."""
    store = SeedStore(t)
    fb = store.feedback()
    flagged = {i: f.get("exclude_note") or "excluded" for i, f in fb.items() if f.get("excluded")}
    archived = {s["id"] for s in store.seeds() if s.get("status") == "archived"}
    seeds, builds, tracks = {}, {}, {}

    def node(sid):
        return seeds.setdefault(sid, dict(builds=[], takes=[], tracks=[]))

    root = os.path.join(BUILD, t)
    for d in sorted(glob.glob(os.path.join(root, "*")) + glob.glob(os.path.join(root, "*", "*"))):
        if not os.path.isdir(d):
            continue
        audio = sorted(f for f in os.listdir(d) if f.lower().endswith(AUDIO))
        if not audio:
            continue
        bid = f"{t}.build.{os.path.relpath(d, root).replace(os.sep, '.')}"
        report = _json(os.path.join(d, "report.json"), {})
        sid = _build_seed(t, d, report)
        takes = [f"{bid}#{os.path.splitext(f)[0]}" for f in audio]
        builds[bid] = dict(seed=sid, dir=d, takes=takes, instance=os.path.relpath(d, root))
        if sid:
            node(sid)["builds"].append(bid)
            node(sid)["takes"] += takes
    for f in sorted(glob.glob(os.path.join(PACKS, t, "tracks", t, "*.json"))):
        tr = _json(f, {}) or {}
        sid = _track_seed(t, tr)
        lin = tr.get("lineage") or {}
        build = lin.get("build") or next((b for b, x in builds.items() if os.path.basename(x["instance"]) == tr.get("instance")), None)
        tracks[tr.get("id")] = dict(seed=sid, build=build, take=lin.get("take"))
        if sid:
            node(sid)["tracks"].append(tr.get("id"))

    excluded = {}

    def seed_why(sid):
        if not sid:
            return None
        if sid in archived:
            return f"seed {sid} archived"
        for k, why in flagged.items():         # a flag on a scene (nature.scenarios.rain_soft) covers it all
            if sid == k or sid.startswith(k + "."):
                return f"seed {k}: {why}"
        return None

    for sid in list(seeds) + list(flagged):
        w = seed_why(sid)
        if w:
            excluded[sid] = w
    for bid, b in builds.items():
        w = (f"build: {flagged[bid]}" if bid in flagged else None) or seed_why(b["seed"])
        if w:
            excluded[bid] = w
        for tk in b["takes"]:
            w2 = (f"take: {flagged[tk]}" if tk in flagged else None) or w
            if w2:
                excluded[tk] = w2
    for tid, x in tracks.items():
        w = ((f"track: {flagged[tid]}" if tid in flagged else None) or (x["take"] and excluded.get(x["take"]))
             or (x["build"] and excluded.get(x["build"])) or seed_why(x["seed"]))
        if w:
            excluded[tid] = w
    return dict(seeds=seeds, builds=builds, tracks=tracks, excluded=excluded)


def is_excluded(t, *ids, idx=None):
    """The reason the first of ids that is excluded is, or None."""
    idx = idx or index(t)
    return next((idx["excluded"][i] for i in ids if i and i in idx["excluded"]), None)


def set_excluded(t, ids, excluded=True, note=None):
    """Flags (or clears) ids; a seed of a seed store is archived (or restored) as well."""
    store = SeedStore(t)
    done = []
    for i in ids:
        rec, where = store.find(i)
        if where == "seed":
            store.decide([i], "reject" if excluded else "reopen")
        store.set_exclusion(i, excluded, note)
        done.append(i)
    return done


def prune(t, log=print):
    """Removes the pack's excluded tracks (a new pack version); returns the ids removed."""
    from ..pack.writer import PackWriter, validate
    out = os.path.join(PACKS, t)
    if not os.path.isfile(os.path.join(out, "pack.json")):
        log(f"no {t} pack in {out}/")
        return []
    idx = index(t)
    gone = [tid for tid in idx["tracks"] if tid in idx["excluded"]]
    if not gone:
        log(f"{t}: nothing excluded in the pack")
        return []
    with PackWriter(out, t, merge=True) as w:
        w.add_type(TYPES[t], log=lambda *_: None)
        for tid in gone:
            log(f"  remove {tid}  ({idx['excluded'][tid]})")
            w.remove(tid)
        man = w.finish()
    problems = validate(out)
    log(f"{t} pack v{man['version']}: {len(gone)} track(s) removed" + (f"; problems: {problems}" if problems else ""))
    return gone


def main(argv):
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in TYPES:
        print(__doc__)
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    t = argv[0]
    ap = argparse.ArgumentParser(prog=f"ss lineage {t}")
    ap.add_argument("action", nargs="?", default="show")
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--note")
    a = ap.parse_args(argv[1:])
    if a.action in ("exclude", "include"):
        if not a.ids:
            raise SystemExit(f"ss lineage {t} {a.action} ID...")
        print(f"{a.action}d: " + ", ".join(set_excluded(t, a.ids, a.action == "exclude", a.note)))
        return 0
    if a.action == "prune":
        prune(t)
        return 0
    only = None if a.action == "show" else a.action
    idx = index(t)
    ex = idx["excluded"]

    def mark(i):
        return f"   [EXCLUDED: {ex[i]}]" if i in ex else ""
    for sid, n in sorted(idx["seeds"].items()):
        if only and sid != only:
            continue
        print(f"{sid}{mark(sid)}")
        for bid in n["builds"]:
            print(f"  build {bid}{mark(bid)}")
            for tk in idx["builds"][bid]["takes"]:
                print(f"    take {tk.split('#', 1)[1]}{mark(tk)}")
        for tid in n["tracks"]:
            print(f"  pack  {tid}{mark(tid)}")
    orphans = [tid for tid, x in idx["tracks"].items() if not x["seed"]]
    if orphans and not only:
        print(f"(no seed recorded) {len(orphans)} pack track(s): {', '.join(orphans[:5])}{' ...' if len(orphans) > 5 else ''}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
