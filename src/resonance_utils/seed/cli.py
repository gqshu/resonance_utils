"""ss seed: the seeds of a type (seed/__init__.py).

    ss seed list                                   the seeded types, with counts
    ss seed <type> scout [--source bnb,freesound,deezer] [--per-query N] [--no-tags]
    ss seed <type> list [--all]                    candidates waiting, and seeds
    ss seed <type> show ID
    ss seed <type> render [ID...] [--takes 3] [--seconds 30]   SA3 samples of each prompt (default: all
                                                   new candidates and seeds that have none yet)
    ss seed <type> accept ID... | reject ID... | reopen ID...
    ss seed <type> add --prompt TEXT --id REF [--target k=v ...]
    ss seed <type> add --file PATH --id REF --source TEXT --license NAME [--shippable] [--kind adopted]
    ss seed <type> feedback [ID]                   the tags, ratings and notes left in the portal
"""

import argparse
import json
import os
import shutil
import sys

from .store import SeedStore, license_shippable, seeded_types, slug


def _target(pairs):
    out = {}
    for p in pairs or []:
        k, _, v = p.partition("=")
        if not v:
            raise SystemExit(f"--target {p!r}: dimension=value")
        out[k] = v
    return out


def _line(r, fb):
    f = fb.get(r["id"], {})
    stars = "*" * (f.get("rating") or 0)
    tgt = ",".join(f"{k}={v}" for k, v in r.get("target", {}).items()) or "any"
    ship = "" if r["license"].get("shippable") else "  NOT SHIPPABLE"
    return f"  {r['id']:46s} {r['kind']:9s} {tgt:28s} {stars:5s} {r.get('name', '')[:40]}{ship}"


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    if argv[0] == "list" and len(argv) == 1:
        for t in seeded_types():
            s = SeedStore(t)
            new = sum(c["status"] == "new" for c in s.candidates())
            active = sum(x["status"] == "active" for x in s.seeds())
            print(f"{t:10s} {active} seeds, {new} candidates waiting")
        return 0
    store = SeedStore(argv[0])
    if store.type not in seeded_types():
        raise SystemExit(f"{store.type} has no scout profile (seed/profiles.py); seeded types: {seeded_types()}")
    ap = argparse.ArgumentParser(prog=f"ss seed {store.type}")
    sub = ap.add_subparsers(dest="action", required=True)
    sc = sub.add_parser("scout")
    sc.add_argument("--source", default="bnb,freesound,deezer")
    sc.add_argument("--per-query", type=int, default=8, help="Freesound results per query")
    sc.add_argument("--no-tags", action="store_true", help="skip MusicBrainz tags (fast)")
    ls = sub.add_parser("list")
    ls.add_argument("--all", action="store_true", help="also accepted and rejected candidates, archived seeds")
    sh = sub.add_parser("show")
    sh.add_argument("id")
    rn = sub.add_parser("render")
    rn.add_argument("ids", nargs="*")
    rn.add_argument("--takes", type=int, default=3)
    rn.add_argument("--seconds", type=float, default=30.0)
    for d in ("accept", "reject", "reopen"):
        sub.add_parser(d).add_argument("ids", nargs="+")
    ad = sub.add_parser("add")
    ad.add_argument("--id", required=True, help="a short ref; the seed id becomes <type>.manual.<ref>")
    ad.add_argument("--prompt")
    ad.add_argument("--file")
    ad.add_argument("--kind", choices=["prompt", "reference", "adopted"])
    ad.add_argument("--target", nargs="*", help="dimension=value ...")
    ad.add_argument("--source", default="manual")
    ad.add_argument("--license", default="", help="e.g. CC0, public domain, CC-BY 4.0")
    ad.add_argument("--shippable", action="store_true", help="force shippable (CC0 / public domain are by default)")
    fb = sub.add_parser("feedback")
    fb.add_argument("id", nargs="?")
    a = ap.parse_args(argv[1:])

    if a.action == "scout":
        from .sources import scout
        added = scout(store, sources=[s.strip() for s in a.source.split(",") if s.strip()],
                      per_query=a.per_query, tags=not a.no_tags)
        print(f"{store.type}: {len(added)} new candidate(s)")
        feedback = store.feedback()
        for r in added:
            print(_line(r, feedback))
        return 0
    if a.action == "list":
        feedback = store.feedback()
        cands = [c for c in store.candidates() if a.all or c["status"] == "new"]
        seeds = [s for s in store.seeds() if a.all or s["status"] == "active"]
        print(f"{store.type}: candidates ({len(cands)})")
        for c in cands:
            print(_line(c, feedback) + ("" if c["status"] == "new" else f"  [{c['status']}]"))
        print(f"{store.type}: seeds ({len(seeds)})")
        for s in seeds:
            print(_line(s, feedback) + ("" if s["status"] == "active" else f"  [{s['status']}]"))
        return 0
    if a.action == "show":
        r, where = store.find(a.id)
        if r is None:
            raise SystemExit(f"no {a.id!r}")
        print(json.dumps(dict(r, _in=where, _feedback=store.feedback().get(a.id)), indent=1, ensure_ascii=False))
        return 0
    if a.action == "render":
        from .render import current, pending, render
        ids = a.ids or [r["id"] for r in pending(store)]
        if not ids:
            print(f"{store.type}: every prompt has samples")
        for i in ids:
            r = render(store, i, takes=a.takes, seconds=a.seconds)
            print(f"  {i}: {len(current(r))} sample(s)")
        return 0
    if a.action in ("accept", "reject", "reopen"):
        done = store.decide(a.ids, a.action)
        print(f"{a.action}: {', '.join(done)}")
        return 0
    if a.action == "add":
        if bool(a.prompt) == bool(a.file):
            raise SystemExit("give --prompt or --file")
        rid = f"{store.type}.manual.{slug(a.id)}"
        if a.prompt:
            rec = store.new_record(id=rid, kind="prompt", name=a.id, target=_target(a.target), prompt=a.prompt,
                                   source=dict(name=a.source, ref=a.id), license=dict(name="original prompt", shippable=True))
        else:
            os.makedirs(store.files, exist_ok=True)
            name = slug(a.id) + os.path.splitext(a.file)[1].lower()
            shutil.copyfile(a.file, os.path.join(store.files, name))
            rec = store.new_record(id=rid, kind=a.kind or "reference", name=a.id, target=_target(a.target), file=name,
                                   source=dict(name=a.source, ref=os.path.basename(a.file)),
                                   license=dict(name=a.license or "unknown",
                                                shippable=a.shippable or license_shippable(a.license)))
        r = store.add_seed(rec)
        print(_line(r, store.feedback()))
        return 0
    if a.action == "feedback":
        items = store.feedback()
        for i, f in sorted(items.items()):
            if a.id and i != a.id:
                continue
            print(f"{i}  rating={f.get('rating')}  tags={','.join(f.get('tags', []))}")
            for n in f.get("notes", []):
                print(f"    {n['at']}  {n['text']}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
