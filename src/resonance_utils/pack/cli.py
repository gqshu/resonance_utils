"""ss pack: the packs the app loads, one per soundscape type, in deploy/packs/<type>/.

    ss pack import-app [--assets DIR] [--packs deploy/packs]
                                         merge the audio the app bundles today into the nature and
                                         instrument packs (a one-time import)
    ss pack validate [DIR...]            check files, hashes, type specs and track meta (default: every pack)
    ss pack show DIR                     types, values and track counts

The generators add their own tracks: ss deploy nature | instrument | soul.
"""

import argparse
import glob
import json
import os
import sys
from collections import Counter

DEFAULT_ASSETS = "../resonance/app/src/main/assets"
DEFAULT_PACKS = "deploy/packs"


def main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "import-app":
        ap = argparse.ArgumentParser(prog="ss pack import-app")
        ap.add_argument("--assets", default=DEFAULT_ASSETS, help="the app's assets folder")
        ap.add_argument("--packs", default=DEFAULT_PACKS)
        a = ap.parse_args(rest)
        from .import_app import build
        from .writer import validate
        build(a.assets, a.packs)
        return max(_report(os.path.join(a.packs, t), validate(os.path.join(a.packs, t))) for t in ("nature", "instrument"))
    if cmd == "validate":
        from .writer import validate
        rc = 0
        for d in rest or sorted(os.path.dirname(p) for p in glob.glob(os.path.join(DEFAULT_PACKS, "*", "pack.json"))):
            rc = _report(d, validate(d)) or rc
        return rc
    if cmd == "show":
        return show(rest[0])
    print(__doc__)
    return 2


def _report(d, problems):
    for p in problems:
        print(f"  {d}: {p}")
    print(f"{d}: {'ok' if not problems else f'{len(problems)} problem(s)'}")
    return 1 if problems else 0


def show(d):
    man = json.load(open(os.path.join(d, "pack.json")))
    print(f"{man['id']} v{man['version']} (schema {man['schema']}, {man['generated_at']}), "
          f"{len(man['files'])} files, {sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB")
    metas = [json.load(open(os.path.join(d, f["path"]))) for f in man["files"]
             if f["path"].startswith("tracks/") and f["path"].endswith(".json")]
    for t in man["types"]:
        mt = [m for m in metas if m["type"] == t]
        print(f"  {t}: {len(mt)} tracks, {len({m['instance'] for m in mt})} instances")
        dims = sorted({k for m in mt for k in m["variation"]})
        for k in dims:
            c = Counter(m["variation"].get(k, "(any)") for m in mt)
            print(f"    {k}: " + ", ".join(f"{v} {n}" for v, n in sorted(c.items(), key=lambda x: str(x[0]))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
