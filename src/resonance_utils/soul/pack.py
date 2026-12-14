"""ss deploy soul: every full-length variant in build/soul/vary/ into the soul pack
(deploy/packs/soul/), encoded for the app.

    ss deploy soul                       refuses variants of a seed that isn't shippable
    ss deploy soul --allow-unshippable   an exploration pack (never ship it)
    ss deploy soul --clean               start the pack from these variants only

Each variant is one track: type `soul`, variation {key}, instance = the variant. Excerpts
(`--excerpt` renders) and variants whose key or pace check failed are left out.
"""

import argparse
import glob
import json
import os

from ..pack.catalog import TYPES
from ..pack.writer import PackWriter, validate
from . import seeds
from .vary import spell


def variants(build_root):
    from ..factory.lineage import index, is_excluded
    idx = index("soul")
    out, skipped = [], []
    for path in sorted(glob.glob(os.path.join(build_root, "soul", "vary", "*", "variant.json"))):
        with open(path) as fh:
            v = json.load(fh)
        wav = os.path.join(os.path.dirname(path), v["id"] + ".wav")
        bid = f"soul.build.vary.{v['id']}"
        why = is_excluded("soul", f"{bid}#{v['id']}", bid, idx=idx)
        if why:
            skipped.append(f"{v['id']}: excluded ({why})")
        elif not any(s["id"] == v["seed"] for s in seeds.load()["seeds"]):
            skipped.append(f"{v['id']}: its seed {v['seed']!r} is not an accepted soul seed")
        elif v["params"].get("end_s"):
            skipped.append(f"{v['id']}: an excerpt")
        elif not (v.get("key_ok") and v.get("pace_ok")):
            skipped.append(f"{v['id']}: key ok {v.get('key_ok')}, pace ok {v.get('pace_ok')}")
        elif not os.path.exists(wav):
            skipped.append(f"{v['id']}: no audio")
        else:
            out.append((v, wav))
    return out, skipped


def add_args(ap):
    ap.add_argument("--build", default="build")
    ap.add_argument("--packs", default="deploy/packs", help="packs root (writes <packs>/soul/)")
    ap.add_argument("--clean", action="store_true", help="drop the tracks already in the pack")
    ap.add_argument("--kbps", type=int, default=96)
    ap.add_argument("--allow-unshippable", action="store_true",
                    help="include variants of seeds made without a commercial licence (exploration only)")


def run(a, log=print):
    found, skipped = variants(a.build)
    for s in skipped:
        log(f"  skipped {s}")
    if not found:
        log("ss deploy soul: no finished variants in build/soul/vary/")
        return 1
    out = os.path.join(a.packs, "soul")
    with PackWriter(out, "soul", merge=not a.clean, allow_unshippable=a.allow_unshippable) as w:
        w.add_type(TYPES["soul"])
        for v, wav in found:
            _add(w, v, wav, a.kbps, log)
        man = w.finish()
    problems = validate(out)
    log(f"soul pack v{man['version']}: {len(found)} tracks, "
        f"{sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB -> {out}"
        + ("" if not problems else f"; {len(problems)} problem(s): " + "; ".join(problems)))
    return 1 if problems else 0


def _add(w, v, wav, kbps, log):
    seed = seeds.get(v["seed"])
    tid = "soul." + v["id"].replace(".", "p")
    log(f"  {tid}")
    w.add_track("soul", tid, wav, encode=kbps, variation={"key": spell(v["key_target"])},
                instance=v["id"], loop=False,
                license=dict(source=f"soul seed {seed['id']} ({seed['source']}), Stable Audio 3 audio-to-audio",
                             shippable=bool(seed["shippable"])),
                extra=dict(seed=seed["id"], voices=seed.get("voices"),
                           lineage=dict(seed=seed["record_id"], build=f"soul.build.vary.{v['id']}",
                                        take=f"soul.build.vary.{v['id']}#{v['id']}")))


def main(argv):
    ap = argparse.ArgumentParser(prog="ss deploy soul", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(ap)
    return run(ap.parse_args(argv))
