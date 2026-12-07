"""ss deploy instrument: ready instrument beds into the instrument pack (deploy/packs/instrument/).

    ss deploy instrument                         every ready bed that passes the QA gate
    ss deploy instrument keys_d118 piano_g122    only these (batch names or bed ids)
    ss deploy instrument --allow-qa-fail ...     also beds whose lever_compatible tag is false
    ss deploy instrument --allow-unshippable     also beds with Eleven Music in them (see below)
    ss deploy instrument --clean                 start the pack from these beds only

A bed is ready when its manifest says built (and it is not a reference-only folder), every stem
and sidecar exists, and every stem's sha256 matches the manifest. The QA gate is the plan's
`lever_compatible` tag (§9); with --allow-qa-fail a failing bed is deployed and keeps its failed
checks in its track meta. Nothing in build/ is modified.

Each bed is one track, its final mix (the one QA measured): type instrument, energy `rising`, played
once from start to end (the tempo ramp and the arc are baked in). It has no beat grid: its tempo
ramps, so the app's tempo-locked AM can't follow it yet. Beds with Eleven Music output are not
shippable until the ElevenLabs plan is confirmed in writing to cover in-app streaming of modified
tracks; they need --allow-unshippable.
"""

import glob
import json
import os

from ..core.deploy import sha256
from ..core.layout import type_dir

TYPE = "instrument"
SIDECARS = ("tempo_map.json", "arc.json", "chords.json")


def batch_names(build):
    """{bed_id: name} from every batch summary in the build folder."""
    names = {}
    for p in glob.glob(os.path.join(build, "batch_*.json")):
        try:
            for r in json.load(open(p)):
                if r.get("bed_id"):
                    names[r["bed_id"]] = r["name"]
        except (OSError, ValueError):
            pass
    return names


def check_ready(bdir):
    mp = os.path.join(bdir, "manifest.json")
    if not os.path.exists(mp):
        raise ValueError("no manifest.json (never built)")
    m = json.load(open(mp))
    if m.get("kind") == "reference":
        raise ValueError("reference mix only (no hybrid render)")
    if not m.get("built"):
        raise ValueError("last build failed")
    for k, s in m["stems"].items():
        p = os.path.join(bdir, s["path"])
        if not os.path.exists(p):
            raise ValueError(f"missing {s['path']}")
        if sha256(p) != s["sha256"]:
            raise ValueError(f"{s['path']} changed since the build (sha256 mismatch)")
    missing = [f for f in SIDECARS + ("qa_report.json", "preview_mix.wav") if not os.path.exists(os.path.join(bdir, f))]
    if missing:
        raise ValueError("missing " + ", ".join(missing))
    return m, json.load(open(os.path.join(bdir, "qa_report.json")))


def add_bed(w, bid, name, bdir, m, q, kbps):
    sections = None
    ap = os.path.join(bdir, "ai_analysis.json")
    if os.path.exists(ap):
        with open(ap) as fh:
            sections = [{k: s[k] for k in ("name", "role", "start_s", "end_s")} for s in json.load(fh).get("sections") or []]
    with open(os.path.join(bdir, "arc.json")) as fh:
        arc = json.load(fh)
    p = m["params"]
    ai = bool(m.get("ai_generated", False))
    failed = [k for k, v in q["checks"].items() if not v]
    tid = "instrument.rising." + name.replace(".", "-")
    w.add_track("instrument", tid, os.path.join(bdir, "preview_mix.wav"), encode=kbps, variation={"energy": "rising"},
                instance=name, loop=False,
                license=dict(source=f"instrument generator: bed {bid}" + (", contains Eleven Music output" if ai else ""),
                             shippable=not ai, ai_generated=ai, licence=m.get("licence")),
                extra=dict(key=f"{p['key_root']} {p['mode']}", tempo=m["tempo"], phases_s=arc["phases"],
                           sections=sections, build=dict(bed_id=bid, params=p, generator=m.get("generator"),
                                                         qa_failed=failed, qa_provisional=q.get("provisional", True))))
    return tid, failed


def add_args(ap):
    ap.add_argument("beds", nargs="*", help="batch names or bed ids (default: every ready bed)")
    ap.add_argument("--build", default="build", help="build root (reads build/instrument/)")
    ap.add_argument("--packs", default="deploy/packs", help="packs root (writes <packs>/instrument/)")
    ap.add_argument("--allow-qa-fail", action="store_true",
                    help="also deploy beds whose lever_compatible tag is false (their failed checks are recorded)")
    ap.add_argument("--allow-unshippable", action="store_true", help="also beds with Eleven Music output")
    ap.add_argument("--kbps", type=int, default=96)
    ap.add_argument("--clean", action="store_true", help="drop the tracks already in the pack")


def run(a, ap=None):
    build = type_dir(a.build, TYPE)
    if not os.path.isdir(build):
        print(f"  no instrument beds in {build}/")
        return 1
    names = batch_names(build)
    by_name = {v: k for k, v in names.items()}
    all_ids = sorted(d for d in os.listdir(build) if os.path.isfile(os.path.join(build, d, "manifest.json")))
    want = [by_name.get(b, b) for b in a.beds] if a.beds else all_ids
    ready, skipped = [], {}
    for bid in want:
        label = names.get(bid, bid)
        try:
            m, q = check_ready(os.path.join(build, bid))
        except (ValueError, OSError) as e:
            skipped[label] = str(e)
            continue
        if not q["tags"].get("lever_compatible") and not a.allow_qa_fail:
            failed = [k for k, v in q["checks"].items() if not v]
            skipped[label] = f"QA gate: lever_compatible is false (failed: {', '.join(failed)}); --allow-qa-fail to ship"
            continue
        ready.append((bid, label, m, q))
    for k, why in skipped.items():
        print(f"  SKIP   {k:<14s} {why}")
    if not ready:
        print("  nothing ready to deploy")
        return 1
    from ..pack.catalog import TYPES
    from ..pack.writer import PackWriter, validate
    out = os.path.join(a.packs, TYPE)
    with PackWriter(out, TYPE, merge=not a.clean, allow_unshippable=a.allow_unshippable) as w:
        w.add_type(TYPES[TYPE])
        for bid, name, m, q in ready:
            tid, failed = add_bed(w, bid, name, os.path.join(build, bid), m, q, a.kbps)
            flag = f"  (QA failed: {', '.join(failed)})" if failed else ""
            print(f"  DEPLOY {name:<14s} {m['params']['key_root']} {m['params']['mode']}, "
                  f"{m['tempo']['entry_bpm']:.0f}->{m['tempo']['plateau_bpm']:g} BPM -> {tid}{flag}")
        man = w.finish()
    problems = validate(out)
    print(f"instrument pack v{man['version']}: {len(w.tracks)} tracks, "
          f"{sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB -> {out}"
          + ("" if not problems else f"; {len(problems)} problem(s): " + "; ".join(problems)))
    return 1 if problems else 0
