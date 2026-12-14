"""ss deploy nature: every ready nature build into the nature pack (deploy/packs/nature/), one track
per swell rate, for the app.

    ss deploy nature                            every ready scenario in build/nature/
    ss deploy nature car_night rain_soft        only these
    ss deploy nature cabin --scene train_smooth a build whose name isn't a catalog scene
    ss deploy nature --clean                    start the pack from these builds only
    ss deploy nature --derive-flat              add a flat track to the pack's instances that have none

A scenario is ready when its report.json says built, every listed output and its JSON exist,
every output's QA says the EEG band is clean, and the outputs agree on loop length and carriers.
Anything else is skipped with the reason. Nothing in build/ is modified.

Each build is one instance of its scene (`<scene>.b<hash>`, the hash of its audio), with one track per
swell rate: variation {scene, swell_hz}, seamless (`loop`), the carriers it is safe with, and the swell's
trough times (switch tracks there). Its flat bed (`<scenario>_flat.wav`) is the instance's swell-free
track, swell_hz 0, for sessions without a swell driver (flat.py derives one for older loops). Tracks already in the pack stay unless --clean; deploying the same
build again replaces its tracks.
"""

import argparse
import csv
import json
import os
import sys

from ..core.deploy import sha256
from ..core.layout import type_dir

TYPE = "nature"          # the default; `ss deploy transit` sets a.type


def wave_marks(csv_path):
    """Trough and crest times (s) of the swell, from the envelope CSV. Troughs are where the
    wave phase wraps (envelope 0): the app should switch rates or scenarios there."""
    t, ph, env = [], [], []
    with open(csv_path) as fh:
        for row in csv.DictReader(fh):
            t.append(float(row["time_s"]))
            ph.append(float(row["wave_phase"]))
            env.append(float(row["envelope_0to1"]))
    troughs = [t[0]] + [t[i] for i in range(1, len(t)) if ph[i] < ph[i - 1]]
    bounds = [i for i in range(len(t)) if i == 0 or ph[i] < ph[i - 1]] + [len(t)]
    crests = [t[max(range(a, b), key=lambda i: env[i])] for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    return [round(v, 3) for v in troughs], [round(v, 3) for v in crests]


def check_ready(sdir, name):
    """Returns (report, outputs) for a ready scenario, or raises ValueError(reason)."""
    rp = os.path.join(sdir, "report.json")
    if not os.path.exists(rp):
        raise ValueError("no report.json (never built)")
    with open(rp) as fh:
        rep = json.load(fh)
    if not rep.get("built"):
        raise ValueError(rep.get("error") or "last build failed")
    if not rep.get("outputs"):
        raise ValueError("report lists no outputs")
    outs = []
    for wav in rep["outputs"]:
        base = os.path.splitext(wav)[0]
        paths = {k: os.path.join(sdir, base + suf) for k, suf in
                 (("wav", ".wav"), ("json", ".json"), ("envelope", "_envelope.csv"))}
        missing = [os.path.basename(p) for p in paths.values() if not os.path.exists(p)]
        if missing:
            raise ValueError("missing " + ", ".join(missing))
        with open(paths["json"]) as fh:
            meta = json.load(fh)
        if str(meta.get("qa", {}).get("eeg_band_clean")) != "True":
            raise ValueError(f"{wav}: QA says the EEG band is not clean")
        outs.append((paths, meta))
    for _, m in outs:
        if "carriers_hz" not in m:
            raise ValueError("built before multi-carrier support; rebuild with ss gen nature")
        m["carriers_hz"] = tuple(m["carriers_hz"])
    for key in ("loop_s", "carriers_hz", "fs"):
        if len({m[key] for _, m in outs}) > 1:
            raise ValueError(f"outputs disagree on {key} (stale files from an older build?)")
    if abs(outs[0][1]["loop_s"] - rep.get("loop_s", outs[0][1]["loop_s"])) > 1e-6:
        raise ValueError("outputs are from an older build than report.json")
    flat = os.path.join(sdir, f"{name}_flat.wav")
    return rep, outs, (flat if os.path.exists(flat) else None)


ENGINE_SUFFIXES = ("_sa3", "_ref")


def scene_of(name, override=None):
    if override:
        return override
    for suf in ENGINE_SUFFIXES:
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def rate_token(hz):
    return f"{hz:g}".replace(".", "p")


def add_scenario(w, name, scene, rep, outs, kbps, log=print, flat=None, type_id=TYPE):
    """One instance of `scene`: a track per swell rate, and the flat bed (swell_hz 0) if there is one."""
    outs = sorted(outs, key=lambda o: o[1]["swell"]["rate_hz"])
    instance = f"{scene}.b{sha256(outs[0][0]['wav'])[:6]}"
    for paths, meta in outs:
        hz = meta["swell"]["rate_hz"]
        troughs, _ = wave_marks(paths["envelope"])
        tid = f"{type_id}.{instance}.{rate_token(hz)}Hz"
        w.add_track(type_id, tid, paths["wav"], encode=kbps, variation={"scene": scene, "swell_hz": hz},
                    instance=instance, loop=True, carriers_hz=list(meta["carriers_hz"]), troughs_s=troughs,
                    license=dict(source=f"nature generator: {name}, {rep.get('model')}", shippable=True),
                    extra=dict(build=dict(scenario=name, swell=meta["swell"], tone=meta.get("tone") is not None,
                                          qa=meta.get("qa", {}))))
    if flat:
        w.add_track(type_id, f"{type_id}.{instance}.flat", flat, encode=kbps, variation={"scene": scene, "swell_hz": 0},
                    instance=instance, loop=True,
                    license=dict(source=f"nature generator: {name}, {rep.get('model')} (flat bed)", shippable=True),
                    extra=dict(build=dict(scenario=name, flat=True)))
    log(f"  DEPLOY {name:<16s} as {instance}: {len(outs)} rates{' + flat' if flat else ''}, "
        f"{outs[0][1]['loop_s']:g} s loops")
    return instance


def add_args(ap):
    ap.add_argument("scenarios", nargs="*", help="scenario names (default: every ready one)")
    ap.add_argument("--build", default="build", help="build root (default build/; reads build/nature/)")
    ap.add_argument("--packs", default="deploy/packs", help="packs root (writes <packs>/nature/)")
    ap.add_argument("--scene", help="the catalog scene for a build whose name isn't one (one scenario only)")
    ap.add_argument("--kbps", type=int, help="AAC bitrate (default 96; 64 with --derive-flat, as the imported loops)")
    ap.add_argument("--clean", action="store_true", help="drop the tracks already in the pack")
    ap.add_argument("--derive-flat", action="store_true",
                    help="no builds: add a flat track (derived from its loops) to each instance in the pack "
                         "that has none; scenario names limit it to those scenes")


def run(a, ap=None):
    from ..pack.catalog import TYPES
    from ..pack.writer import PackWriter, validate
    t = getattr(a, "type", None) or TYPE
    if a.derive_flat:
        return run_derive_flat(a, t)
    build = type_dir(a.build, t)
    names = a.scenarios
    if not names and os.path.isdir(build):
        names = sorted(d for d in os.listdir(build) if os.path.isfile(os.path.join(build, d, "report.json")))
    if not names:
        print(f"  no built {t} scenarios in {build}/")
        return 1
    if a.scene and len(names) != 1:
        sys.exit("--scene names the scene of one scenario: give exactly one")
    scenes = {v["id"] for d in TYPES[t]["dimensions"] if d["id"] == "scene" for v in d["values"]}
    ready, skipped = [], {}
    from ..factory.lineage import index, is_excluded
    idx = index(t)
    for name in names:
        scene = scene_of(name, a.scene)
        why = is_excluded(t, f"{t}.build.{name}", idx=idx)
        if why:
            skipped[name] = f"excluded ({why})"
            continue
        if scene not in scenes:
            skipped[name] = f"scene {scene!r} is not a {t} scene (pack/catalog.py); add it or pass --scene"
            continue
        try:
            ready.append((name, scene) + check_ready(os.path.join(build, name), name))
        except (ValueError, OSError) as e:
            skipped[name] = str(e)
    for name, why in skipped.items():
        print(f"  SKIP   {name:<16s} {why}")
    if not ready:
        print("  nothing ready to deploy")
        return 1
    out = os.path.join(a.packs, t)
    with PackWriter(out, t, merge=not a.clean) as w:
        w.add_type(TYPES[t])
        for name, scene, rep, outs, flat in ready:
            add_scenario(w, name, scene, rep, outs, a.kbps or 96, flat=flat, type_id=t)
        man = w.finish()
    problems = validate(out)
    print(f"{t} pack v{man['version']}: {len(w.tracks)} tracks, "
          f"{sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB -> {out}"
          + ("" if not problems else f"; {len(problems)} problem(s): " + "; ".join(problems)))
    return 1 if problems else 0


def run_derive_flat(a, t=TYPE):
    from ..pack.catalog import TYPES
    from ..pack.writer import PackWriter, validate
    from .flat import derive
    out = os.path.join(a.packs, t)
    if not os.path.isfile(os.path.join(out, "pack.json")):
        sys.exit(f"no {t} pack in {out}/")
    with PackWriter(out, t, merge=True) as w:
        w.add_type(TYPES[t])
        added, refused = derive(w, out, kbps=a.kbps or 64, only=set(a.scenarios) or None, type_id=t)
        man = w.finish()
    problems = validate(out)
    print(f"{t} pack v{man['version']}: {len(added)} flat track(s) added, {len(refused)} refused, "
          f"{len(w.tracks)} tracks, {sum(f['bytes'] for f in man['files']) / 1e6:.1f} MB"
          + ("" if not problems else f"; {len(problems)} problem(s): " + "; ".join(problems)))
    return 1 if problems or refused else 0


def main(argv=None):
    """`python -m resonance_utils.nature.deploy`: same as `ss deploy nature`."""
    ap = argparse.ArgumentParser(prog="ss deploy nature", description=__doc__.split("\n\n")[0])
    add_args(ap)
    return run(ap.parse_args(argv), ap)


if __name__ == "__main__":
    sys.exit(main())
