"""Swell-free (flat) tracks for the nature and transit packs: `swell_hz` 0, for sessions without a swell driver.

A new build has its own flat bed (`<scenario>_flat.wav`, the conditioned bed before the swell and the
tone), which `ss deploy nature` adds. The loops already in the pack whose builds are gone get one
derived here (`ss deploy nature --derive-flat`): each of the instance's 0.1 and 0.25 Hz loops is
conditioned the way a raw take is (bed.condition: its slow level divided out band by band, loop-safe)
and screened again, and the one that passes with the fewest transients becomes the instance's flat
track. Its soft tone layer is flattened with it and stays in. An instance where neither passes gets no
flat track, and the reason is printed.
"""

import os
import tempfile

from ..core.audio_io import load_any, write_wav24
from . import bed

SOURCES = (0.25, 0.1)          # the shallowest swell first: least to undo


def flat_id(instance, type_id="nature"):
    return f"{type_id}.{instance}.flat"


def screen_flat(y):
    """(passes, measures) for a conditioned loop, by the bed screen's own limits."""
    r = bed.screen(y)
    T = bed.THRESH
    m = dict(swell_excess_db=r["swell_excess_db"], brightness_swell_excess_db=r["brightness_swell_excess_db"],
             transients_excess_per_min=r["transients_excess_per_min"])
    ok = (max(m["swell_excess_db"], m["brightness_swell_excess_db"]) <= T["swell_after_max_db"]
          and m["transients_excess_per_min"] <= T["transient_max_per_min"])
    return ok, m


def derive(w, pack_dir, kbps=64, only=None, log=print, type_id="nature"):
    """Add a derived flat track to every instance in the writer `w` (the nature pack at pack_dir,
    merged) that has swell loops and no flat track. Returns (added, refused) instance lists."""
    by_instance = {}
    for m in w.tracks.values():
        if m["type"] == type_id:
            by_instance.setdefault(m["instance"], []).append(m)
    added, refused = [], []
    for inst, tracks in sorted(by_instance.items()):
        if only and inst.split(".")[0] not in only:
            continue
        if any(t["variation"].get("swell_hz") == 0 for t in tracks):
            continue
        loops = {t["variation"].get("swell_hz"): t for t in tracks}
        best, tried = None, []
        for hz in SOURCES:
            src = loops.get(hz)
            if src is None:
                continue
            y = bed.condition(load_any(os.path.join(pack_dir, "tracks", type_id, src["audio"])))
            ok, m = screen_flat(y)
            tried.append((hz, m))
            if ok and (best is None or m["transients_excess_per_min"] < best[2]["transients_excess_per_min"]):
                best = (src, y, m)
        if best is None:
            refused.append(inst)
            log(f"  REFUSE {inst}: no loop flattens within the screen's limits (swell "
                f"{bed.THRESH['swell_after_max_db']:g} dB, transients {bed.THRESH['transient_max_per_min']:g}/min): "
                + "; ".join(f"{hz:g} Hz -> swell {m['swell_excess_db']:+.2f} / {m['brightness_swell_excess_db']:+.2f} dB, "
                            f"transients {m['transients_excess_per_min']:+.1f}/min" for hz, m in tried))
            continue
        src, y, m = best
        with tempfile.TemporaryDirectory() as d:
            wav = os.path.join(d, "flat.wav")
            write_wav24(wav, y)
            w.add_track(type_id, flat_id(inst, type_id), wav, encode=kbps,
                        variation={"scene": src["variation"]["scene"], "swell_hz": 0},
                        instance=inst, loop=True, carriers_hz=src.get("carriers_hz"),
                        license=dict(src["license"], source=f"derived flat from {src['id']} (bed.condition)"),
                        extra=dict(derived=dict(source=src["id"], method="bed.condition", screen=m)))
        added.append(inst)
        log(f"  FLAT   {inst} from {src['id'].rsplit('.', 1)[-1]}: swell {m['swell_excess_db']:+.2f} / "
            f"{m['brightness_swell_excess_db']:+.2f} dB, transients {m['transients_excess_per_min']:+.1f}/min")
    return added, refused
