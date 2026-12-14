"""ss gen <seeded type>: full-length takes of the accepted seeds (jazz, temple, universe).

    ss gen temple                              every accepted seed of temple
    ss gen temple temple.bnb.temple --takes 4  one seed, four passing takes
    ss gen temple --seconds 240 --dry-run      what would be rendered

Each accepted prompt seed is rendered by Stable Audio 3 (medium, on this Mac) as its samples were
(seed/render.py: the type's SA3 slate, cfg and negative), but at full length. A reference seed (a
recording) is rendered audio-to-audio from that recording, steered by its target's prompt.

    1. RENDER  seconds + 2*TRIM_S, trimmed at both ends (SA3 fades in and out); SA3 takes at most
               MAX_SECONDS. Take k uses SA3 seed k, so a take is reproducible.
    2. SHAPE   a type that loops (catalog playback.loop: temple, universe) is closed into a seamless
               loop with an equal-power crossfade of its playback crossfade; levelled.
    3. QC      qc(): no stretch heard as silence, not mostly sub-bass, no wild level swings, and for a
               loop a seam that doesn't jump. A failed take is kept (listen to why) and replaced
               with the next SA3 seed, up to --retries times.

Writes build/<type>/<seed stem>_<prompt hash>/:
    take_s<k>.wav    48 kHz / 24-bit, the full take
    take_s<k>.json   prompt, settings, metrics, qc
    report.json      the seed, how many takes passed
A new prompt gets a new folder, so earlier takes stay to compare with. Existing takes are reused.
"""

import json
import os
import tempfile

import numpy as np

from ..pack.catalog import TYPES
from .prompt import draft, sa3_prompt
from .render import DIT, STEPS, TRIM_S, measure, prompt_hash, settings
from .store import SeedStore, now

MAX_SECONDS = 380.0          # SA3 medium's longest render
DEFAULT_SECONDS = 300.0
INIT_NOISE = 0.6             # reference seeds: 0.5 stays close to the recording, 0.7 recomposes it

# QC limits for a full take (measure(): per-second level against the median, energy under 150 Hz)
MAX_QUIET_SHARE = 0.03       # seconds more than 15 dB under the median: heard as dropouts
MAX_LOW_SHARE = 0.6          # most of the energy under 150 Hz: inaudible on small speakers
MAX_RANGE_DB = 30.0          # loudest vs quietest second: a take that comes and goes
MAX_SEAM_DB = 3.0            # loop: level step across the seam (last second vs first)


def stem(seed_id):
    return seed_id.split(".", 1)[1].replace(".", "_")


def qc(x, fs, loop):
    """(metrics, problems) of a finished take."""
    m = measure(x, fs)
    n = len(x) / fs
    p = []
    if m.get("quiet_s", 0) > MAX_QUIET_SHARE * n:
        p.append(f"{m['quiet_s']} s near-silent (max {MAX_QUIET_SHARE * n:.0f})")
    if m.get("low_share", 0) > MAX_LOW_SHARE:
        p.append(f"{m['low_share']:.0%} of the energy under 150 Hz (max {MAX_LOW_SHARE:.0%})")
    if m.get("range_db", 0) > MAX_RANGE_DB:
        p.append(f"level swings {m['range_db']:.0f} dB (max {MAX_RANGE_DB:.0f})")
    if loop and len(x) > 2 * fs:
        def db(y):
            return 20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-9)
        m["seam_db"] = round(float(db(x[-fs:]) - db(x[:fs])), 1)
        if abs(m["seam_db"]) > MAX_SEAM_DB:
            p.append(f"loop seam steps {m['seam_db']:+.1f} dB (max {MAX_SEAM_DB:.0f})")
    return m, p


def _prompt_of(store, seed):
    """The text a seed is rendered from: its prompt, or (a reference without one) its target's draft."""
    return seed.get("prompt") or draft(store.type, seed.get("target"))


def _init_audio(store, seed, seconds, tmp):
    """A reference seed's recording, tiled with crossfades to the render length, as ./sa3 reads it."""
    from ..core import sa3
    from ..core.audio_io import FS, load_any
    from ..core.loop import chain
    path = store.file_path(seed.get("file") or "")
    if not path or not os.path.isfile(path):
        raise SystemExit(f"{seed['id']}: its recording is not in {store.files} (accept it again to download)")
    x = load_any(path)
    need, xf = int(seconds * FS), int(2 * FS)
    if len(x) <= xf:
        raise SystemExit(f"{seed['id']}: the recording is too short to render from")
    reps = int(np.ceil(need / (len(x) - xf))) + 1
    y = chain([x], [0] * reps, xf)[:need]
    out = os.path.join(tmp, "init.wav")
    sa3.write_init(y, out, FS)
    return out


def generate(store, seed, takes=3, seconds=DEFAULT_SECONDS, retries=3, gen=None, log=print, dry_run=False):
    """Renders a seed's takes until `takes` pass QC or the retries run out; returns the report."""
    from ..core import sa3
    from ..core.audio_io import FS, normalise, read_wav, write_wav24
    from ..core.loop import close_loop
    if seed.get("kind") == "adopted":
        log(f"  {seed['id']}: adopted (a finished track): it goes straight to variation, nothing to generate")
        return None
    if seconds + 2 * TRIM_S > MAX_SECONDS:
        raise SystemExit(f"--seconds {seconds:g}: SA3 renders at most {MAX_SECONDS - 2 * TRIM_S:g} s plus the trims")
    t = store.type
    playback = TYPES[t].get("playback", {})
    loop = bool(playback.get("loop"))
    xf_s = playback.get("crossfade_ms", 8000) / 1000.0
    prompt = _prompt_of(store, seed)
    text = sa3_prompt(t, prompt)
    h = prompt_hash(t, prompt)
    cfg, neg = settings(t)
    init = seed.get("kind") == "reference"
    out_dir = os.path.join("build", t, f"{stem(seed['id'])}_{h}")
    render_s = seconds + 2 * TRIM_S + (xf_s if loop else 0)
    if render_s > MAX_SECONDS:
        render_s = MAX_SECONDS
    model = sa3.model_tag(DIT, STEPS, cfg)
    log(f"  {seed['id']} -> {out_dir}/  ({takes} take(s) of {seconds:g} s, {'loop' if loop else 'one-shot'}, "
        f"{model}{', audio-to-audio' if init else ''})")
    if dry_run:
        log(f"    prompt: {text}")
        return None
    os.makedirs(out_dir, exist_ok=True)
    gen = gen or (lambda p, out, secs, k, init_wav=None: sa3.generate(
        p, out, secs, k, DIT, STEPS, cfg, neg, log=lambda *_: None,
        init_wav=init_wav, init_noise=INIT_NOISE if init_wav else None))

    def sidecar(k):
        return os.path.join(out_dir, f"take_s{k}.json")

    results, k = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        init_wav = _init_audio(store, seed, render_s, tmp) if init else None
        while sum(r["qc"]["pass"] for r in results) < takes and k < takes + retries:
            k += 1
            meta = None
            if os.path.isfile(sidecar(k)) and os.path.isfile(os.path.join(out_dir, f"take_s{k}.wav")):
                with open(sidecar(k)) as fh:
                    meta = json.load(fh)
                if meta.get("seconds_asked") != seconds or meta.get("model") != model:
                    meta = None
            if meta is None:
                log(f"    take {k}: rendering {render_s:g} s")
                raw = os.path.join(tmp, f"raw{k}.wav")
                gen(text, raw, render_s, k, init_wav) if init_wav else gen(text, raw, render_s, k)
                x = read_wav(raw)
                trim = int(TRIM_S * FS)
                x = x[trim:len(x) - trim]
                if loop:
                    xf = int(xf_s * FS)
                    x = close_loop(x, min(int(seconds * FS), len(x) - xf), xf)
                metrics, problems = qc(x, FS, loop)
                x = normalise(x)
                write_wav24(os.path.join(out_dir, f"take_s{k}.wav"), x)
                meta = dict(seed_id=seed["id"], type=t, take=k, sa3_seed=k, prompt=text, prompt_hash=h, model=model,
                            cfg=cfg, negative=neg, init=bool(init_wav), init_noise=INIT_NOISE if init_wav else None,
                            loop=loop, crossfade_s=xf_s if loop else None, seconds_asked=seconds,
                            seconds=round(len(x) / FS, 1), metrics=metrics,
                            qc=dict(pass_=not problems, problems=problems), at=now())
                meta["qc"]["pass"] = meta["qc"].pop("pass_")
                with open(sidecar(k), "w") as fh:
                    json.dump(meta, fh, indent=1, ensure_ascii=False)
            else:
                log(f"    take {k}: cached")
            log(f"    take {k}: {'pass' if meta['qc']['pass'] else 'FAIL: ' + '; '.join(meta['qc']['problems'])}")
            results.append(meta)
    passed = [r["take"] for r in results if r["qc"]["pass"]]
    report = dict(seed_id=seed["id"], type=t, name=seed.get("name"), target=seed.get("target"), kind=seed.get("kind"),
                  prompt_hash=h, model=model, loop=loop, seconds=seconds, takes_wanted=takes,
                  takes_rendered=len(results), takes_passed=len(passed), passed=passed,
                  status="ready" if len(passed) >= takes else ("partial" if passed else "failed"),
                  shippable=bool((seed.get("license") or {}).get("shippable")), at=now())
    with open(os.path.join(out_dir, "report.json"), "w") as fh:
        json.dump(report, fh, indent=1, ensure_ascii=False)
    log(f"    {report['status']}: {len(passed)}/{takes} passed ({len(results)} rendered)")
    return report


def add_args(ap):
    ap.add_argument("ids", nargs="*", help="accepted seed ids (default: every accepted seed)")
    ap.add_argument("--accepted", action="store_true", help="every accepted seed (what no ids means; explicit for soul)")
    ap.add_argument("--takes", type=int, default=3, help="passing takes wanted per seed")
    ap.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="length of a take (a loop's length)")
    ap.add_argument("--retries", type=int, default=3, help="extra SA3 seeds tried when takes fail QC")
    ap.add_argument("--dry-run", action="store_true")


def run(type_id, a):
    store = SeedStore(type_id)
    active = {s["id"]: s for s in store.seeds() if s["status"] == "active" and s.get("kind") != "adopted"}
    ids = a.ids or list(active)
    if not ids:
        print(f"{type_id}: no accepted prompt or recording seeds yet (accept candidates in ss portal or with "
              f"ss seed {type_id} accept)")
        return 1
    missing = [i for i in ids if i not in active]
    if missing:
        raise SystemExit(f"not accepted seeds of {type_id}: {missing}")
    reports = [generate(store, active[i], a.takes, a.seconds, a.retries, dry_run=a.dry_run) for i in ids]
    done = [r for r in reports if r]
    if done:
        print(f"{type_id}: " + ", ".join(f"{r['seed_id']} {r['takes_passed']}/{r['takes_wanted']}" for r in done))
    return 0 if all(r["status"] == "ready" for r in done) else 3


class SeededType:
    """`ss gen` / `ss deploy` for a type with a scout profile (core/types.py registers one per type)."""

    def __init__(self, name):
        self.name = name
        self.summary = f"{name}: Stable Audio 3 takes of the accepted seeds (ss seed {name}, ss portal)"

    def add_gen_args(self, ap):
        add_args(ap)

    def gen(self, args, ap):
        return run(self.name, args)

    def add_deploy_args(self, ap):
        pass

    def deploy(self, args, ap):
        print(f"{self.name}: deploy comes after variation and the test gate (not built yet); nothing deployed")
        return 1

    def list(self):
        store = SeedStore(self.name)
        for s in store.seeds():
            if s["status"] == "active":
                print(f"  {s['id']:46s} {s['kind']:9s} {s.get('name', '')}")


def _make(name):
    def cls():
        return SeededType(name)
    return cls


JazzType, TempleType, UniverseType = _make("jazz"), _make("temple"), _make("universe")
