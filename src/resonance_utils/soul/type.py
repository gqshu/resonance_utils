import glob
import itertools
import json
import os

from ..core.layout import type_dir
from ..core.types import SoundscapeType
from .plan import FORMS, LEADS, SoulParams, build_plan, track_id

TYPE = "soul"
REF_DEFAULT = "sources/soul/refs/*.fingerprint.json"


class SoulType(SoundscapeType):
    name = TYPE
    summary = "meditative chant ambient for relax/focus: Eleven Music plans, SA3 key variants of seed tracks"

    def add_gen_args(self, ap):
        s = ap.add_argument_group("full takes of accepted prompt or reference seeds (seed/gen.py): ss gen soul ID...")
        s.add_argument("ids", nargs="*", help="accepted soul seed ids (ss seed soul list)")
        s.add_argument("--accepted", action="store_true", help="every accepted prompt or recording seed")
        s.add_argument("--takes", type=int, default=3, help="passing takes wanted per seed")
        s.add_argument("--seconds", type=float, default=300.0, help="length of a take")
        ap.add_argument("--out", default="build", help="build root; tracks go to <out>/soul/<id>/")
        ap.add_argument("--form", default="wave_4m", choices=list(FORMS))
        ap.add_argument("--seed", type=int, nargs="+", default=[1])
        ap.add_argument("--lead", nargs="+", default=["chanting voices"], help=f"lead instrument(s), e.g. {LEADS}")
        ap.add_argument("--key-root", nargs="+", default=["Eb"])
        ap.add_argument("--bpm", type=float, nargs="+", default=[70.0])
        ap.add_argument("--pad", default="warm string pad")
        ap.add_argument("--ref", default=REF_DEFAULT, help="reference fingerprint(s) to score against (glob)")
        ap.add_argument("--dry-run", action="store_true", help="print plans and cost; call nothing")
        v = ap.add_argument_group("variants of a seed (SA3 audio-to-audio, local, free): --from-seed ID")
        v.add_argument("--from-seed", metavar="ID", help="seed id from sources/soul/seeds/manifest.json "
                       "(python -m resonance_utils.soul.seeds list)")
        v.add_argument("--key", nargs="+", help="target key roots of the minor key (default: the seed's)")
        v.add_argument("--sigma", type=float, nargs="+", default=[0.4],
                       help="SA3 init-noise level, 0.3-0.5: higher varies more (capped at 0.5: above it SA3 "
                            "trembles and the pace drifts)")
        v.add_argument("--take", type=int, nargs="+", default=[1], help="SA3 seed(s) per variant")
        v.add_argument("--cfg", type=float, default=3.0)
        v.add_argument("--retries", type=int, default=2, help="new SA3 takes after a pace-gate failure")
        v.add_argument("--excerpt", metavar="START:END", help="render only this span of the seed (seconds), "
                       "for quick exploration")

    def gen(self, args, ap):
        if args.ids or args.accepted:
            from ..seed.gen import run as seed_run
            return seed_run(TYPE, args)
        if args.from_seed:
            return self._vary(args)
        from ..instrument.el_music import CREDITS_PER_MIN, compose, plan_seconds
        combos = [SoulParams(seed=s, form=args.form, key_root=k, bpm=b, lead=l, pad=args.pad)
                  for s, l, k, b in itertools.product(args.seed, args.lead, args.key_root, args.bpm)]
        secs = sum(plan_seconds(build_plan(p)) for p in combos)
        print(f"{len(combos)} track(s), {secs / 60:.1f} min, ~{secs / 60 * CREDITS_PER_MIN:,.0f} credits "
              f"(cached requests are free)")
        refs = [(os.path.basename(r), json.load(open(r))) for r in sorted(glob.glob(args.ref))]
        for p in combos:
            tid = track_id(p)
            out = os.path.join(type_dir(args.out, TYPE), tid)
            plan = build_plan(p)
            print(f"\n{tid}")
            if args.dry_run:
                print(json.dumps(plan, indent=1) if len(combos) == 1 else "")
                compose(plan, p.seed, None, dry_run=True)
                continue
            os.makedirs(out, exist_ok=True)
            wav = os.path.join(out, tid + ".wav")
            meta = compose(plan, p.seed, wav)
            from .fingerprint import compare, fingerprint, load, print_compare
            fp = fingerprint(*load(wav))
            scores = {}
            for name, ref in refs:
                c = compare(fp, ref)
                scores[name] = c
                print(f"  vs {name}")
                print_compare(c)
            with open(os.path.join(out, "track.json"), "w") as fh:
                json.dump(dict(id=tid, params=p.as_dict(), compose=meta, fingerprint=fp, scores=scores), fh, indent=1)
        return 0

    def _vary(self, args):
        from . import seeds
        from .vary import VaryParams, semitones, spell, vary
        seed = seeds.get(args.from_seed)
        a, b = (float(v) for v in args.excerpt.split(":")) if args.excerpt else (0.0, 0.0)
        keys = args.key or [seed["key_root"]]
        combos = [VaryParams(seed["id"], k, sg, args.cfg, t, a, b)
                  for k, sg, t in itertools.product(keys, args.sigma, args.take)]
        dur = (b or seed["duration_s"]) - a
        print(f"{len(combos)} variant(s) of {seed['id']} ({seed['key_root']} {seed['mode']}, voices "
              f"{seed.get('voices') or '?'}), {dur:.0f} s each, ~{len(combos) * (dur / 12 + 60) / 60:.0f} min "
              f"on SA3 medium + scoring (more if the pace gate asks for retakes)")
        if args.dry_run:
            for p in combos:
                print(f"  {p.variant_id()}  ({semitones(seed['key_root'], p.key):+d} st)")
            return 0
        refs = [(os.path.basename(r), json.load(open(r))) for r in sorted(glob.glob(args.ref))]
        out_root = os.path.join(type_dir(args.out, TYPE), "vary")
        rows = []
        for p in combos:
            r = vary(p, out_root, refs, retries=args.retries)
            sc = next(iter(r["scores"].values()), None)
            fp = r["fingerprint"]
            rows.append(dict(id=r["id"], key=spell(p.key), sigma=p.sigma, take=r["final_take"],
                             key_landed=f"{r['key_landed']['root']} {r['key_landed']['mode']}", key_ok=r["key_ok"],
                             pace_ok=r["pace_ok"], retakes=len(r["attempts"]) - 1, tempo_bpm=fp["tempo_bpm"],
                             vs_seed=r["vs_seed"]["closeness"], vs_ref=sc and sc["closeness"],
                             tremolo_db=fp["tremolo_db"], warble_db=fp["warble_db"], lr_corr=fp["lr_corr"]))
        with open(os.path.join(out_root, f"summary_{seed['id']}.jsonl"), "a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(f"\n{'variant':20s} {'landed':9s} {'pace':6s} {'vs seed':>7s} {'vs ref':>6s} "
              f"{'trem':>5s} {'warb':>5s} {'LR':>5s}")
        for r in rows:
            print(f"{r['key'] + ' sigma ' + format(r['sigma'], 'g') + ' take ' + str(r['take']):20s} {r['key_landed']:9s}"
                  f"{'' if r['key_ok'] else '!'} {'ok' if r['pace_ok'] else 'FAST'}{'+' + str(r['retakes']) if r['retakes'] else '':3s}"
                  f" {r['vs_seed']:7.2f} {r['vs_ref'] or 0:6.2f} "
                  f"{r['tremolo_db']:5.2f} {r['warble_db']:5.2f} {r['lr_corr']:5.2f}")
        return 0

    def add_deploy_args(self, ap):
        from .pack import add_args
        add_args(ap)

    def deploy(self, args, ap):
        from .pack import run
        return run(args)                              # 1 = nothing to deploy, so `ss deploy all` goes on

    def list(self):
        print("forms: " + ", ".join(f"{k} ({sum(s for _, s, _ in v) / 60:g} min)" for k, v in FORMS.items()))
        print("leads: " + ", ".join(LEADS))
        print("defaults: " + json.dumps(SoulParams().as_dict()))
        from . import seeds
        print("seeds (ss gen soul --from-seed ID --key C Eb Gb --take 1 2):")
        for sd in seeds.load()["seeds"]:
            print(f"  {sd['id']:26s} {sd['key_root']} {sd['mode']}  {sd['duration_s']:.0f} s  "
                  f"{'shippable' if sd['shippable'] else 'explore only'}")
