#!/usr/bin/env python3
"""ss: one command for every generator. Each generator builds tracks of one of the app's soundscape
types (nature, instrument, soul) and deploys them into that type's pack.

    ss list                              the generators
    ss list nature                       what a generator can build (scenarios, presets)
    ss gen nature rain_soft --tone       build into build/nature/<id>/   (ss gen <type> -h for options)
    ss gen instrument ...                build into build/instrument/<id>/
    ss gen soul --from-seed ID --key C   build into build/soul/vary/<id>/
    ss deploy nature                     ready builds -> deploy/packs/nature/ (the type's pack)
    ss deploy all                        every generator; deploy/packs/index.json lists the packs
    ss pack validate | show      the packs (ss pack -h)
    ss seed <type> scout | list | accept ...   seeds of a seeded type (jazz, temple, universe; ss seed -h)
    ss seed <type> render                    Stable Audio 3 samples of each prompt seed
    ss portal                    the factory's web page: every type's seeds, builds and pack; listen,
                                 rate, tag, accept, and start ss jobs (http://127.0.0.1:8770)
    ss jobs [ID]                 the jobs the portal ran, or one job's log
    ss lineage <type> [ID] | exclude ID... | include ID... | prune
                                 seed -> builds -> takes -> pack tracks; exclude anything with what came from it
"""

import argparse
import sys

from .core import types


def _type_or_exit(name):
    try:
        return types.get(name)
    except ImportError as e:
        sys.exit(f"soundscape type {name!r} needs extra dependencies ({e}); "
                 f"install them with: pip install -e '.[{name}]'")


def cmd_list(argv):
    if argv:
        _type_or_exit(argv[0]).list()
        return 0
    for n in types.names():
        try:
            print(f"{n:11s} {types.get(n).summary}")
        except ImportError as e:
            print(f"{n:11s} (unavailable: {e})")
    return 0


def _typed(cmd, argv, add, run):
    if not argv or argv[0] in ("-h", "--help"):
        print(f"usage: ss {cmd} <type> [options]   types: {', '.join(types.names())}")
        return 0 if argv else 2
    t = _type_or_exit(argv[0])
    ap = argparse.ArgumentParser(prog=f"ss {cmd} {t.name}",
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    getattr(t, add)(ap)
    return getattr(t, run)(ap.parse_args(argv[1:]), ap)


def cmd_deploy(argv):
    if argv and argv[0] == "all":
        rc = 0
        for n in types.names():
            try:
                t = types.get(n)
            except ImportError as e:
                print(f"--- {n}: skipped ({e})")
                continue
            print(f"--- {n}")
            ap = argparse.ArgumentParser(prog=f"ss deploy {n}")
            t.add_deploy_args(ap)
            a, _ = ap.parse_known_args(argv[1:])
            r = t.deploy(a, ap)
            rc = rc or (r if r not in (None, 1) else 0)      # 1 = nothing to deploy, not an error
        return rc
    return _typed("deploy", argv, "add_deploy_args", "deploy")


COMMANDS = {
    "list": cmd_list,
    "gen": lambda argv: _typed("gen", argv, "add_gen_args", "gen"),
    "deploy": cmd_deploy,
    "pack": lambda argv: __import__("resonance_utils.pack.cli", fromlist=["main"]).main(argv),
    "seed": lambda argv: __import__("resonance_utils.seed.cli", fromlist=["main"]).main(argv),
    "portal": lambda argv: __import__("resonance_utils.factory.portal", fromlist=["main"]).main(argv),
    "lineage": lambda argv: __import__("resonance_utils.factory.lineage", fromlist=["main"]).main(argv),
    "jobs": lambda argv: __import__("resonance_utils.factory.jobs", fromlist=["main"]).main(argv),
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    from .core.elevenlabs import load_dotenv
    load_dotenv()  # .env in the cwd: API key, SA3_DIR, cache paths (shell variables win)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        return 0 if not argv or argv[0] in ("-h", "--help") else 2
    return COMMANDS[argv[0]](argv[1:]) or 0


if __name__ == "__main__":
    sys.exit(main())
