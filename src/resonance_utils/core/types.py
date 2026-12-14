"""The generator contract and registry.

A generator builds the tracks of one of the app's soundscape types (pack/catalog.py) and is named
after it: nature, transit, instrument, soul (nature and transit share one pipeline). It is a self-contained pipeline (generate, QA, deploy) behind
four hooks, registered by import path and loaded lazily, so its heavy dependencies (librosa,
rubberband, ...) are only imported when it is used.

    class MyType(SoundscapeType):
        name = "mytype"
        summary = "one line for `ss list`"
        def add_gen_args(self, ap): ...
        def gen(self, args, ap): ...        -> exit code; writes build/<type>/<id>/
        def add_deploy_args(self, ap): ...
        def deploy(self, args, ap): ...     -> exit code; adds its tracks to deploy/packs/<type>/
        def list(self): ...                 prints what can be generated
"""

import importlib

REGISTRY = {
    "nature": "resonance_utils.nature.type:NatureType",
    "transit": "resonance_utils.nature.type:TransitType",
    "instrument": "resonance_utils.instrument.type:InstrumentType",
    "soul": "resonance_utils.soul.type:SoulType",
    # the seeded types (seed/): Stable Audio 3 takes of their accepted seeds
    "jazz": "resonance_utils.seed.gen:JazzType",
    "temple": "resonance_utils.seed.gen:TempleType",
    "universe": "resonance_utils.seed.gen:UniverseType",
}


class SoundscapeType:
    name = ""
    summary = ""

    def add_gen_args(self, ap):
        raise NotImplementedError

    def gen(self, args, ap):
        raise NotImplementedError

    def add_deploy_args(self, ap):
        raise NotImplementedError

    def deploy(self, args, ap):
        raise NotImplementedError

    def list(self):
        raise NotImplementedError


def names():
    return list(REGISTRY)


def get(name):
    if name not in REGISTRY:
        raise KeyError(f"unknown soundscape type {name!r}; choose from {names()}")
    mod, cls = REGISTRY[name].split(":")
    return getattr(importlib.import_module(mod), cls)()
