from ..core.types import SoundscapeType
from . import deploy as _deploy
from . import gen as _gen


class NatureType(SoundscapeType):
    """The ambience pipeline (bed, swell, tone, flat) for the `nature` type's scenes. TransitType runs
    the same pipeline for `transit`'s: the type only decides which scenes, where builds go
    (build/<type>/) and which pack they deploy into."""
    name = "nature"
    summary = "nature tracks: seamless texture loops with a baked 0.1-0.25 Hz swell (+ tone layer)"

    def add_gen_args(self, ap):
        _gen.add_args(ap)

    def gen(self, args, ap):
        args.type = self.name
        return _gen.run(args, ap)

    def add_deploy_args(self, ap):
        _deploy.add_args(ap)

    def deploy(self, args, ap):
        args.type = self.name
        return _deploy.run(args, ap)

    def list(self):
        _gen.list_scenarios(type_id=self.name)


class TransitType(NatureType):
    name = "transit"
    summary = "transit tracks (train, plane, car): the nature pipeline, for vehicles in motion"
