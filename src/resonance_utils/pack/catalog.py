"""The app's soundscape types (docs/soundscape_spec.md in the app repo, §2.3 and §4).

These are the *app's* types, which group interchangeable tracks. Each generator in
`core/types.REGISTRY` is named after the type it builds (nature, transit, instrument, soul) and
deploys into that type's pack; nature and transit share one pipeline (nature/), each with its scenes. The nap music is instrument (calm) too; its builder isn't in this repo yet.

Labels come from the app's strings (values/, values-zh/) so the setup screens read as before.
"""

SCHEMA = 1


def _v(id, en=None, zh=None):
    v = {"id": id}
    if en:
        v["label"] = {"en": en, **({"zh": zh} if zh else {})}
    return v


# 0 is no swell (the flat bed): sessions without a swell driver fix it; a swell driver moves through
# the others.
SWELL_DIM = {"id": "swell_hz", "bound_by": "driver", "match": "nearest",
             "values": [{"id": 0, "label": {"en": "No swell", "zh": "无起伏"}}, 0.1, 0.2, 0.25]}

TYPES = {
    "nature": {
        "id": "nature",
        "revision": 3,
        "label": {"en": "Nature", "zh": "自然"},
        "layer": "bed",
        "dimensions": [
            # Revision 2 retired the downloaded recordings (rain, ocean, stream, forest, snow); revision 3
            # moved the vehicles (train_smooth, airplane, car_night) to `transit`. Old ids map in the app
            # (spec §5.1).
            {"id": "scene", "bound_by": "user", "values": [
                # generated scenes: seamless loops, in the setup screens' order
                _v("ocean_distant", "Distant Shore", "远岸潮声"),
                _v("rain_soft", "Gentle Rain", "绵绵细雨"),
                _v("river", "Riverside", "河畔流水"),
                _v("wind_pines", "Pine Breeze", "松间清风"),
            ]},
            SWELL_DIM,
        ],
        "playback": {"loop": True, "crossfade_ms": 8000},
    },
    "transit": {
        "id": "transit",
        "revision": 1,
        "label": {"en": "Transit", "zh": "旅途"},
        "layer": "bed",
        "dimensions": [
            # Built by the same pipeline as nature (nature/: bed, swell, tone, flat); split from it in
            # nature revision 3, so a session can offer nature without vehicles.
            {"id": "scene", "bound_by": "user", "values": [
                _v("train_smooth", "Night Train", "夜行列车"),
                _v("airplane", "Night Flight", "云上夜航"),
                _v("car_night", "Night Drive", "深夜车程"),
            ]},
            SWELL_DIM,
        ],
        "playback": {"loop": True, "crossfade_ms": 8000},
    },
    "instrument": {
        "id": "instrument",
        "revision": 1,
        "label": {"en": "Instrumental", "zh": "器乐"},
        "layer": "music",
        "dimensions": [
            {"id": "energy", "bound_by": "stage", "values": [_v("calm"), _v("rising")]},
        ],
        "playback": {"loop": False, "crossfade_ms": 12000},
    },
    "soul": {
        "id": "soul",
        "revision": 1,
        "label": {"en": "Soul"},
        "layer": "bed",
        "dimensions": [
            {"id": "key", "bound_by": "any",
             "values": [_v(k) for k in ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")]},
        ],
        "playback": {"loop": False, "crossfade_ms": 12000},
    },
}

BOUND_BY = {"user", "learner", "driver", "stage", "any"}


def scenes_of(type_id):
    """The `scene` values of a type, in catalog order ([] for a type without that dimension)."""
    return [v["id"] for d in TYPES[type_id]["dimensions"] if d["id"] == "scene" for v in d["values"]]


def type_of_scene(scene):
    """The type whose `scene` dimension has this value, or None."""
    return next((t for t in TYPES if scene in scenes_of(t)), None)
