"""The app's soundscape types (docs/soundscape_spec.md in the app repo, §2.3 and §4).

These are the *app's* types, which group interchangeable tracks. Each generator in
`core/types.REGISTRY` is named after the type it builds (nature, instrument, soul) and deploys into
that type's pack. The nap music is instrument (calm) too; its builder isn't in this repo yet.

Labels come from the app's strings (values/, values-zh/) so the setup screens read as before.
"""

SCHEMA = 1


def _v(id, en=None, zh=None):
    v = {"id": id}
    if en:
        v["label"] = {"en": en, **({"zh": zh} if zh else {})}
    return v


TYPES = {
    "nature": {
        "id": "nature",
        "revision": 1,
        "label": {"en": "Nature", "zh": "自然"},
        "layer": "bed",
        "dimensions": [
            {"id": "scene", "bound_by": "user", "values": [
                # recordings (no swell)
                _v("rain", "Rain", "雨声"),
                _v("ocean", "Ocean", "海浪"),
                _v("stream", "Stream", "溪流"),
                _v("forest", "Forest", "森林"),
                _v("snow", "Snowfall", "落雪"),
                # generated scenes (seamless loops, one per swell rate), in Power Nap's order
                _v("train_smooth", "Night Train", "夜行列车"),
                _v("airplane", "Night Flight", "云上夜航"),
                _v("car_night", "Night Drive", "深夜车程"),
                _v("ocean_distant", "Distant Shore", "远岸潮声"),
                _v("rain_soft", "Gentle Rain", "绵绵细雨"),
                _v("river", "Riverside", "河畔流水"),
                _v("wind_pines", "Pine Breeze", "松间清风"),
            ]},
            {"id": "swell_hz", "bound_by": "driver", "match": "nearest", "values": [0.1, 0.2, 0.25]},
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
