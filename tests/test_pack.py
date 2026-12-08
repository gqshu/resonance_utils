import json
import os
import shutil

import numpy as np
import pytest

needs_afconvert = pytest.mark.skipif(shutil.which("afconvert") is None, reason="needs macOS afconvert")


def _wav(path, seconds=6.0, fade_in_s=0.0, sr=44100):
    import soundfile as sf
    t = np.arange(int(seconds * sr)) / sr
    x = 0.2 * np.sin(2 * np.pi * 220 * t)
    if fade_in_s:
        x[: int(fade_in_s * sr)] *= np.linspace(0, 1, int(fade_in_s * sr)) ** 3
    sf.write(path, np.stack([x, x], 1), sr, subtype="PCM_16")
    return str(path)


def test_profile_trims_a_fade_in():
    from resonance_utils.pack.profile import RATE, profile_samples
    t = np.arange(120 * RATE) / RATE
    x = 0.2 * np.sin(2 * np.pi * 220 * t)
    x[: 10 * RATE] *= np.linspace(0, 1, 10 * RATE) ** 3
    p = profile_samples(np.stack([x, x], 1))
    assert p["duration_frames"] == len(x)
    assert 6 * RATE < p["start_frame"] < 11 * RATE and p["end_frame"] == len(x)
    assert abs(p["body_db"] - 20 * np.log10(0.2 / np.sqrt(2))) < 0.2


def test_type_and_track_checks():
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import check_track, check_type
    for spec in TYPES.values():
        assert check_type(spec) == []
    meta = dict(variation={"scene": "ocean_distant", "swell_hz": 0.2}, duration_frames=100,
                span=dict(start_frame=0, end_frame=100), beat_grid=None)
    assert check_track(meta, TYPES["nature"]) == []
    assert check_track(dict(meta, variation={"scene": "desert"}), TYPES["nature"])
    assert check_track(dict(meta, variation={"mood": "x"}), TYPES["nature"])
    assert check_track(dict(meta, span=dict(start_frame=50, end_frame=200)), TYPES["nature"])
    assert check_track(dict(meta, beat_grid={"bpm": 120}), TYPES["nature"])


@needs_afconvert
def test_pack_round_trip(tmp_path):
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import PackWriter, validate
    src = _wav(tmp_path / "a.wav")
    out = str(tmp_path / "pack")
    lic = dict(source="test", shippable=True)
    with PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        m = w.add_track("nature", "nature.rain_soft.a", src, variation={"scene": "rain_soft"}, instance="rain_soft.a", license=lic)
        w.add_track("nature", "nature.ocean_distant.v0.0p2Hz", src, variation={"scene": "ocean_distant", "swell_hz": 0.2},
                    instance="ocean_distant.v0", loop=True, carriers_hz=[110, 220, 440], license=lic)
        man = w.finish()
    assert man["version"] == 1 and man["types"] == ["nature"]
    assert m["audio"] == "nature.rain_soft.a.m4a" and m["loudness"]["body_dba"] is not None
    assert validate(out) == []
    assert not os.path.exists(out + ".partial")
    # an .m4a with a profile is copied byte for byte and keeps the profile
    m4a = os.path.join(out, "tracks", "nature", "nature.rain_soft.a.m4a")
    p = dict(duration_frames=1000, body_db=-30.0, body_dba=-35.0, start_frame=0, end_frame=1000)
    with PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        shutil.copy(m4a, tmp_path / "copy.m4a")
        meta = w.add_track("nature", "nature.rain_soft.b", str(tmp_path / "copy.m4a"), variation={"scene": "rain_soft"},
                           instance="rain.b", profile=p, license=lic)
        man = w.finish()
    assert man["version"] == 2 and meta["loudness"]["body_db"] == -30.0
    with open(os.path.join(out, "tracks", "nature", "nature.rain_soft.b.m4a"), "rb") as a, open(tmp_path / "copy.m4a", "rb") as b:
        assert a.read() == b.read()
    # tampering is caught
    with open(os.path.join(out, "tracks", "nature", "nature.rain_soft.b.json"), "a") as fh:
        fh.write(" ")
    assert any("changed since packing" in p for p in validate(out))


@needs_afconvert
def test_failed_build_keeps_the_old_pack(tmp_path):
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import PackWriter, validate
    src = _wav(tmp_path / "a.wav")
    out = str(tmp_path / "pack")
    with PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        w.add_track("nature", "nature.rain_soft.a", src, variation={"scene": "rain_soft"}, instance="rain_soft.a",
                    license=dict(source="t", shippable=True))
        w.finish()
    with pytest.raises(SystemExit, match="not shippable"), PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        w.add_track("nature", "nature.rain_soft.x", src, variation={"scene": "rain_soft"}, instance="rain_soft.x",
                    license=dict(source="t", shippable=False))
    assert validate(out) == [] and not os.path.exists(out + ".partial")
    with pytest.raises(SystemExit, match="holds pack"):
        PackWriter(out, "other")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "f").write_text("x")
    with pytest.raises(SystemExit, match="no pack.json"):
        PackWriter(str(tmp_path / "junk"), "test")


@needs_afconvert
@needs_afconvert
def test_merge_keeps_other_tracks(tmp_path):
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import PackWriter, validate
    src = _wav(tmp_path / "a.wav")
    out = str(tmp_path / "packs" / "nature")
    lic = dict(source="t", shippable=True)

    def deploy(tid, merge=True):
        with PackWriter(out, "nature", merge=merge) as w:
            w.add_type(TYPES["nature"])
            w.add_track("nature", tid, src, variation={"scene": "rain_soft"}, instance=tid[7:], license=lic)
            return w.finish(), set(w.tracks)

    assert deploy("nature.rain_soft.a")[1] == {"nature.rain_soft.a"}
    man, ids = deploy("nature.rain_soft.b")
    assert ids == {"nature.rain_soft.a", "nature.rain_soft.b"} and man["version"] == 2
    man, ids = deploy("nature.rain_soft.b")                       # the same id again replaces it
    assert ids == {"nature.rain_soft.a", "nature.rain_soft.b"} and man["version"] == 3
    assert validate(out) == []
    assert deploy("nature.rain_soft.c", merge=False)[1] == {"nature.rain_soft.c"}
    assert sorted(os.listdir(os.path.join(out, "tracks", "nature"))) == ["nature.rain_soft.c.json", "nature.rain_soft.c.m4a"]


@needs_afconvert
def test_a_narrower_type_spec_drops_the_tracks_it_no_longer_allows(tmp_path):
    import copy

    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import PackWriter, validate
    src = _wav(tmp_path / "a.wav")
    out = str(tmp_path / "packs" / "nature")
    old = copy.deepcopy(TYPES["nature"])
    old["revision"] = 1
    old["dimensions"][0]["values"].insert(0, {"id": "rain", "label": {"en": "Rain"}})
    lic = dict(source="t", shippable=True)
    with PackWriter(out, "nature") as w:
        w.add_type(old)
        w.add_track("nature", "nature.rain.a", src, variation={"scene": "rain"}, instance="rain.a", license=lic)
        w.add_track("nature", "nature.river.a", src, variation={"scene": "river"}, instance="river.a", license=lic)
        w.finish()
    log = []
    with PackWriter(out, "nature", merge=True) as w:
        assert w.add_type(TYPES["nature"], log=log.append) == ["nature.rain.a"]
        w.finish()
        assert set(w.tracks) == {"nature.river.a"}
    assert "nature.rain.a" in log[0] and validate(out) == []
    assert sorted(os.listdir(os.path.join(out, "tracks", "nature"))) == ["nature.river.a.json", "nature.river.a.m4a"]


def _swell_loop(path, rate, depth_db, seconds=20.0, sr=48000, seed=0):
    """Stereo pink-ish noise with a loop-exact level swell at `rate` Hz."""
    import soundfile as sf
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    x = np.cumsum(rng.standard_normal((n, 2)), 0)
    x -= np.linspace(0, 1, n)[:, None] * (x[-1] - x[0])            # loop-closed random walk
    x = np.diff(np.vstack([x[-1:], x]), axis=0) * 0.5 + rng.standard_normal((n, 2)) * 0.02
    t = np.arange(n) / sr
    x *= (10 ** (-depth_db * (0.5 - 0.5 * np.cos(2 * np.pi * rate * t)) / 20))[:, None]
    x *= 0.1 / np.sqrt(np.mean(x ** 2))
    sf.write(path, x, sr, subtype="PCM_24")
    return str(path)


@needs_afconvert
def test_derive_flat_adds_a_swell_free_track_per_instance(tmp_path):
    from resonance_utils.nature.flat import derive, flat_id
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import PackWriter, validate
    out = str(tmp_path / "packs" / "nature")
    lic = dict(source="t", shippable=True)
    with PackWriter(out, "nature") as w:
        w.add_type(TYPES["nature"])
        for hz, tok, depth in ((0.1, "0p1", 8.0), (0.25, "0p25", 5.0)):
            src = _swell_loop(tmp_path / f"{tok}.wav", hz, depth)
            w.add_track("nature", f"nature.river.v1.{tok}Hz", src, encode=64, variation={"scene": "river", "swell_hz": hz},
                        instance="river.v1", loop=True, carriers_hz=[110, 220, 440], license=lic)
        w.finish()
    log = []
    with PackWriter(out, "nature", merge=True) as w:
        w.add_type(TYPES["nature"])
        added, refused = derive(w, out, log=log.append)
        w.finish()
    assert (added, refused) == (["river.v1"], []), log
    meta = json.load(open(os.path.join(out, "tracks", "nature", flat_id("river.v1") + ".json")))
    assert meta["variation"] == {"scene": "river", "swell_hz": 0} and meta["instance"] == "river.v1" and meta["loop"]
    assert meta["carriers_hz"] == [110, 220, 440]
    assert meta["derived"]["source"] in ("nature.river.v1.0p1Hz", "nature.river.v1.0p25Hz")
    assert max(meta["derived"]["screen"]["swell_excess_db"], meta["derived"]["screen"]["brightness_swell_excess_db"]) <= 0.75
    assert validate(out) == []
    with PackWriter(out, "nature", merge=True) as w:          # an instance that has one is left alone
        w.add_type(TYPES["nature"])
        assert derive(w, out, log=log.append) == ([], [])


def test_nature_and_transit_split_the_scenes():
    from resonance_utils.nature.gen import scenarios_for
    from resonance_utils.core.types import get
    from resonance_utils.pack.catalog import scenes_of, type_of_scene
    nature, transit = set(scenes_of("nature")), set(scenes_of("transit"))
    assert transit == {"train_smooth", "airplane", "car_night"}
    assert not nature & transit
    assert set(scenarios_for("transit")) == transit
    assert type_of_scene("airplane") == "transit" and type_of_scene("river") == "nature"
    assert get("transit").name == "transit"
