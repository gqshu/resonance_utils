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


def test_base_names():
    from resonance_utils.pack.import_app import NAP_LOOP, scene_for_file, slug
    assert scene_for_file("donrain-lluvia-relajante-rain-2.m4a") == "rain"
    assert scene_for_file("dragon-studio-river-sounds-2.m4a") == "stream"        # river is a stream keyword
    assert scene_for_file("rain-on-forest-trees.m4a") == "rain"                  # first match wins
    assert scene_for_file("crickets.m4a") is None
    assert slug("Prem_Adhikary-Ocean Waves.m4a") == "prem-adhikary-ocean-waves"
    m = NAP_LOOP.match("train_smooth_v2_0p25Hz.m4a")
    assert m.groups() == ("train_smooth", "2", "0p25")
    assert NAP_LOOP.match("wind_pines_0p1Hz.m4a").groups() == ("wind_pines", None, "0p1")


def test_type_and_track_checks():
    from resonance_utils.pack.catalog import TYPES
    from resonance_utils.pack.writer import check_track, check_type
    for spec in TYPES.values():
        assert check_type(spec) == []
    meta = dict(variation={"scene": "airplane", "swell_hz": 0.2}, duration_frames=100,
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
        m = w.add_track("nature", "nature.rain.a", src, variation={"scene": "rain"}, instance="rain.a", license=lic)
        w.add_track("nature", "nature.airplane.v0.0p2Hz", src, variation={"scene": "airplane", "swell_hz": 0.2},
                    instance="airplane.v0", loop=True, carriers_hz=[110, 220, 440], license=lic)
        man = w.finish()
    assert man["version"] == 1 and man["types"] == ["nature"]
    assert m["audio"] == "nature.rain.a.m4a" and m["loudness"]["body_dba"] is not None
    assert validate(out) == []
    assert not os.path.exists(out + ".partial")
    # an .m4a with a profile is copied byte for byte and keeps the profile
    m4a = os.path.join(out, "tracks", "nature", "nature.rain.a.m4a")
    p = dict(duration_frames=1000, body_db=-30.0, body_dba=-35.0, start_frame=0, end_frame=1000)
    with PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        shutil.copy(m4a, tmp_path / "copy.m4a")
        meta = w.add_track("nature", "nature.rain.b", str(tmp_path / "copy.m4a"), variation={"scene": "rain"},
                           instance="rain.b", profile=p, license=lic)
        man = w.finish()
    assert man["version"] == 2 and meta["loudness"]["body_db"] == -30.0
    with open(os.path.join(out, "tracks", "nature", "nature.rain.b.m4a"), "rb") as a, open(tmp_path / "copy.m4a", "rb") as b:
        assert a.read() == b.read()
    # tampering is caught
    with open(os.path.join(out, "tracks", "nature", "nature.rain.b.json"), "a") as fh:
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
        w.add_track("nature", "nature.rain.a", src, variation={"scene": "rain"}, instance="rain.a",
                    license=dict(source="t", shippable=True))
        w.finish()
    with pytest.raises(SystemExit, match="not shippable"), PackWriter(out, "test") as w:
        w.add_type(TYPES["nature"])
        w.add_track("nature", "nature.rain.x", src, variation={"scene": "rain"}, instance="rain.x",
                    license=dict(source="t", shippable=False))
    assert validate(out) == [] and not os.path.exists(out + ".partial")
    with pytest.raises(SystemExit, match="holds pack"):
        PackWriter(out, "other")
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "f").write_text("x")
    with pytest.raises(SystemExit, match="no pack.json"):
        PackWriter(str(tmp_path / "junk"), "test")


@needs_afconvert
def test_import_app_into_type_packs(tmp_path):
    from resonance_utils.pack.import_app import build
    from resonance_utils.pack.profile import encode_m4a
    from resonance_utils.pack.writer import validate
    assets = tmp_path / "assets"
    src = _wav(tmp_path / "a.wav")
    for rel in ("backgrounds/soft-rain.m4a", "backgrounds/crickets.m4a", "napscenes/river_v1_0p1Hz.m4a",
                "napscenes/river_v1_0p2Hz.m4a", "energizer/song.m4a", "napmusic/calm.m4a"):
        encode_m4a(src, str(assets / rel))
    (assets / "energizer" / "am_grid.json").write_text(json.dumps(
        {"song.m4a": {"bpm": 120.0, "t0": 0.1, "alpha": 4, "beta": 8, "residualMs": 1.0}}))
    packs = tmp_path / "packs"
    build(str(assets), str(packs), log=lambda *_: None)

    def metas(t):
        d = packs / t / "tracks" / t
        return {f[:-5]: json.load(open(d / f)) for f in os.listdir(d) if f.endswith(".json")}

    for t in ("nature", "instrument"):
        assert validate(str(packs / t)) == []
    nat, ins = metas("nature"), metas("instrument")
    assert set(nat) == {"nature.rain.soft-rain", "nature.river.v1.0p1Hz", "nature.river.v1.0p2Hz"}
    assert set(ins) == {"instrument.rising.song", "instrument.calm.calm"}
    r = nat["nature.river.v1.0p2Hz"]
    assert r["variation"] == {"scene": "river", "swell_hz": 0.2} and r["instance"] == "river.v1" and r["loop"]
    assert r["carriers_hz"] == [110.0, 220.0, 440.0]
    assert ins["instrument.rising.song"]["beat_grid"]["bpm"] == 120.0
    assert ins["instrument.calm.calm"]["beat_grid"] is None
    idx = json.load(open(packs / "index.json"))
    assert [(p["id"], p["version"]) for p in idx["packs"]] == [("instrument", 1), ("nature", 1)]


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
            w.add_track("nature", tid, src, variation={"scene": "rain"}, instance=tid[7:], license=lic)
            return w.finish(), set(w.tracks)

    assert deploy("nature.rain.a")[1] == {"nature.rain.a"}
    man, ids = deploy("nature.rain.b")
    assert ids == {"nature.rain.a", "nature.rain.b"} and man["version"] == 2
    man, ids = deploy("nature.rain.b")                       # the same id again replaces it
    assert ids == {"nature.rain.a", "nature.rain.b"} and man["version"] == 3
    assert validate(out) == []
    assert deploy("nature.rain.c", merge=False)[1] == {"nature.rain.c"}
    assert sorted(os.listdir(os.path.join(out, "tracks", "nature"))) == ["nature.rain.c.json", "nature.rain.c.m4a"]
