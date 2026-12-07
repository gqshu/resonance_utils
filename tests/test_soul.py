import numpy as np

from resonance_utils.cli import main as ss
from resonance_utils.soul.fingerprint import compare, fingerprint
from resonance_utils.soul.plan import FORMS, SoulParams, build_plan, track_id


def test_plan_chunks_fit_api_limits():
    for form in FORMS:
        plan = build_plan(SoulParams(form=form, lead="erhu"))
        for c in plan["chunks"]:
            assert 3000 <= c["duration_ms"] <= 120000                  # Eleven Music: 3-120 s per chunk
            assert "{lead}" not in " ".join(c["positive_styles"])
            assert "lyrics" in c["negative_styles"] and "vocals" not in c["negative_styles"]
        assert any("erhu" in s for c in plan["chunks"] for s in c["positive_styles"])


def test_track_id_changes_with_params():
    assert track_id(SoulParams()) == track_id(SoulParams())
    assert track_id(SoulParams()) != track_id(SoulParams(seed=2))


def test_dry_run(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    assert ss(["gen", "soul", "--dry-run", "--out", str(tmp_path), "--seed", "1", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 track(s)" in out and out.count("POST /v1/music") == 2


def test_fingerprint_self_and_contrast():
    sr = 22050
    t = np.arange(20 * sr) / sr
    # Eb minor pentatonic drone (Eb, Gb, Ab, Bb, Db) vs a bright C-major click track
    calm = sum(np.sin(2 * np.pi * f * t) for f in (155.6, 185.0, 207.7, 233.1, 277.2)) * 0.05
    calm = np.stack([calm, calm * 0.9], 1)
    clicks = np.zeros_like(t)
    clicks[:: sr // 4] = 1.0
    bright = sum(np.sin(2 * np.pi * f * t) for f in (523.3, 659.3, 784.0)) * 0.05 + np.convolve(
        clicks, np.exp(-np.arange(200) / 20), "same")
    bright = np.stack([bright, bright], 1)
    a, b = fingerprint(calm, sr), fingerprint(bright, sr)
    assert compare(a, a)["closeness"] == 1.0
    assert compare(b, a)["closeness"] < 0.6


def test_semitones_and_variant_ids():
    import pytest
    from resonance_utils.soul.vary import VaryParams, prompts, semitones
    assert semitones("D#", "C") == -3 and semitones("D#", "F#") == 3 and semitones("Eb", "D#") == 0
    assert semitones("C", "A") == -3 and semitones("C", "F") == 5          # always the smaller move
    a = VaryParams("s", "Eb", 0.4)
    assert "Ebm_s0.4_t1" in a.variant_id() and "Ebm_s0.4" in VaryParams("s", "D#", 0.4).variant_id()
    assert a.variant_id() != VaryParams("s", "Eb", 0.4, take=2).variant_id()
    pos, neg = prompts(a, 71.8)
    assert "wordless chanting" in pos and "Eb minor" in pos and "72 BPM" in pos and "very slow" in pos
    assert "fast tempo" in neg
    with pytest.raises(SystemExit):
        VaryParams("s", "C", sigma=0.6)                                    # above MAX_SIGMA


def test_pace_gate():
    from resonance_utils.soul.vary import pace
    seed = dict(tempo_bpm=71.8, chroma_change_2s=0.23, onsets_per_min=87.0)
    assert pace(dict(seed, tempo_bpm=143.6), seed)[0]                       # double time = same pulse
    assert pace(dict(seed, tempo_bpm=56.2), seed)[0]                        # reads slower: fine
    ok, why = pace(dict(seed, tempo_bpm=80.7), seed)
    assert not ok and "faster" in why[0]
    assert not pace(dict(seed, tempo_bpm=92.3), seed)[0]
    ok, why = pace(dict(seed, chroma_change_2s=0.41), seed)
    assert not ok and "harmony" in why[0]
    assert not pace(dict(seed, onsets_per_min=110.0), seed)[0]


def test_pitch_shift_moves_a_tone():
    import pytest
    pytest.importorskip("pylibrb")
    from resonance_utils.soul.vary import SR, pitch_shift
    t = np.arange(3 * SR) / SR
    x = np.stack([np.sin(2 * np.pi * 311.1 * t)] * 2, 1) * 0.3           # D#4
    y = pitch_shift(x, SR, -3)                                             # -> C4 (261.6 Hz)
    assert len(y) == len(x)
    seg = y[SR:2 * SR, 0]
    f = np.fft.rfftfreq(len(seg), 1 / SR)[np.argmax(np.abs(np.fft.rfft(seg * np.hanning(len(seg)))))]
    assert abs(f - 261.6) < 3


def test_tremble_flags_wobble():
    from resonance_utils.soul.fingerprint import tremble
    sr = 16000
    t = np.arange(30 * sr) / sr
    rng = np.random.default_rng(0)
    steady = sum(np.sin(2 * np.pi * f * t) for f in (311.1, 466.2, 622.3)) * 0.1
    wobbly = steady * (1 + 0.4 * np.sin(2 * np.pi * 6 * t))
    a = tremble(np.stack([steady, steady], 1), sr)
    b = tremble(np.stack([wobbly, rng.permutation(wobbly)], 1), sr)
    assert b["tremolo_db"] > a["tremolo_db"] + 1
    assert a["lr_corr"] > 0.95 and b["lr_corr"] < 0.3


def test_seed_registry(tmp_path):
    import soundfile as sf
    from resonance_utils.soul import seeds
    sr = 22050
    t = np.arange(20 * sr) / sr
    x = sum(np.sin(2 * np.pi * f * t) for f in (155.6, 185.0, 233.1)) * 0.1
    src = tmp_path / "in.wav"
    sf.write(src, np.stack([x, x], 1), sr)
    e = seeds.add(str(src), "test-seed", "unit test", root=str(tmp_path / "seeds"))
    assert e["key_root"] == "D#" and e["mode"] == "minor" and not e["shippable"]
    got = seeds.get("test-seed", root=str(tmp_path / "seeds"))
    assert sf.info(got["path"]).samplerate == 44100
