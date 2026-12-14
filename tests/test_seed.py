import json
import threading
import urllib.error
import urllib.request

import pytest

from resonance_utils.pack.catalog import TYPES
from resonance_utils.pack.writer import check_type
from resonance_utils.seed import sources
from resonance_utils.seed.profiles import PROFILES
from resonance_utils.seed.prompt import clean_tags, draft, sa3_prompt
from resonance_utils.seed.store import SeedStore, license_shippable, seeded_types


def test_seeded_types_have_specs_and_profiles_that_agree():
    assert seeded_types() == ["soul", "jazz", "temple", "universe"]
    for t in seeded_types():
        spec, p = TYPES[t], PROFILES[t]
        assert check_type(spec) == []
        if p["subject_dim"] is None:                 # one character for every track (soul)
            assert len(p["subjects"]) == 1
            continue
        dim = next(d for d in spec["dimensions"] if d["id"] == p["subject_dim"])
        assert {v["id"] for v in dim["values"]} == set(p["subjects"])
        store = SeedStore(t, root="unused")
        for _, target in p["deezer"] + p["freesound"]:
            assert store.check_target(target) == []


def test_drafts_lead_with_the_subject_and_never_name_a_source():
    p = draft("temple", {"lead": "bowls"})
    assert p.startswith("Singing bowls") and "wooden fish" in p and "monks chanting" in p
    j = draft("jazz", {"energy": "calm"}, tags=["smooth jazz", "late night"], bpm=71.6)
    assert "Its character: smooth jazz, late night" in j and "around 72 BPM" in j
    assert "never still" in draft("universe", {"motion": "drifting"})
    assert sa3_prompt("universe", "x").endswith("Genre: Ambient")
    assert clean_tags(["Chet Baker", "jazz ballad", "1950s", "seen live", "cool jazz by chet baker"],
                      exclude=["Chet Baker"]) == ["jazz ballad"]


def test_licences():
    assert license_shippable("CC0") and license_shippable("public domain")
    assert not license_shippable("CC-BY 4.0") and not license_shippable("")


def test_bnb_starters_become_prompt_candidates(tmp_path):
    s = SeedStore("jazz", root=tmp_path)
    added = sources.scout(s, sources=["bnb"])
    assert [a["id"] for a in added] == ["jazz.bnb.lounge"]
    assert added[0]["prompt"].startswith("A late-night slow jazz quartet") and added[0]["status"] == "new"
    assert sources.scout(s, sources=["bnb"]) == []          # already known: nothing new


def _freesound_fake():
    return {sources.FREESOUND: {"results": [
        {"id": 123, "name": "Shakuhachi phrase", "tags": ["flute", "japan"], "license": "http://creativecommons.org/publicdomain/zero/1.0/",
         "username": "someone", "duration": 42.0, "previews": {"preview-hq-mp3": "https://cdn.example/123-hq.mp3"},
         "num_downloads": 900, "avg_rating": 4.2, "url": "https://freesound.org/s/123/", "description": "close mic"},
        {"id": 124, "name": "no preview", "previews": {}},
    ]}}


def test_freesound_references_are_cc0_and_download_on_accept(tmp_path):
    s = SeedStore("temple", root=tmp_path)
    added = sources.scout(s, sources=["freesound"], http=sources.Http(fake=_freesound_fake()), key="k")
    ids = [a["id"] for a in added]
    assert ids[0] == "temple.freesound.123" and "temple.freesound.124" not in ids
    assert added[0]["kind"] == "reference" and added[0]["license"]["shippable"]
    got = []
    s.decide(["temple.freesound.123"], "accept", fetch=lambda url, path: (got.append(url), open(path, "wb").write(b"mp3")))
    seed = next(x for x in s.seeds() if x["id"] == "temple.freesound.123")
    assert got == ["https://cdn.example/123-hq.mp3"] and seed["file"] == "freesound_123.mp3" and seed["status"] == "active"
    assert s.file_path(seed["file"]) and s.file_path("../manifest.json") is None
    assert next(c for c in s.candidates() if c["id"] == seed["id"])["status"] == "accepted"
    s.decide([seed["id"]], "reject")
    assert next(x for x in s.seeds() if x["id"] == seed["id"])["status"] == "archived"


def test_freesound_needs_a_key(tmp_path, monkeypatch):
    monkeypatch.delenv("FREESOUND_API_KEY", raising=False)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="FREESOUND_API_KEY"):
        sources.scout(SeedStore("temple", root=tmp_path), sources=["freesound"], http=sources.Http(fake={}))


def test_popular_metadata_becomes_one_prompt_per_query(tmp_path):
    fake = {
        "https://api.deezer.com/search": {"data": [
            {"id": 1, "title": "Blue Night", "rank": 900000, "duration": 200, "artist": {"name": "Ann Quartet"}, "link": "l1"},
            {"id": 2, "title": "Slow Rain", "rank": 500000, "duration": 180, "artist": {"name": "Bo Trio"}, "link": "l2"}]},
        "https://api.deezer.com/track/": {"bpm": 70.0},
        "https://musicbrainz.org/ws/2/recording/": {"recordings": [{"tags": [
            {"name": "cool jazz", "count": 3}, {"name": "Ann Quartet", "count": 2}, {"name": "1958", "count": 1}]}]},
    }
    s = SeedStore("jazz", root=tmp_path)
    added = sources.scout(s, sources=["deezer"], http=sources.Http(fake=fake))
    # the fake gives every query the same tracks, so queries with one target draft one prompt:
    # the repeats are dropped, not reviewed twice
    assert len(added) == len({str(t) for _, t in PROFILES["jazz"]["deezer"]}) == 2
    c = added[0]
    assert c["id"] == "jazz.deezer.late-night-jazz" and c["kind"] == "prompt" and c["target"] == {"energy": "calm"}
    assert c["provenance"]["tags"] == ["cool jazz"] and "around 70 BPM" in c["prompt"]
    assert "Ann Quartet" not in c["prompt"] and "Blue Night" not in c["prompt"]
    assert [t["title"] for t in c["tracks"]] == ["Blue Night", "Slow Rain"]


def test_targets_feedback_and_prompt_history(tmp_path):
    s = SeedStore("jazz", root=tmp_path)
    sources.scout(s, sources=["bnb"])
    r = s.update("jazz.bnb.lounge", target={"energy": "calm", "tempo_bpm": "70"})
    assert r["target"] == {"energy": "calm", "tempo_bpm": 70}
    with pytest.raises(SystemExit, match="not a value"):
        s.update("jazz.bnb.lounge", target={"energy": "frantic"})
    s.update("jazz.bnb.lounge", prompt="new words")
    r, where = s.find("jazz.bnb.lounge")
    assert where == "candidate" and r["prompt"] == "new words" and len(r["prompt_history"]) == 1
    s.set_feedback("jazz.bnb.lounge", rating=4, tags=["Warm", "too busy "], note="drums too loud")
    s.set_feedback("jazz.variation.someday", note="feedback for an item outside the store is fine")
    f = s.feedback()["jazz.bnb.lounge"]
    assert f["rating"] == 4 and f["tags"] == ["too busy", "warm"] and f["notes"][0]["text"] == "drums too loud"


def test_portal_serves_the_page_api_and_refuses_cross_origin(tmp_path, monkeypatch):
    import os

    from resonance_utils.factory import portal
    from resonance_utils.factory.jobs import Jobs
    monkeypatch.chdir(tmp_path)
    sources.scout(SeedStore("universe"), sources=["bnb"])
    os.makedirs("sources/universe/seeds/files")
    with open("sources/universe/seeds/files/a.mp3", "wb") as fh:
        fh.write(bytes(range(256)) * 40)
    with open(".env", "w") as fh:
        fh.write("SECRET=1\n")
    httpd = portal.make_server(0, jobs=Jobs(str(tmp_path / "jobs")))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"Soundscape factory" in urllib.request.urlopen(base + "/").read()
        types = json.load(urllib.request.urlopen(base + "/api/types"))
        assert [t["id"] for t in types] == list(TYPES)                      # every type, seeded or not
        assert [t["id"] for t in types if t["seeded"]] == ["soul", "jazz", "temple", "universe"]
        items = json.load(urllib.request.urlopen(base + "/api/stage?type=universe&stage=seeds"))
        assert items["mode"] == "store" and items["candidates"][0]["id"] == "universe.bnb.universe"
        nature = json.load(urllib.request.urlopen(base + "/api/stage?type=transit&stage=seeds"))
        assert nature["mode"] == "list" and {i["target"]["scene"] for i in nature["items"]} == {"train_smooth", "airplane", "car_night"}

        def post(path, body, origin=None):
            h = {"Content-Type": "application/json", **({"Origin": origin} if origin else {})}
            return urllib.request.urlopen(urllib.request.Request(base + path, json.dumps(body).encode(), h))
        post("/api/feedback", {"type": "universe", "id": "universe.bnb.universe", "rating": 5}, origin=base)
        assert SeedStore("universe").feedback()["universe.bnb.universe"]["rating"] == 5
        post("/api/feedback", {"type": "nature", "id": "nature.ocean_distant.v1.0p1Hz", "note": "too bright"})
        assert SeedStore("nature").feedback()["nature.ocean_distant.v1.0p1Hz"]["notes"][0]["text"] == "too bright"
        post("/api/decide", {"type": "universe", "ids": ["universe.bnb.universe"], "decision": "accept"})
        assert SeedStore("universe").seeds()[0]["status"] == "active"
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/decide", {"type": "nature", "ids": ["x"], "decision": "accept"})
        assert e.value.code == 400                                          # legacy seeds are read-only
        with pytest.raises(urllib.error.HTTPError) as e:
            post("/api/feedback", {"type": "universe", "id": "x", "rating": 1}, origin="https://evil.example")
        assert e.value.code == 403

        # audio: ranges for seeking; nothing outside sources/, build/, deploy/packs/, nothing but audio
        r = urllib.request.urlopen(urllib.request.Request(base + "/media/sources/universe/seeds/files/a.mp3",
                                                          headers={"Range": "bytes=10-19"}))
        assert r.status == 206 and r.read() == bytes(range(10, 20)) and r.headers["Content-Range"] == "bytes 10-19/10240"
        for bad in ("/media/.env", "/media/sources/../.env", "/media/sources/universe/seeds/candidates.json",
                    "/media/%2Fetc%2Fhosts"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 404, bad

        # jobs: only listed ss commands, run in the background with a log
        for argv in (["portal"], ["seed", "universe", "accept", "x"], ["rm", "-rf", "/"], ["gen", "soul"],
                     ["gen", "nature", "rain_soft"], ["gen", "soul", "--form", "two_wave_14m"]):
            with pytest.raises(urllib.error.HTTPError) as e:
                post("/api/jobs", {"argv": argv})
            assert e.value.code == 400, argv
        j = json.load(post("/api/jobs", {"argv": ["seed", "universe", "list"], "label": "list"}))
        assert httpd.jobs.wait(60)
        j = httpd.jobs.get(j["id"])
        assert j["status"] == "done", httpd.jobs.log(j["id"])
        assert "universe.bnb.universe" in json.load(urllib.request.urlopen(base + "/api/jobs?log=" + j["id"]))["log"]
    finally:
        httpd.shutdown()


def _fake_sa3(calls):
    """Writes 1 kHz-ish noise as a 16-bit 44.1 kHz WAV, like ./sa3 does."""
    import wave

    import numpy as np

    def gen(prompt, out, seconds, seed):
        calls.append((prompt, seconds, seed))
        rng = np.random.default_rng(seed)
        x = (rng.standard_normal((int(seconds * 44100), 2)) * 0.1 * 32767).astype("<i2")
        with wave.open(out, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes(x.tobytes())
    return gen


def test_prompts_render_to_samples_and_edits_render_anew(tmp_path, monkeypatch):
    import os

    from resonance_utils.seed.render import TRIM_S, current, pending, render, sample_id
    monkeypatch.chdir(tmp_path)
    s = SeedStore("temple")
    sources.scout(s, sources=["bnb"])
    rid = "temple.bnb.temple"
    assert [r["id"] for r in pending(s)] == [rid]
    calls = []
    r = render(s, rid, takes=2, seconds=4, gen=_fake_sa3(calls), log=lambda *_: None)
    assert [c[2] for c in calls] == [1, 2] and calls[0][1] == 4 + 2 * TRIM_S
    assert calls[0][0].endswith(PROFILES["temple"]["sa3"])            # the SA3 slate is appended
    assert len(current(r)) == 2 and not pending(s)
    assert set(r["samples"][0]["metrics"]) == {"quiet_s", "range_db", "low_share"}
    for smp in r["samples"]:
        assert os.path.getsize(s.file_path(smp["file"])) > 1000 and abs(smp["seconds"] - 4) < 0.1
    render(s, rid, takes=2, seconds=4, gen=_fake_sa3(calls), log=lambda *_: None)
    assert len(calls) == 2                                             # nothing new to render
    s.update(rid, prompt=r["prompt"] + " Slower.")
    assert pending(s)                                                  # a new prompt has no samples yet
    r = render(s, rid, takes=1, seconds=4, gen=_fake_sa3(calls), log=lambda *_: None)
    assert len(r["samples"]) == 3 and len(current(r)) == 1
    s.set_feedback(sample_id(rid, current(r)[0]), rating=4)
    assert s.feedback()[sample_id(rid, current(r)[0])]["rating"] == 4
    s.decide([rid], "accept")
    assert len(s.seeds()[0]["samples"]) == 3                           # samples follow the seed


def test_full_takes_loop_qc_retry_and_reuse(tmp_path, monkeypatch):
    import os
    import wave

    import numpy as np

    from resonance_utils.core.audio_io import FS, read_wav
    from resonance_utils.seed.gen import generate
    monkeypatch.chdir(tmp_path)
    s = SeedStore("temple")
    sources.scout(s, sources=["bnb"])
    s.decide(["temple.bnb.temple"], "accept")
    seed = s.seeds()[0]
    calls = []

    def fake(prompt, out, seconds, k, init_wav=None):
        calls.append((seconds, k))
        rng = np.random.default_rng(k)
        x = rng.standard_normal((int(seconds * 44100), 2)) * 0.1
        if k == 1:                                   # take 1 drops out for a third of its length
            x[len(x) // 3: 2 * len(x) // 3] *= 1e-3
        with wave.open(out, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes((x * 32767).astype("<i2").tobytes())

    rep = generate(s, seed, takes=2, seconds=20, retries=2, gen=fake, log=lambda *_: None)
    assert rep["status"] == "ready" and rep["passed"] == [2, 3] and rep["takes_rendered"] == 3
    assert calls[0] == (20 + 2 * 3.0 + 8.0, 1)                       # trims + the loop's crossfade
    d = os.path.join("build", "temple", f"bnb_temple_{rep['prompt_hash']}")
    m1 = json.load(open(os.path.join(d, "take_s1.json")))
    assert not m1["qc"]["pass"] and "near-silent" in m1["qc"]["problems"][0]
    assert abs(len(read_wav(os.path.join(d, "take_s2.wav"))) / FS - 20) < 0.01   # a loop of exactly 20 s
    assert generate(s, seed, takes=2, seconds=20, retries=2, gen=fake, log=lambda *_: None)["passed"] == [2, 3]
    assert len(calls) == 3                                             # cached takes are reused

    from resonance_utils.factory import view
    b = view.builds("temple")["items"][0]
    assert b["report"]["status"] == "ready" and [a["qc"]["pass"] for a in b["audio"]] == [False, True, True]

    j = SeedStore("jazz")                                              # music: one-shot, no loop
    sources.scout(j, sources=["bnb"])
    j.decide(["jazz.bnb.lounge"], "accept")
    rj = generate(j, j.seeds()[0], takes=1, seconds=20, retries=0, gen=fake, log=lambda *_: None)
    assert rj["loop"] is False and calls[-1] == (20 + 2 * 3.0, 1) and rj["status"] == "failed"


def test_lineage_traces_and_excludes_downstream(tmp_path, monkeypatch):
    import wave

    import numpy as np

    from resonance_utils.factory.lineage import index, is_excluded, set_excluded
    from resonance_utils.seed.gen import generate
    monkeypatch.chdir(tmp_path)
    s = SeedStore("universe")
    sources.scout(s, sources=["bnb"])
    s.decide(["universe.bnb.universe"], "accept")

    def fake(prompt, out, seconds, k, init_wav=None):
        x = np.random.default_rng(k).standard_normal((int(seconds * 44100), 2)) * 0.1
        with wave.open(out, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(44100)
            w.writeframes((x * 32767).astype("<i2").tobytes())
    rep = generate(s, s.seeds()[0], takes=2, seconds=10, retries=0, gen=fake, log=lambda *_: None)
    sid = "universe.bnb.universe"
    bid = f"universe.build.bnb_universe_{rep['prompt_hash']}"
    idx = index("universe")
    assert idx["seeds"][sid]["builds"] == [bid] and idx["builds"][bid]["seed"] == sid
    assert idx["seeds"][sid]["takes"] == [f"{bid}#take_s1", f"{bid}#take_s2"] and not idx["excluded"]

    set_excluded("universe", [f"{bid}#take_s2"], note="hiss")          # one take
    assert is_excluded("universe", f"{bid}#take_s2") == "take: hiss"
    assert not is_excluded("universe", f"{bid}#take_s1", bid, sid)

    set_excluded("universe", [sid], note="too dark")                    # the seed: all of it
    assert s.seeds()[0]["status"] == "archived"
    for i in (sid, bid, f"{bid}#take_s1"):
        assert is_excluded("universe", i), i
    from resonance_utils.seed.gen import run
    with pytest.raises(SystemExit):                                     # an excluded seed renders nothing new
        run("universe", type("A", (), dict(ids=[sid], takes=1, seconds=10, retries=0, dry_run=True))())

    set_excluded("universe", [sid], excluded=False)
    assert s.seeds()[0]["status"] == "active" and not is_excluded("universe", f"{bid}#take_s1")
    assert is_excluded("universe", f"{bid}#take_s2") == "take: hiss"   # its own flag stays
    from resonance_utils.factory import view
    b = view.builds("universe")["items"][0]
    assert b["lineage"]["seed"] == sid and [bool(a["excluded"]) for a in b["audio"]] == [False, True]
    assert view.seeds("universe")["seeds"][0]["lineage"]["takes"] == 2


def test_soul_seeds_live_in_the_seed_store(tmp_path, monkeypatch):
    from resonance_utils.soul import seeds as soul_seeds
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "sources" / "soul" / "seeds"
    (root / "files").mkdir(parents=True)
    (root / "files" / "old.wav").write_bytes(b"x")
    (root / "manifest.json").write_text(json.dumps({"schema_version": 1, "seeds": [dict(
        id="old", file="old.wav", source="suno: Night", shippable=True, voices="both", duration_s=60.0,
        key_root="D#", mode="minor", key_corr=0.9, tempo_bpm=70.0)]}))
    got = soul_seeds.get("old", root=str(root))                        # the old flat manifest still reads
    assert got["record_id"] == "soul.suno.old" and got["key_root"] == "D#" and got["path"].endswith("files/old.wav")
    m = soul_seeds._read(str(root))
    (root / "manifest.json").write_text(json.dumps(m))
    s = SeedStore("soul")
    assert s.seeds()[0]["id"] == "soul.suno.old" and s.seeds()[0]["kind"] == "adopted"
    s.decide(["soul.suno.old"], "reject")                              # archived: no longer a seed to vary
    assert soul_seeds.load(str(root))["seeds"] == []
