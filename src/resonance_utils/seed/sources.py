"""Where scouting looks: bnb's prompts, Freesound (CC0 only) and the metadata of popular tracks.

    Freesound      https://freesound.org/apiv2  (FREESOUND_API_KEY in .env; search + previews)
    Deezer         https://api.deezer.com        (no key: search with a popularity rank, tempo)
    MusicBrainz    https://musicbrainz.org/ws/2  (no key, 1 request a second: tags)

Commercial audio is never downloaded (Deezer's previews included): only its metadata, which becomes
a prompt. Responses are cached under cache/seed-http/ (git-ignored), so a re-run costs nothing.
"""

import hashlib
import json
import os
import statistics
import time
import urllib.parse
import urllib.request
from collections import Counter

from ..core.elevenlabs import load_dotenv
from .profiles import PROFILES
from .prompt import clean_tags, draft
from .store import slug

UA = "resonance-utils/0.3 (soundscape seeding)"
CACHE = os.path.join("cache", "seed-http")
_last_mb = [0.0]


class Http:
    """GET JSON with a disk cache. Tests pass `fake` ({url: obj}) instead of touching the network."""

    def __init__(self, cache=CACHE, fake=None):
        self.cache, self.fake = cache, fake

    def get(self, url, *, rate=0.0, cache=True):
        if self.fake is not None:
            for k, v in self.fake.items():
                if url.startswith(k):
                    return v
            raise KeyError(url)
        key = os.path.join(self.cache, hashlib.sha1(url.encode()).hexdigest() + ".json")
        if cache and os.path.exists(key):
            with open(key) as fh:
                return json.load(fh)
        if rate:
            wait = _last_mb[0] + rate - time.time()
            if wait > 0:
                time.sleep(wait)
            _last_mb[0] = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            obj = json.load(r)
        if cache:
            os.makedirs(self.cache, exist_ok=True)
            with open(key, "w") as fh:
                json.dump(obj, fh)
        return obj


# ---- bnb ----
def bnb_candidates(store):
    p = PROFILES[store.type]
    out = []
    for ref, target, note, *src in p["starters"]:
        src = src[0] if src else "bnb"
        out.append(store.new_record(
            id=f"{store.type}.{src}.{ref}", kind="prompt", name=f"{src} {ref}", target=target,
            prompt=draft(store.type, target),
            source=dict(name=src, ref=ref, url=None, author=None),
            license=dict(name="original prompt", url=None, shippable=True),
            provenance=dict(note=note + ("; prompt wording tuned on Stable Audio 3 renders in bnb" if src == "bnb" else ""))))
    return out


# ---- Freesound ----
FREESOUND = "https://freesound.org/apiv2/search/text/"
FS_FIELDS = "id,name,tags,license,username,duration,previews,num_downloads,avg_rating,url,description"


def freesound_key():
    if not os.environ.get("FREESOUND_API_KEY"):
        load_dotenv()
    return os.environ.get("FREESOUND_API_KEY", "")


GENERIC = {"ambience", "ambient", "music", "sound", "sounds", "pad", "evolving", "meditation", "interior", "hum"}


def on_topic(query, r):
    """Whether a Freesound result mentions the query's subject words (all but GENERIC ones) in its
    name, tags or description: full-text search matches "space ambience" to crowd recordings
    tagged "ambience"."""
    import re
    text = " ".join([r.get("name") or "", " ".join(r.get("tags") or []), r.get("description") or ""]).lower()
    words = set(re.findall(r"[a-z0-9]+", text))
    subject = [w for w in query.lower().split() if w not in GENERIC] or query.lower().split()
    subject = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in subject]      # monks -> monk
    return all(any(x.startswith(w) for x in words) for w in subject)


def freesound_candidates(store, http, per_query=8, min_seconds=20, key=None):
    key = key if key is not None else freesound_key()
    if not key:
        raise SystemExit("FREESOUND_API_KEY is not set: add it to .env (https://freesound.org/apiv2/apply/)")
    out = []
    for query, target in PROFILES[store.type]["freesound"]:
        q = urllib.parse.urlencode(dict(
            query=query, filter=f'license:"Creative Commons 0" duration:[{min_seconds} TO *]',
            sort="downloads_desc", fields=FS_FIELDS, page_size=per_query, token=key))
        res = http.get(f"{FREESOUND}?{q}").get("results", [])
        for r in res:
            prev = (r.get("previews") or {}).get("preview-hq-mp3")
            if not prev or not on_topic(query, r):
                continue
            out.append(store.new_record(
                id=f"{store.type}.freesound.{r['id']}", kind="reference", name=r.get("name", "")[:80],
                target=target, preview_url=prev,
                source=dict(name="freesound", ref=str(r["id"]), url=r.get("url"), author=r.get("username")),
                license=dict(name="CC0", url=r.get("license"), shippable=True),
                provenance=dict(query=query, tags=r.get("tags", [])[:20], duration_s=r.get("duration"),
                                downloads=r.get("num_downloads"), rating=r.get("avg_rating"),
                                description=(r.get("description") or "")[:400])))
    return out


# ---- Deezer + MusicBrainz ----
DEEZER = "https://api.deezer.com"
MB = "https://musicbrainz.org/ws/2"


def _mb_tags(http, title, artist):
    """Tags for a recording (its own, else its artist's), weighted by count. Never fatal."""
    try:
        q = urllib.parse.urlencode(dict(query=f'recording:"{title}" AND artist:"{artist}"', fmt="json", limit=1))
        recs = http.get(f"{MB}/recording/?{q}", rate=1.1).get("recordings", [])
        if not recs:
            return {}
        tags = {t["name"]: t.get("count", 1) for t in recs[0].get("tags", [])}
        if tags:
            return tags
        credit = recs[0].get("artist-credit") or []
        aid = credit[0]["artist"]["id"] if credit else None
        if not aid:
            return {}
        art = http.get(f"{MB}/artist/{aid}?inc=tags&fmt=json", rate=1.1)
        return {t["name"]: t.get("count", 1) for t in art.get("tags", [])}
    except Exception:
        return {}


def deezer_candidates(store, http, per_query=15, tags=True, log=print):
    out = []
    for query, target in PROFILES[store.type]["deezer"]:
        q = urllib.parse.urlencode(dict(q=query, limit=per_query))
        hits = http.get(f"{DEEZER}/search?{q}").get("data", [])
        tracks, counts, artists = [], Counter(), set()
        for h in hits:
            artist = (h.get("artist") or {}).get("name", "")
            artists.add(artist)
            bpm = None
            try:
                bpm = http.get(f"{DEEZER}/track/{h['id']}").get("bpm") or None
            except Exception:
                pass
            t = dict(title=h.get("title", ""), artist=artist, rank=h.get("rank"), bpm=bpm,
                     duration_s=h.get("duration"), url=h.get("link"))
            if tags:
                tt = _mb_tags(http, t["title"], artist)
                t["tags"] = sorted(tt, key=tt.get, reverse=True)[:8]
                w = 1 + (h.get("rank") or 0) / 1e6                      # popular tracks weigh more
                for name, c in tt.items():
                    counts[name.lower()] += w * min(c, 5)
            tracks.append(t)
        if not tracks:
            log(f"  deezer: nothing for {query!r}")
            continue
        top = clean_tags([n for n, _ in counts.most_common(40)], exclude=artists)[:8]
        bpms = [t["bpm"] for t in tracks if t["bpm"]]
        bpm = statistics.median(bpms) if bpms else None
        out.append(store.new_record(
            id=f"{store.type}.deezer.{slug(query)}", kind="prompt", name=f"popular: {query}",
            target=target, prompt=draft(store.type, target, tags=top, bpm=bpm if store.type == "jazz" else None),
            source=dict(name="deezer+musicbrainz", ref=query,
                        url=f"https://www.deezer.com/search/{urllib.parse.quote(query)}", author=None),
            license=dict(name="metadata only", url=None, shippable=True),
            provenance=dict(query=query, n_tracks=len(tracks), tags=top, bpm_median=bpm,
                            note="drawn from the metadata of popular tracks; no audio was fetched"),
            tracks=sorted(tracks, key=lambda t: -(t["rank"] or 0))))
    return out


def scout(store, sources=("bnb", "freesound", "deezer"), http=None, log=print, **kw):
    http = http or Http()
    found = []
    for s in sources:
        if s == "bnb":
            found += bnb_candidates(store)
        elif s == "freesound":
            found += freesound_candidates(store, http, **{k: v for k, v in kw.items() if k in ("per_query", "key")})
        elif s == "deezer":
            found += deezer_candidates(store, http, log=log, **{k: v for k, v in kw.items() if k in ("tags",)})
        else:
            raise SystemExit(f"unknown source {s!r}: bnb, freesound, deezer")
    return store.add_candidates(found)
