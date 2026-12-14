"""The seed store of one type: sources/<type>/seeds/{manifest,candidates,feedback}.json + files/.

A record (seed or candidate) is a dict:

    id            <type>.<source>.<ref>, e.g. temple.freesound.12345, jazz.deezer.late-night-jazz
    type, kind    kind: prompt | reference | adopted
    name          a short human title
    target        {dimension: value} the seed aims at (a dimension left out: any value)
    prompt        the text brief (prompt seeds; references may carry one too), or None
    prompt_history [{at, by, prompt}]   earlier versions, newest last
    file          the audio under files/ (references and adopted), or None
    preview_url   remote audio to listen to before accepting, or None
    source        {name, ref, url, author}
    license       {name, url, shippable}
    provenance    whatever explains where it came from (query, tags, popular tracks, ...)
    tracks        for a metadata cluster: the popular tracks it was drawn from
    samples       [{file, seed, prompt_hash, model, seconds, at}]   rendered takes (seed/render.py)
    status        candidates: new | accepted | rejected;  seeds: active | archived
    created       ISO time
"""

import json
import os
import functools
import re
import threading
import time
import urllib.request

from ..pack.catalog import TYPES

ROOT = "sources"
KINDS = ("prompt", "reference", "adopted")
CANDIDATE_STATUS = ("new", "accepted", "rejected")
_ID = re.compile(r"^[a-z0-9_]+\.[a-z0-9_-]+\.[A-Za-z0-9_.-]+$")
_LOCK = threading.RLock()          # the portal writes from several threads: one read-modify-write at a time


def _locked(f):
    @functools.wraps(f)
    def wrapper(*a, **kw):
        with _LOCK:
            return f(*a, **kw)
    return wrapper


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def slug(text, n=48):
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:n].strip("-") or "x"


def license_shippable(name):
    """Whether a licence lets a track derived from it ship without attribution: CC0 and public
    domain only. Anything else (CC-BY needs credits in the app) is decided by hand."""
    n = (name or "").lower()
    return "cc0" in n or "zero" in n or "creative commons 0" in n or "public domain" in n or n == "metadata only"


def _read(path, default):
    if not os.path.exists(path):
        return default
    with open(path) as fh:
        return json.load(fh)


def _write(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


class SeedStore:
    def __init__(self, type_id, root=ROOT):
        if type_id not in TYPES:
            raise SystemExit(f"unknown type {type_id!r}; the catalog has {list(TYPES)}")
        self.type = type_id
        self.spec = TYPES[type_id]
        self.dir = os.path.join(root, type_id, "seeds")
        self.files = os.path.join(self.dir, "files")

    # ---- files ----
    def _path(self, name):
        return os.path.join(self.dir, name)

    def seeds(self):
        m = _read(self._path("manifest.json"), {"schema": 1, "seeds": []})
        if "schema" not in m:          # soul's own manifest (soul/seeds.py, schema_version): not a seed store yet
            return []
        return m["seeds"]

    def candidates(self):
        return _read(self._path("candidates.json"), {"schema": 1, "candidates": []})["candidates"]

    def feedback(self):
        return _read(self._path("feedback.json"), {"schema": 1, "items": {}})["items"]

    def _save_seeds(self, seeds):
        _write(self._path("manifest.json"), {"schema": 1, "type": self.type, "seeds": seeds})

    def _save_candidates(self, cands):
        _write(self._path("candidates.json"), {"schema": 1, "type": self.type, "candidates": cands})

    def _save_feedback(self, items):
        _write(self._path("feedback.json"), {"schema": 1, "type": self.type, "items": items})

    def file_path(self, name):
        """The absolute path of a file under files/, or None if the name escapes it."""
        base = os.path.realpath(self.files)
        p = os.path.realpath(os.path.join(base, name))
        return p if p.startswith(base + os.sep) else None

    # ---- checks ----
    def check_target(self, target):
        dims = {d["id"]: d for d in self.spec["dimensions"]}
        p = []
        for k, v in (target or {}).items():
            if k not in dims:
                p.append(f"{self.type} has no dimension {k!r}")
                continue
            values = [x["id"] if isinstance(x, dict) else x for x in dims[k]["values"]]
            if v not in values and str(v) not in [str(x) for x in values]:
                p.append(f"{k}={v!r} is not a value of {self.type}.{k} ({values})")
        return p

    def _coerce_target(self, target):
        """Values as the type spec spells them (a tempo given as "70" becomes 70)."""
        dims = {d["id"]: d for d in self.spec["dimensions"]}
        out = {}
        for k, v in (target or {}).items():
            values = [x["id"] if isinstance(x, dict) else x for x in dims.get(k, {}).get("values", [])]
            out[k] = next((x for x in values if str(x) == str(v)), v)
        return out

    def check(self, rec):
        p = []
        if not _ID.match(rec.get("id", "")) or not rec["id"].startswith(self.type + "."):
            p.append(f"bad id {rec.get('id')!r}: {self.type}.<source>.<ref>")
        if rec.get("kind") not in KINDS:
            p.append(f"kind {rec.get('kind')!r} not in {KINDS}")
        if rec.get("kind") == "prompt" and not rec.get("prompt"):
            p.append("a prompt seed needs a prompt")
        if rec.get("kind") in ("reference", "adopted") and not (rec.get("file") or rec.get("preview_url")):
            p.append(f"a {rec['kind']} seed needs audio (file or preview_url)")
        if "shippable" not in rec.get("license", {}):
            p.append("license.shippable is not set")
        p += self.check_target(rec.get("target"))
        return p

    # ---- records ----
    def find(self, item_id):
        """(record, 'seed' | 'candidate') or (None, None)."""
        for s in self.seeds():
            if s["id"] == item_id:
                return s, "seed"
        for c in self.candidates():
            if c["id"] == item_id:
                return c, "candidate"
        return None, None

    def new_record(self, **kw):
        rec = dict(type=self.type, kind="prompt", name="", target={}, prompt=None, prompt_history=[],
                   file=None, preview_url=None, source={}, license={}, provenance={}, tracks=[],
                   created=now())
        rec.update(kw)
        rec["target"] = self._coerce_target(rec.get("target"))
        return rec

    @_locked
    def add_candidates(self, recs):
        """Adds the records not already known (as a candidate or a seed) and not repeating a known
        prompt word for word (a query that found no tags drafts the profile's plain prompt again);
        returns those added."""
        cands = self.candidates()
        known = {c["id"] for c in cands} | {s["id"] for s in self.seeds()}
        prompts = {r["prompt"] for r in cands + self.seeds() if r.get("prompt")}
        added = []
        for r in recs:
            if r["id"] in known or (r.get("kind") == "prompt" and r.get("prompt") in prompts):
                continue
            problems = self.check(r)
            if problems:
                raise SystemExit(f"{r['id']}: " + "; ".join(problems))
            r = dict(r, status="new")
            cands.append(r)
            known.add(r["id"])
            if r.get("prompt"):
                prompts.add(r["prompt"])
            added.append(r)
        self._save_candidates(cands)
        return added

    @_locked
    def add_seed(self, rec):
        """A seed added by hand (no candidate step)."""
        if self.find(rec["id"])[0] is not None:
            raise SystemExit(f"{rec['id']} already exists")
        problems = self.check(rec)
        if problems:
            raise SystemExit(f"{rec['id']}: " + "; ".join(problems))
        seeds = self.seeds()
        seeds.append(dict(rec, status="active"))
        self._save_seeds(seeds)
        return seeds[-1]

    @_locked
    def decide(self, ids, decision, fetch=None):
        """accept | reject | reopen candidates. Accepting downloads a preview into files/ (with
        `fetch(url, path)`, default: urllib) and moves the record into the manifest."""
        if decision not in ("accept", "reject", "reopen"):
            raise SystemExit(f"decision {decision!r}: accept, reject or reopen")
        cands, seeds = self.candidates(), self.seeds()
        by_id = {c["id"]: c for c in cands}
        done = []
        for i in ids:
            c = by_id.get(i)
            seed = next((s for s in seeds if s["id"] == i), None)
            if seed is not None:                                     # an accepted seed acts as itself
                c = None
            if c is None:
                if seed is not None and decision == "reject":         # an accepted seed: archive it
                    seed["status"] = "archived"
                    done.append(i)
                    continue
                if seed is not None and decision in ("accept", "reopen"):
                    seed["status"] = "active"
                    done.append(i)
                    continue
                raise SystemExit(f"no candidate or seed {i!r} for {self.type}")
            if decision == "accept":
                seed = {k: v for k, v in c.items() if k != "status"}
                if c.get("preview_url") and not c.get("file"):
                    ext = os.path.splitext(c["preview_url"].split("?")[0])[1] or ".mp3"
                    name = c["id"].split(".", 1)[1].replace(".", "_") + ext
                    os.makedirs(self.files, exist_ok=True)
                    (fetch or _download)(c["preview_url"], os.path.join(self.files, name))
                    seed["file"] = name
                seeds = [s for s in seeds if s["id"] != i] + [dict(seed, status="active", accepted=now())]
                c["status"] = "accepted"
            else:
                c["status"] = "rejected" if decision == "reject" else "new"
            done.append(i)
        self._save_candidates(cands)
        self._save_seeds(seeds)
        return done

    @_locked
    def update(self, item_id, *, prompt=None, target=None, by="user"):
        """Edits a record's prompt (the old one goes to prompt_history) or target."""
        for kind, load, save in (("seed", self.seeds, self._save_seeds),
                                 ("candidate", self.candidates, self._save_candidates)):
            recs = load()
            for r in recs:
                if r["id"] != item_id:
                    continue
                if prompt is not None and prompt != r.get("prompt"):
                    if r.get("prompt"):
                        r.setdefault("prompt_history", []).append(dict(at=now(), by=by, prompt=r["prompt"]))
                    r["prompt"] = prompt
                if target is not None:
                    target = self._coerce_target({k: v for k, v in target.items() if v not in (None, "")})
                    problems = self.check_target(target)
                    if problems:
                        raise SystemExit("; ".join(problems))
                    r["target"] = target
                save(recs)
                return r
        raise SystemExit(f"no seed or candidate {item_id!r} for {self.type}")

    @_locked
    def add_samples(self, item_id, samples):
        """Appends rendered samples (seed/render.py) to a seed or candidate."""
        for load, save in ((self.seeds, self._save_seeds), (self.candidates, self._save_candidates)):
            recs = load()
            for r in recs:
                if r["id"] == item_id:
                    r["samples"] = r.get("samples", []) + list(samples)
                    save(recs)
                    return r
        raise SystemExit(f"no seed or candidate {item_id!r} for {self.type}")

    @_locked
    def set_exclusion(self, item_id, excluded=True, note=None):
        """Flags any item (seed, build, take, pack track) as excluded from deploy (factory/lineage.py)."""
        items = self.feedback()
        f = items.setdefault(item_id, dict(tags=[], rating=None, notes=[]))
        if excluded:
            f["excluded"] = True
            f["exclude_note"] = (note or "").strip() or None
            f["notes"].append(dict(at=now(), text="excluded" + (f": {note.strip()}" if note else "")))
        else:
            f.pop("excluded", None)
            f.pop("exclude_note", None)
            f["notes"].append(dict(at=now(), text="included again"))
        f["updated"] = now()
        self._save_feedback(items)
        return f

    @_locked
    def set_feedback(self, item_id, *, rating=None, tags=None, note=None):
        """Tags, a 1-5 rating (0 clears it) and notes for any item: a seed or candidate now, a
        variation later (its id needn't be in this store)."""
        items = self.feedback()
        f = items.setdefault(item_id, dict(tags=[], rating=None, notes=[]))
        if rating is not None:
            if not 0 <= int(rating) <= 5:
                raise SystemExit("rating is 1-5 (0 clears it)")
            f["rating"] = int(rating) or None
        if tags is not None:
            f["tags"] = sorted({t.strip().lower() for t in tags if t.strip()})
        if note:
            f["notes"].append(dict(at=now(), text=note.strip()))
        f["updated"] = now()
        self._save_feedback(items)
        return f


def _download(url, path):
    req = urllib.request.Request(url, headers={"User-Agent": "resonance-utils/0.3 (soundscape seeding)"})
    with urllib.request.urlopen(req, timeout=60) as r, open(path + ".part", "wb") as fh:
        fh.write(r.read())
    os.replace(path + ".part", path)


def seeded_types():
    """The types with a scout profile (seed/profiles.py), in catalog order."""
    from .profiles import PROFILES
    return [t for t in TYPES if t in PROFILES]
