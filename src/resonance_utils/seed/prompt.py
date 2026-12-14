"""Draft prompts from a type's profile. These are first drafts: `ss seed prompt` (next) will have
Claude rewrite them against the type's prompt guide and revise them from measured takes.

A prompt is assembled most specific first, as in bnb: subject, how it develops, how full it may
get, the shared body. A metadata cluster adds the character its popular tracks share (their most
common tags) and their tempo. The Stable Audio 3 tag slate is not part of the stored prompt: the
generation step appends it (profile `sa3`).
"""

import re

from .profiles import PROFILES

# Tags that say nothing about how something sounds (or would name a source).
STOP_TAGS = {
    "seen live", "favorites", "favourite", "favorite", "love", "awesome", "beautiful", "good",
    "best", "albums i own", "my", "spotify", "youtube", "music", "instrumental", "ambient",
    "male vocalists", "female vocalists", "vocal", "vocals", "singer-songwriter", "cover",
    "soundtrack", "video game", "anime", "pop", "rock", "hip hop", "hip-hop", "rap", "edm",
    "electronic", "dance", "remix", "live", "unknown", "other", "various", "compilation",
}


def clean_tags(tags, exclude=()):
    """Lower-cased tags that describe sound: no stop words, no digits (years, decades), none
    equal to an excluded name (artists)."""
    bad = {e.lower() for e in exclude}
    out = []
    for t in tags:
        t = t.strip().lower()
        if not t or t in STOP_TAGS or t in bad or re.search(r"\d", t) or len(t) > 30:
            continue
        if any(b and b in t for b in bad):
            continue
        if t not in out:
            out.append(t)
    return out


def draft(type_id, target, tags=(), bpm=None):
    p = PROFILES[type_id]
    value = (target or {}).get(p["subject_dim"]) if p["subject_dim"] else None
    value = value or next(iter(p["subjects"]))
    subject, density, development = p["subjects"][value]
    parts = [subject]
    tags = list(tags)[:6]
    if tags:
        parts.append("Its character: " + ", ".join(tags))
    if development:
        parts.append(development)
    if bpm:
        parts.append(f"A steady, relaxed tempo around {int(round(bpm))} BPM")
    parts.append(density)
    return ". ".join(s.rstrip(".") for s in parts) + ". " + p["body"]


def sa3_prompt(type_id, prompt):
    """The prompt as Stable Audio 3 gets it: the type's tag slate appended."""
    return f"{prompt} {PROFILES[type_id]['sa3']}"
