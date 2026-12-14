"""Seeding: what a type's generation starts from (the first stage of the soundscape factory).

    seeding -> generation (Stable Audio 3) -> variation -> test -> deploy

A seed is one of three kinds:

    prompt      a text brief for text-to-audio (subject, motion, density, character)
    reference   an open-licence recording, used for its character (analysis, audio-to-audio)
    adopted     a finished open-licence track that goes straight to variation

Each seeded type keeps its seeds under sources/<type>/seeds/:

    manifest.json     the accepted seeds (committed)
    candidates.json   what scouting found, waiting for a decision (committed)
    feedback.json     tags, ratings and notes per item, from the portal (committed)
    files/            downloaded audio (git-ignored)

Scouting (`ss seed <type> scout`) fills the candidates from three places, per the type's profile
(seed/profiles.py): bnb's tuned prompts, Freesound (CC0 only) and the metadata of popular tracks
(Deezer for popularity and tempo, MusicBrainz for tags) turned into prompts. Commercial audio is
never fetched: only its metadata. `shippable` is decided here and inherited downstream.

Prompt seeds are heard, not read: `ss seed <type> render` gives each one Stable Audio 3 samples
(seed/render.py). `ss portal` (factory/portal.py) is where they are reviewed: listen, accept or
reject, edit prompts and targets, rate, tag and leave notes.
"""
