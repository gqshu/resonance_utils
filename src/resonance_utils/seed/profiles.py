"""Per-type scout profiles: what a seeded type's prompts say, and where scouting looks.

A profile is data, so adding a seeded type means adding an entry here and its spec in
pack/catalog.py, no code:

    subject_dim   the dimension whose value decides the subject (the character dimension; the
                  others - key, tempo, swell - come from transforming the audio in variation)
    subjects      {value: (subject, density, development)}: the prompt's opening, how full it may
                  get, and how it moves; development None for a bed that mustn't develop
    body          the shared closing clause
    negative      for engines that take one (only heard under guidance, cfg > 1)
    cfg           Stable Audio 3 guidance for samples (default 1.0: fastest, negative ignored)
    sa3           the Stable Audio 3 tag slate, appended at generation: SFX for sounds, Music for music
    deezer        [(query, target)]: popular tracks whose metadata becomes one prompt candidate
    freesound     [(query, target)]: CC0 recordings to listen to as references
    starters      [(ref, target, note[, source])]: tuned prompts (bnb's, by default), as prompt candidates

The wording is carried over from the bnb repo (src/bnb/background.py), where each clause was
tuned against Stable Audio 3 renders. The lessons that shaped it:

  - The subject comes first and names the instruments or source; a scene first ("a temple at
    dusk") rendered as ambience with no music.
  - Density is stated as a count ("at most one or two things at once"): "sparse" reads to the
    model as timbre. And it is stated in the positive prompt: the negative one is ignored at cfg 1.
  - A continuous bed is told to stay even; telling it to leave gaps breaks it into events.
  - Something that must move (universe) says so outright, or it renders as one flat hum.
  - No artist, composer or title ever goes into a prompt.

Learned here (2026-12-13, measured on 30 s samples): "enormous empty space", "dark" and "deep
sub-bass" render as near-silence with 60-100% of the energy under 150 Hz, dipping 15+ dB below
the median for up to half the clip. Naming audible sources (pads, choir-like formants, glassy
textures), asking for mid-range body, and a negative prompt against silence at cfg 3 gave takes
that hold within a few dB with 20-40% under 150 Hz.
"""

# ---- shared clauses (bnb) ----
RESTRAINT = (
    "Restrained and uncrowded: at most one or two things sounding at any moment, occasional and "
    "far apart, with long stretches of near-stillness between them"
)
STEADINESS = (
    "Even and unbroken throughout, one continuous texture with nothing stepping forward out of "
    "it, no separate events and no layering"
)
RELAX_FLOWING = (
    "Full but unhurried: three or four gentle layers sounding together, chords and notes "
    "overlapping and sustaining into one another with no gaps or empty stretches, always "
    "consonant and easy to listen to"
)
MOTIF_EVOLVING = (
    "A clear, pleasant melody plays over a slow chord progression underneath: a short singable "
    "phrase of a few notes, played, then answered, then varied and returned to, with the chords "
    "beneath it changing audibly every few bars and the bass note moving with them, always "
    "resolving warmly"
)
UNWIND_BODY = (
    "Calm, settled and easy rather than sleepy - spacious and unhurried, gently absorbing without "
    "ever asking for attention, the kind of thing that can sit underneath an hour of rest, "
    "meditation or quiet unwinding without ever feeling urgent."
)
UNWIND_NEGATIVE = (
    "lyrics, vocals, spoken word, rap, dramatic climax, buildup, drop, sudden transitions, "
    "aggressive, distorted, harsh, loud, frantic, chaotic, sparse, silence, gaps, fade out"
)
UNIVERSE_FLOWING = (
    "Always sounding, slowly morphing: tones gliding up and down, one layer blooming as another "
    "recedes, so it is never the same for long. Vast and unhurried, but never still and never uniform"
)
UNIVERSE_BODY = (
    "Warm, full mid-range body with airy shimmer above and gentle depth below; wide stereo, vast "
    "and weightless. A sound, not music: no beat, no drums, no melody, no voices."
)
UNIVERSE_NEGATIVE = "silence, quiet gaps, fade out, sub-bass rumble only, beat, drums, melody, voices, harsh, hiss"

# Temple: the layers every lead sits in front of (the user's 2026-12-13 brief: chanting, 木鱼,
# the temple around it, not one instrument).
TEMPLE_LAYERS = (
    "Around it, a living temple, all low and far behind the lead: a group of monks chanting softly "
    "in the distance, a wooden fish (muyu) knocked slowly and steadily, a soft hollow tok every two "
    "seconds or so, a large bronze bell struck now and then and humming away over many seconds, and "
    "the courtyard outside - light wind, a wind chime, distant birds"
)
TEMPLE_LAYERS_UNDER_CHANT = (
    "Around the chant, the temple: a wooden fish (muyu) knocked slowly and steadily in time with "
    "it, a soft hollow tok every two seconds or so, a singing bowl ringing now and then, a large "
    "bronze bell struck rarely and humming away over many seconds, and the courtyard outside - "
    "light wind, a wind chime, distant birds"
)
TEMPLE_DENSITY = (
    "Four or five quiet layers together, the lead in front and everything else soft and far "
    "behind it, never crowded and never dropping to silence"
)
TEMPLE_NEGATIVE = ("lyrics, solo singer, pop vocals, choir, drum kit, beat, electronic, synth, dramatic, "
                   "loud, harsh, silence, gaps, fade out")

SOUL_NEGATIVE = ("lyrics, words, spoken word, rap, pop vocals, solo diva, drum kit, snare, hi-hats, EDM, drops, "
                 "risers, glitch, tremolo, sudden changes, major key, bright, upbeat, scary, dissonant, "
                 "silence, gaps, fade out")

SA3_MUSIC = "TrackType: Music, VocalType: Instrumental"
SA3_SFX = "TrackType: SFX"

PROFILES = {
    "jazz": dict(
        subject_dim="energy",
        subjects={
            # bnb unwind.lounge, verbatim
            "calm": ("A late-night slow jazz quartet - soft brushed-drum swing, a warm upright bass "
                     "walking gently underneath, a Rhodes electric piano comping soft chords, and a "
                     "muted trumpet playing an unhurried, tender melody, close and intimate like a "
                     "dim, half-empty room", RELAX_FLOWING, MOTIF_EVOLVING),
            "mellow": ("A mellow early-evening jazz piano trio - a warm grand piano playing a relaxed, "
                       "singable melody over soft chords, an upright bass walking easily underneath "
                       "and brushed drums keeping a light, steady swing, relaxed and quietly "
                       "cheerful", RELAX_FLOWING, MOTIF_EVOLVING),
        },
        body=UNWIND_BODY,
        negative=UNWIND_NEGATIVE,
        sa3=SA3_MUSIC + ", Genre: Jazz",
        deezer=[("late night jazz", {"energy": "calm"}),
                ("jazz ballad piano", {"energy": "calm"}),
                ("lofi jazz", {"energy": "mellow"}),
                ("jazz piano trio relaxing", {"energy": "mellow"})],
        freesound=[("jazz piano", {"energy": "mellow"}),
                   ("upright bass jazz", {}),
                   ("brushed drums jazz", {})],
        starters=[("lounge", {"energy": "calm"}, "bnb unwind.lounge (relax)")],
    ),
    "temple": dict(
        # Not one instrument: a living Buddhist temple, one lead voice in front of the same layers.
        subject_dim="lead",
        subjects={
            "chant": ("Buddhist monks chanting together in a temple hall, a low, slow, unison sutra "
                      "chant, soft and wordless-sounding, rising and falling on a few held notes",
                      TEMPLE_DENSITY, TEMPLE_LAYERS_UNDER_CHANT),
            "guzheng": ("A solo guzheng plucking a slow, clear pentatonic melody in a Buddhist temple, "
                        "notes bending softly and left to ring into one another", TEMPLE_DENSITY, TEMPLE_LAYERS),
            "shakuhachi": ("A solo shakuhachi playing a clear, breathy, unhurried melody in a resonant "
                           "wooden Buddhist temple hall, long tones bending gently at their ends",
                           TEMPLE_DENSITY, TEMPLE_LAYERS),
            "bowls": ("Singing bowls struck softly one at a time and left to ring out, long warm overlapping "
                      "resonances shimmering in a Buddhist temple", TEMPLE_DENSITY, TEMPLE_LAYERS),
        },
        body=UNWIND_BODY,
        negative=TEMPLE_NEGATIVE,
        cfg=3.0,
        sa3="TrackType: Music, Genre: World",
        deezer=[("buddhist chant", {"lead": "chant"}),
                ("guzheng meditation", {"lead": "guzheng"}),
                ("shakuhachi meditation", {"lead": "shakuhachi"}),
                ("tibetan singing bowls", {"lead": "bowls"})],
        freesound=[("monks chanting", {"lead": "chant"}),
                   ("guzheng", {"lead": "guzheng"}),
                   ("shakuhachi", {"lead": "shakuhachi"}),
                   ("singing bowl", {"lead": "bowls"}),
                   ("wooden fish", {}),
                   ("mokugyo", {}),
                   ("temple bell", {}),
                   ("tibetan bowl", {"lead": "bowls"}),
                   ("buddhist temple ambience", {}),
                   ("monastery", {})],
        starters=[("temple", {"lead": "shakuhachi"}, "bnb unwind.temple (relax, focus), layered")],
    ),
    "universe": dict(
        subject_dim="motion",
        subjects={
            # bnb natural_sounds.universe, rewritten: bnb's wording rendered as near-silence
            "drifting": ("A dense, continuous wall of sustained synthesizer pads, soft choir-like formant "
                         "tones and bowed glassy textures, like the score of a space documentary",
                         UNIVERSE_FLOWING, None),
            "still": ("A dense, continuous drone of sustained synthesizer pads and soft choir-like formant "
                      "tones, like the hum inside a spacecraft cabin drifting through space, hanging almost "
                      "motionless, only the slowest breathing changes", STEADINESS, None),
        },
        body=UNIVERSE_BODY,
        negative=UNIVERSE_NEGATIVE,
        cfg=3.0,
        sa3=SA3_MUSIC + ", Genre: Ambient",
        deezer=[("space ambient", {"motion": "drifting"}),
                ("cosmic ambient", {"motion": "drifting"}),
                ("dark ambient space drone", {"motion": "still"})],
        freesound=[("space ambience", {"motion": "drifting"}),
                   ("deep space", {"motion": "drifting"}),
                   ("cosmic drone", {"motion": "drifting"}),
                   ("plasma wave", {"motion": "drifting"}),
                   ("space drone", {"motion": "still"}),
                   ("spaceship interior hum", {"motion": "still"}),
                   ("ambient pad evolving", {"motion": "drifting"})],
        starters=[("universe", {"motion": "drifting"}, "bnb natural_sounds.universe")],
    ),
    "soul": dict(
        # One character (the reference's, measured in soul/plan.py); the key comes from variation.
        subject_dim=None,
        subjects={
            "default": ("Slow, meditative new-age ambient music: soft wordless chanting voices, male and "
                        "female together, floating over a warm string pad and a soft low drone in a minor "
                        "pentatonic key, open fifths and suspended chords with no real chord progression, "
                        "long reverb tails, dark and warm with little brightness",
                        "Full but unhurried: three or four gentle layers sounding together, the voices "
                        "overlapping and sustaining into one another with no gaps",
                        "It moves in slow waves over minutes: a sparse opening, a wave where a deep sub-bass "
                        "and a soft low pulse around 70 BPM enter, a quiet breakdown, a second wave"),
        },
        body=UNWIND_BODY,
        negative=SOUL_NEGATIVE,
        cfg=3.0,
        sa3="TrackType: Music, Genre: New Age",
        deezer=[("meditation chanting music", {}),
                ("healing new age music", {}),
                ("spiritual ambient voices", {})],
        freesound=[("meditation chant", {}),
                   ("om chanting", {}),
                   ("ambient choir pad", {}),
                   ("drone pad meditation", {}),
                   ("tanpura drone", {})],
        starters=[("reference-character", {}, "soul/plan.py: the measured character of the reference track", "soul")],
    ),
}
