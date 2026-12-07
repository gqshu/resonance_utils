# Soul: Suno prompts that copy the reference

Goal: a track as close as possible to the reference (`sources/soul/refs/mei-lan-eternal-soul.mp3`,
14.6 min) before any variation. Every value here comes from measuring the reference
(`soul/fingerprint.py`, plus a per-30 s profile), plus what was heard: **the melody is slow,
wordless chanting by male and female voices** (no lyrics). The measurements read it as a "sustained
lead with vibrato"; earlier prompts excluded vocals, which is why no take had voices.

## What was measured

- **Key:** D# (Eb) minor, A4 = 440. Melody notes: 82 % in Eb–Gb–Ab–Bb–Db (minor pentatonic), with B as
  a colour note.
- **Harmony:** no real progression. It drifts between Ebm, Gb, Abm, Db sus and Eb sus, with open fifths.
- **Sound:**
  - 90–94 % sustained: few plucked or struck notes.
  - The melody is wordless male and female chant: held notes, mostly from G#3 to D#6, with
    occasional vibrato.
  - Long reverb.
  - Dark: brightness centre ~670 Hz, almost nothing above 8 kHz.
  - Wide, stable stereo.
- **Pulse:** ~72 BPM. It is felt only in the two waves, as dense low rhythmic activity under a deep
  sub-bass. Elsewhere the time is free.

### Timeline

| Time | Section | What changes |
|---|---|---|
| 0:00–1:30 | Intro | Quietest (−22 dB). Drone or pad with a sparse, high, held melody. No rhythm. |
| 1:30–3:00 | Drift | Melody moves lower (G#3–A#4). Pads breathe. Slightly more motion. |
| 3:00–5:00 | Build | Brighter. Notes get denser (to ~130/min). Still no bass. |
| 5:00–8:30 | Wave 1 | Deep sub-bass enters at 5:00–5:30 (+30 dB below 60 Hz). Level up ~5 dB. Dense low pulse, peaking at 7:30. |
| 8:30–11:30 | Breakdown | Sub-bass and pulse gone. Sparse and quieter. Melody and pads only. |
| 11:30–12:00 | Rebuild | Brighter again. Motion returns. |
| 12:00–14:00 | Wave 2 | Sub-bass and pulse return. Loudest stretch. |
| 14:00–14:35 | Outro | Everything drops out and fades. |

## Suno (custom mode, v4.5 or later)

### Style of Music
```
meditative ambient, cinematic new age, slow wordless chanting by a male and a female voice, ethereal vocalise, ooh and aah, no lyrics, Eb minor pentatonic, 72 BPM, slow and spacious, warm sustained string pads and drones, open fifths and suspended chords, modal drift with no chord progression, long cathedral reverb, wide stereo, dark warm mix with soft rolled-off highs, deep sub bass and a soft low ethnic drum pulse only in the swells, slow crescendos, peaceful, emotional, healing
```

### Exclude Styles
```
lyrics, words, spoken word, rap, pop vocals, autotune, drum kit, snare, hi-hats, EDM, trap, bright, major key, upbeat, piano solo, guitar
```

### Lyrics

Leave **Instrumental** off. The bracket tags are the section plan; the vowel lines are what the voices
sing, so the chant stays wordless. Keep the vowels long and open (ooh, aah, mm), with the ellipses.

```
[Intro: soft drone, distant female voice, sparse and high, no rhythm]
(Ooh...)
(Aah...)

[Interlude: low male chant enters, slow, pads breathe]
Ooo... ooo...
Mmm...

[Build: male and female voices together, brighter, more motion, no bass or drums yet]
Aah... aah...
Ooh... aah...

[Swell: deep sub bass and a soft low drum pulse enter, voices full and warm]
Aaah... ooh...
Aaah... aah...

[Climax: voices soaring, densest and warmest, emotional peak]
Ooh... aah... ooh...

[Breakdown: drums and bass drop out, solo female voice over pads, intimate]
(Ooh...)
Mmm...

[Build: male chant returns, brighter again]
Ooo... ooo...

[Swell: sub bass and drum pulse return, both voices]
Aaah... ooh...

[Climax: loudest, voices warm and emotional]
Ooh... aah... ooh...

[Outro: voices fade, everything drops out into silence]
(Mmm...)

[End]
```

### Length and settings

- One generation runs to roughly 8 minutes. To reach ~14.5 minutes:
  1. Generate the first take.
  2. **Extend** it from about the start of the Breakdown, with the last five tags as its lyrics.
- Settings: weirdness low, style influence high.
- Make 4–6 takes. Download them into `sources/soul/refs/suno/` (git-ignored audio).
- Score each take:
  ```
  .venv/bin/python -m resonance_utils.soul.fingerprint sources/soul/refs/suno/*.mp3 --ref sources/soul/refs/mei-lan-eternal-soul.fingerprint.json
  ```

### Closest copy, for listening comparison only

Upload the reference to Suno and use **Cover** (or Extend from it). The result is a derivative of a
commercial recording: **never ship it**. Suno may also refuse a copyrighted upload. Only use it to
calibrate what "identical" means against the text-only takes.

### Licence

Tracks made on the free plan are non-commercial. To ship a track, make it on Pro or Premier; a later
subscription does not cover older songs.
