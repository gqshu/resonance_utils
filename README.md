# resonance_utils

Soundscape generators for the resonance EEG-adaptive app. The app groups interchangeable tracks
into **soundscape types** (`nature`, `transit`, `instrument`, `soul`, and the seeded `jazz`, `temple`, `universe`; the format is the app repo's
`docs/soundscape_spec.md`). Each type has one generator here, named after it, that builds its
tracks and deploys them into the type's **pack**. `nature` (rain, river, ocean, wind) and `transit`
(train, plane, car) share one pipeline (`nature/`); each builds and deploys only its own scenes. One command, `ss`, drives them all. The
generators share audio I/O, analysis, loop assembly, the carrier set, the ElevenLabs client and the
pack writer (`core/`, `pack/`), but each has its own pipeline for generating and QA.

| Type | Tracks | Status |
|---|---|---|
| `nature` | seamless texture loops with a baked 0.1–0.25 Hz swell, optional tone layer | in production |
| `instrument` | tempo-ramped hybrid ElevenLabs + procedural beds (energy `rising`) ([plan](docs/ENERGIZER_SOUNDSCAPE_GENERATOR_PLAN.md)); the calm nap music is instrument too, built outside this repo | M1: all-procedural render |
| `soul` | wordless-chant ambient for relax and focus: seed tracks plus SA3 key variants ([Suno prompts](docs/soul_suno.md)) | works; exploration only until a shippable seed |

```bash
ss list                       # the generators
ss list nature                # what a generator can build
ss gen <type> ... -h          # build into build/<type>/<id>/
ss deploy <type>|all          # ready builds -> deploy/packs/<type>/ (the type's pack)
ss pack validate | show       # check a pack, list what's in it
```

**Layout.** Inputs live in `sources/<type>/` (references, seeds, batch lists; their audio is
git-ignored), builds in `build/<type>/`, packs in `deploy/packs/<type>/` with `deploy/packs/index.json`.

**Carriers.** Nature is built against the shared carrier set in `core/slots.py` (default 110,
220 and 440 Hz, `--carrier` to change it). Instrument uses one fixed monaural carrier, 220 Hz,
with beats at 20 and 40 Hz (`instrument/config/lever_slots.yaml`). Only the three tones, 220, 240 and
260 Hz, are kept clear (±20 Hz, so 200–280 Hz), not the whole beat range. That leaves the bass
(below 180 Hz) and most of the AM band (280–1000 Hz) free. No instrument partial may also beat
against a lever tone at 12–20 or 38–42 Hz, so 180 Hz and 300 Hz are out too
(`instrument.config.partial_clash`). 220 Hz is in both sets, so the app can use it with every pack.
AM needs no slot.

### Instrument (M1)

```bash
ss list instrument                                 # params, arc profiles, music styles
ss gen instrument --seed 2 --key-root E --mode mixolydian --pulse-style broken_soft --plateau-bpm 114
ss gen instrument --length-s 30 --dry-run          # params, lever slots and bed_id only
ss gen instrument --batch sources/instrument/batches/set1.yaml
```

Each bed goes to `build/instrument/<bed_id>/`: `stems/{pad,bass,pulse,texture}.wav` (48 kHz,
24-bit, equal length, arc baked in), `preview_mix.wav`, `tempo_map.json`, `arc.json`,
`chords.json`, `pad_partials.json` (every partial kept or dropped, and why), `qa_report.json` and
`manifest.json`. A 4-minute bed renders in about a minute and is bit-identical on re-render.
Before the plateau the pad has 3 voices, from the plateau 4. It's voiced at 292–760 Hz, above
the monaural slot. Partials that would beat with the next chord's inside a native-mod band hand
over in sequence instead of crossfading. The QA is provisional (M1); the full gate is M3.

**Hybrid (M2).** `ss gen instrument --music-source elevenlabs` composes the main track and the
motif with Eleven Music (`music_v2_5`), separates the main track into six stems, keeps everything
but the drums, bass and vocals as `music`, and conforms it:
- analysis: beat grid tracked on the AI drum stem, refined to 1 ms attacks; downbeat taken from
  the bass changes; key check; chords per bar with the bass giving the root;
- surplus ramp bars dropped whole;
- a two-pass Rubber Band time-map, calibrated on the drum stem stretched alongside the music;
- notch and AM-band gain.

The AI chords then drive the pad and bass. `--reference-only` writes only `reference_mix.wav`
(the unseparated AI track with the arc gain applied). A hybrid bed folder holds both, plus
`ai_analysis.json` and `ai_stems/`. All calls are cached in `cache/el/` and logged in
`cache/el/usage.jsonl`. One bed costs about 3,800 credits plus the separation, and nothing on a
re-render. It needs `pip install soundfile soxr pylibrb` (Rubber Band is GPL: fine offline, never
in the app).

**Deploy.** `ss deploy instrument [names or bed ids] [--allow-qa-fail] [--allow-unshippable]` adds each
ready bed to the instrument pack as one track, its final mix (the one QA measured): energy `rising`,
played once from start to end. Its meta holds the key, tempo, arc phases, AI sections and failed QA checks.
- The app adds AM and monaural beats on its own bus. The mix is notched clear of the
  monaural tones at 220/240/260 Hz.
- A bed has no beat grid: its tempo ramps, so the app's tempo-locked AM can't follow it yet. The
  stems (for the plan's pad-only AM) aren't packed.
- A bed is ready when its stems match the build's hashes. The plan's `lever_compatible` tag
  gates it by default; `--allow-qa-fail` ships failing beds and records their failed checks.
- Beds with Eleven Music output are not shippable until the ElevenLabs plan is confirmed to cover
  in-app streaming of modified tracks: they need `--allow-unshippable`.
- `--batch` runs write `build/instrument/batch_<name>.json`, which maps names to bed ids.

### Soul (seed + variants)

Slow, minor-pentatonic ambient with wordless male and female chant, modelled on a commercial
reference (`sources/soul/refs/`, analysis only). The same tracks serve relax and focus; the app's beat differs.

**Seeds.** A seed is a finished track: a Suno song (the [prompts](docs/soul_suno.md)) or, for now, the
SA3 best shot.

- The manifest `sources/soul/seeds/manifest.json` is committed.
- The audio, `sources/soul/seeds/<id>.wav`, is git-ignored.
- To add a seed:
  ```bash
  python -m resonance_utils.soul.seeds add song.mp3 --id suno-xyz --source "suno: <title>" [--shippable]
  ```
  `add` converts the audio to the 44.1 kHz WAV that SA3 reads and measures the key and tempo.
- Keep `--shippable` off unless the seed was made on a paid Suno plan. The current seed,
  `sa3-ref-a2a-0p5`, is derived from the reference: explore only.

**Variants** (Stable Audio 3, local and free, [setup](#nature-with-stable-audio-3-from-real-recordings---engine-sa3)).
A variant has one musical dimension, the **key**: any minor root, e.g. `C Eb Gb`. It is made with a
Rubber Band pitch shift, formants preserved. Different SA3 takes (`--take`) of the same key give further
variety.

Everything else comes from the seed and stays fixed:

- **Pace.** Every variant keeps the seed's slow pace, and a gate checks it.
- **Voice gender.** It belongs to the seed (`--voices` on `seeds add`).
- **Voice level.** The prompt can't move it: asking for quieter against more present voices changed the vocal band by at most 0.3 dB, in no consistent direction
  (sigma 0.4-0.5, 6 Dec 2026). Variants keep the seed's balance.

```bash
ss gen soul --from-seed <id> --key C Eb Gb --take 1 2 --dry-run
ss gen soul --from-seed <id> --key C --excerpt 240:420                  # quick 3-minute test
```

**Steps per variant:**

1. Pitch-shift the seed to the key.
2. Re-render with SA3 audio-to-audio and a slow wordless-chant prompt. Long seeds go in 300 s windows
   joined by 10 s crossfades.
3. Match the seed's level.
4. Score the take. Results go to `build/soul/vary/<id>/variant.json` and `summary_<seed>.jsonl`:
   - the key landed;
   - **pace**: the take fails only if it is faster than the seed: pulse more than 3 % faster
     (half and double time count as the same pulse), harmonic change above 1.25× or note onsets
     above 1.15× the seed's. A take whose weak pulse reads slower passes. A failing take is
     re-rendered with the next SA3 seed (`--retries`, default 2);
   - closeness to the seed and to the reference;
   - **tremble**: `tremolo_db`, `warble_db`, `lr_corr`.

**Deploy.** `ss deploy soul` adds every full-length variant whose key and pace checks passed to the
soul pack, one track each (variation `{key}`, instance = the variant). It refuses variants of a seed
that isn't shippable; `--allow-unshippable` makes an exploration pack.

**`--sigma`** (SA3 init noise, capped at 0.5; default 0.4) trades closeness to the seed against change.
Measured on a 3-minute excerpt, 6 Dec 2026:

| sigma | keeps of the seed | tremble | pace |
|---|---|---|---|
| 0.4 | 0.76-0.83 | as the reference | held |
| 0.5 | 0.57-0.67 | slightly up | held |
| 0.65-0.8 | 0.13-0.36 | **back**: stereo swirl, wobble | harmony moves ~2× faster; some takes at ~80 BPM |

SA3's text-to-music output trembles: a 3-12 Hz level wobble, a narrow-band warble and incoherent stereo.
Steps, CFG and prompt wording don't change that. Audio-to-audio inherits the seed's steadiness and pace,
but only up to a sigma of about 0.5. Above that, SA3 also changes the voices, which is why gender is
chosen in the seed rather than here.

The rest of this README covers the **nature** generator. The binaural beat / AM is **not added here**: the
app's music driver adds it on its own bus.

```
 scenario prompt ──► ElevenLabs takes ──► screen ──► join ──► condition ──► <scenario>_flat.wav
   (cached in raw/)                        │
                                           ▼
                         swell @ 0.1 / 0.2 / 0.25 Hz  (+ optional tone layer that breathes with it)
                                           │
                                           ▼
                     <scenario>_0p1Hz[_tone].wav   _0p2Hz   _0p25Hz     (+ .json, _envelope.csv)
```

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # numpy + scipy: everything the nature generator needs
pip install -e '.[instrument]'   # + soundfile, soxr, rubberband, PyYAML for instrument (and soul)
pip install -e '.[dev]'          # + pytest; run `pytest` (no test calls the real API)
```

Requires Python ≥ 3.9. `ffmpeg` is needed only if the API returns MP3 (its fallback when PCM output
isn't available on your plan).

## Usage

```bash
export ELEVENLABS_API_KEY=sk_...
ss gen nature --list                           # scenarios and their prompts
ss gen nature river rain_soft --takes 8 --tone  # two scenarios, with the tone layer
ss gen transit train_smooth --tone              # a transit scene: same pipeline, transit pack
ss gen nature all --dry-run                    # show the API calls, spend nothing
ss gen nature river --tone --stems             # also write bed and tone stems
ss gen nature --from-dir my_takes/ --name cabin --profile train_smooth   # your own takes, no API
ss gen nature all --probe 2 --dry-run          # cost of testing every prompt variant
ss gen nature rain_soft --probe 3              # 3 takes per variant -> pass-rate table
ss gen nature rain_soft --variant c --tone     # build from the variant that won
```

The default model is `eleven_text_to_sound_v3` (v2 is deprecated and will be removed on 2027-03-01).
Each 30 s take costs about 1,200 credits.

**Takes are cached.** They are saved in `<out>/nature/<scenario>/raw/` and reused on every later run, so
re-running to tune the swell or tone costs nothing. Raising `--takes` buys only the missing ones.
A take is reused only if its sidecar records the same prompt and model, so editing a prompt or
switching models never silently reuses old takes. Delete `raw/` to start a scenario over.

Outputs per scenario, in `<out>/nature/<scenario>/` (`<out>/transit/` for transit scenes; default `build/`):

| File | What |
|---|---|
| `<scenario>_flat.wav` | conditioned flat bed: no swell, no tone |
| `<scenario>_<rate>Hz[_tone].wav` | one loop per rate, 48 kHz / 24-bit, −26 dBFS RMS |
| `…json` | swell, tone and profile parameters plus QA (EEG-band excess, seam, levels) |
| `…_envelope.csv` | swell phase, envelope, gain and pan at 20 Hz, for EEG alignment |
| `…_bed.wav`, `…_tonelayer.wav` | with `--stems`: the two layers at the same scale as the mix |
| `report.json` | screening results for every take, and the take order in the loop |

## Nature with Stable Audio 3, from real recordings (`--engine sa3`)

The ElevenLabs scenes all sounded alike in testing, and the measurement agrees
(`python -m resonance_utils.core.identity a.wav b.wav ...`): the seven shipped beds fall into two
noise colours, vehicles and water, with the same texture. The prompts asked for "distant,
muffled, smooth, continuous" so the takes would pass screening, and that removes what makes a
scene recognisable.

`--engine sa3` makes each take locally with Stable Audio 3 medium, through the MLX build in a
stable-audio-3 checkout (`SA3_DIR`, default `~/work/stable-audio-3/optimized/mlx`). It costs
nothing and takes about 11 s per 60 s take on Apple Silicon. Each take is **audio-to-audio from a
real recording** of the scene (`--init-noise-level` 0.6), steered by a prompt naming the scene's
signature sounds (`scenarios.SA3_SCENES`). Only recordings that pass the screens themselves are
used as references. Takes rotate through them, from a different window per seed, and go through
the same screen, join, swell and tone stages as before.

```bash
python -m resonance_utils.nature.freesound_refs  # CC0 references -> sources/nature/refs/freesound/ (+ credits.json)
ss gen nature all --engine sa3 --takes 12 --tone   # -> build/nature/<scenario>_sa3/
ss gen nature river --engine sa3 --probe 3      # pass rates only
```

- **Building and deploying:** SA3 builds go to `<scenario>_sa3`, next to the ElevenLabs ones, so
  `ss deploy nature` packs both (as instances of the same scene) for A/B testing.
- **Conditioning:** `--flatten-s` defaults to 3 s for SA3, which flattens only the swell band and
  leaves the scene's own gusts and washes (0.5 s flattens all motion below about 2 Hz). The
  1–12 Hz screen still runs on the conditioned bed.
- **Seams:** SA3 clips fade in and out, so each take is rendered 3 s longer at both ends and
  trimmed (`--sa3-trim`).
- **References:** `sources/nature/refs/` holds audio only locally and is git-ignored. Freesound files are CC0
  128 kbps previews. Pixabay files are fine as references but may not be redistributed on their own.
- **Licence:** SA3 weights use the Stability AI Community License. Check the current revenue
  threshold before shipping SA3 output.

What the 2026-11-19 runs showed:

| | Distance to own scene's references (lower = closer) | Margin over nearest other scene |
|---|---|---|
| ElevenLabs, shipped | 6.7 | −1.1 |
| SA3, text only ("smooth" prompts) | 5.3–5.7 | −0.3 to −0.9 |
| SA3, text only (signature prompts) | 4.8 | +2.1 |
| **SA3 from real recordings** | **3.1** | **+3.7** |

The screens reject much of what real water sounds like. Of 45 real recordings, about half the
rain recordings and most streams and surf fail: random 1–12 Hz flicker, patter transients and
wave swell. That limits which references can be used, and how much water character survives.

## Packs for the app

A pack is what the app loads: one per soundscape type, in `deploy/packs/<type>/`, holding the type's
spec and its tracks, each an AAC `.m4a` with a meta `.json`. The format is defined in the app repo's
`docs/soundscape_spec.md`; `pack/` writes and checks it. Which packs go into the APK and which are
downloaded is decided in the app.

```bash
ss deploy nature                 # ready builds -> deploy/packs/nature/ (likewise transit, instrument, soul)
ss deploy all                    # every generator
ss deploy nature --derive-flat   # add a flat (swell_hz 0) track to the loops that have none (also transit)
ss pack validate                 # every pack: files, hashes, type specs, track meta
ss pack show deploy/packs/nature # values and track counts
```

- **Track meta** carries the variation (e.g. `{scene: airplane, swell_hz: 0.2}`), the instance (e.g.
  `airplane.v2`), the app's loudness and fade span (measured on the encoded file, as the app's
  `TrackProfile` does), `carriers_hz`, swell troughs, the beat grid and the licence.
- **Merging.** A deploy adds its tracks to the type's pack and keeps the rest; deploying the same
  build again replaces its tracks. `--clean` starts the pack from this deploy only.
- **Nature deploy.** Each build is one instance of its scene (`<scene>.b<hash>`), with one track per
  swell rate. The scene is the build's name without an engine suffix (`rain_soft_sa3` is `rain_soft`)
  and must be in `pack/catalog.py`; `--scene` names it for a build called something else.
- **The import** copies `../resonance/app/src/main/assets` (`--assets` to change it) byte for byte,
  keeping each file's `profiles.json` profile. Scenes come from the file names, as the app files
  them today: `backgrounds/` by keyword, `napscenes/` by `<scene>[_v<k>]_<rate>Hz`.
- **Versions.** Each rebuild bumps the pack's `version`. A pack is built in `<pack>.partial` and
  swapped in only when it's complete, so a failed build keeps the old one. `deploy/packs/index.json`
  lists every pack with its version, size and the sha256 of its `pack.json`.
- **Licences.** A track whose licence isn't `shippable` is refused unless `--allow-unshippable`.
- `pack/profile.py` replaces the app's `tools/prepare_soundscapes.py` (encoding and profiles).
- The packs' JSON is committed; their audio (`deploy/**/*.m4a`) is git-ignored.

## The factory: `ss portal`

One page for every type, at every stage: **seeds** (what a type is made from), **builds** (what
its generator left in `build/<type>/`) and the **pack** (`deploy/packs/<type>/`). Listen to
anything, rate it, tag it and leave notes for Claude (`sources/<type>/seeds/feedback.json`).
Buttons with a dashed border run `ss` commands as background jobs (one at a time, logs in
`build/jobs/`, `ss jobs` lists them): scouting, rendering samples, deploying builds, validating
packs. Nature, transit and soul still keep their seeds with their generators, so their seeds are
read-only there; jazz, temple and universe use the seed store below.

```
ss portal            # http://127.0.0.1:8770
ss jobs [ID]         # what the page ran, or one job's log
```

Generation for the seeded types (`seed/gen.py`): every accepted seed becomes full-length Stable
Audio 3 takes in `build/<type>/<seed>_<prompt hash>/`, closed into seamless loops for the bed
types, each checked (dropouts, sub-bass, level swings, loop seam) and replaced with the next SA3
seed when it fails. About 15 s per 5-minute take on this Mac.

```
ss gen temple                              # every accepted seed: 3 passing 300 s takes each
ss gen temple temple.bnb.temple --takes 4 --seconds 240
```

Lineage (`factory/lineage.py`): every build, take and pack track traces back to its seed (seed →
build → take → pack track). Excluding anything excludes everything that came from it: deploys skip
it, and `prune` removes tracks already in a pack. In the portal: the Exclude buttons, and a seed's
"→ builds" link.

```
ss lineage soul                               # the tree, with what is excluded and why
ss lineage temple exclude temple.bnb.temple --note "harp-like guzheng"
ss lineage temple prune                       # drop excluded tracks from deploy/packs/temple/
```

Soul's seeds live in the same seed store now (`sources/soul/seeds/`, adopted seeds for its key
variants; `soul/seeds.py` reads them), so soul is scouted and reviewed like the others.

## Seeding (jazz, temple, universe)

The seeded types are built by one pipeline: **seeding -> generation (Stable Audio 3) -> variation
-> test -> deploy**. Seeding is done; the other stages come next. A seed is a `prompt` (a text brief),
a `reference` (an open-licence recording) or `adopted` (a finished open-licence track); each type
keeps them in `sources/<type>/seeds/` (`manifest.json`, `candidates.json`, `feedback.json`
committed; audio in `files/`, git-ignored).

```bash
ss seed list                              # the seeded types, with counts
ss seed temple scout                      # bnb prompts + Freesound CC0 + popular-track metadata
ss seed temple scout --source bnb,deezer  # without Freesound (it needs FREESOUND_API_KEY in .env)
ss seed temple list                       # candidates waiting, and seeds
ss seed temple render                     # 3 Stable Audio 3 samples (30 s) of every prompt that has none
ss seed temple accept temple.freesound.123   # downloads its preview into files/
ss seed temple add --id my-take --prompt "..." --target instrument=guzheng
ss seed temple feedback                   # what was left in the portal
ss portal                                 # http://127.0.0.1:8770: listen, accept, edit (Save & render), rate, tag, notes
```

Where scouting looks, per type (`seed/profiles.py`):
- **bnb**: the tuned prompts of the old bnb repo (`unwind.lounge`, `unwind.temple`,
  `natural_sounds.universe`).
- **Freesound**: CC0 recordings only, most downloaded first, as references.
- **Popular tracks**: Deezer search, ranked by popularity, with tempo; MusicBrainz tags. Only the
  metadata is used, to draft one prompt per query. Commercial audio is never downloaded.

`shippable` is decided at the seed (CC0, public domain, our own prompts) and inherited downstream.
Prompts are drafts until `ss seed prompt` (next) has Claude rewrite and revise them from measured takes.

## Nature: the three stages

### 1. Bed (`bed.py`)

The generator supplies **texture only**: every prompt ends with a "constant level, no swelling" line.
Each take is screened, and every check is measured as **excess over a phase-randomised surrogate**
(a stationary copy with the same spectrum), so ordinary noise fluctuation scores about 0. A take is
rejected for:

- a **regular** rhythm in the 1–12 Hz EEG band (one sharp line, e.g. a train's clack): strict;
- **random** 1–12 Hz flicker above 0.8 dB. This was 0.3 dB, an untuned guess that rejected
  smooth rain. Random patter does not drive a steady-state EEG response;
- excess transients, a tonal line within ±20 Hz of any carrier, near-silence or clipping.

Each comparison averages 3 surrogates, so borderline takes don't flip between pass and reject
on luck. Thresholds live in `bed.THRESH`.

Screening results are stored in each take's sidecar JSON, keyed by the thresholds and the
measurement version, so a rebuild re-screens only new takes or takes judged under other settings.
The result does not depend on the carrier: hum is measured separately and cached per carrier, so
adding a carrier costs one spectrum per take, not a re-screen.

Passing takes are shuffled and joined with equal-power crossfades into a loop whose length is a
whole multiple of 20 s (the shortest length holding whole waves at 0.1, 0.2 and 0.25 Hz). Then
the bed's slow level is flattened in 6 frequency bands (0.5 s RMS each, so a built-in swell loses
its brightness swing too), transients are capped at +6 dB, a −6 dB ⅓-octave notch is cut at each
carrier, and the level is normalised. All of it is circular, so the loop stays seamless.

A take whose only problem is its own swell (in loudness or brightness) is not rejected outright.
It is conditioned and screened again, and kept if both swells fall below 0.75 dB.

Takes can pass screening and still sound like different places. A bed is joined only from the
largest set of passing takes whose octave-band balance matches within 10 dB in every **audible**
octave (one holding more than −30 dB of the take's power). The others are reported as tonal
outliers: one ocean take was pure low rumble, 50 dB short on treble. A static EQ, at most 6 dB
per octave, then pulls each kept take toward the group's median balance and level, so the
crossfades don't change timbre. The first rule (5 dB in all octaves, no EQ) rejected 13 of the 18
passing train, car and wind takes, mostly over treble 45 dB down. Tonal settings are not part of
the screening cache key, so tuning them never re-screens.
`--variant a,b,c` draws on several prompt variants at once, and this matching decides which takes join.

### Prompting for pass rate

Each scenario has a few prompt variants (`ss gen nature --list`). Run `--probe N` to measure them, then
build from the winner with `--variant`. Probe takes stay cached, so they count towards the build.
What the screening has shown so far:

- **Close, discrete sources fail.** Rain "on a tent roof" failed 6/6 on transients (+50–120/min).
  Distance and an enclosure ("heard through a closed window") brought transients to about 0.
- **Periodic sources keep their rhythm.** Surf comes back with its own ~0.15 Hz swell. The
  conditioning removes the loudness part, but only part of the brightness part.
- **Grainy textures flicker a little.** Smooth v3 rain takes measure 0.2–0.8 dB of random
  1–12 Hz flicker, with no periodic line. That is why the flicker limit is 0.8 dB.
- **Name only what you want to hear.** Text-to-audio models tend to add what a prompt mentions,
  even when it is negated ("no seagulls"). Variants `b`/`c` describe the setting and atmosphere
  positively, which is what the ElevenLabs v3 guidance recommends.

### 2. Swell (`swell.py`)

| Rate | Depth | Brightness dip | Sway | Rise share |
|---|---|---|---|---|
| 0.10 Hz (6 breaths/min) | 8 dB | 6 dB | 0 | 40 % |
| 0.20 Hz | 6 dB | 5 dB | ±0.15 | 38 % |
| 0.25 Hz (rocking rate) | 5 dB | 4 dB | ±0.25 | 35 % |

These are scaled per scenario by its profile (`scenarios.py`: `depth`, `tilt`, `pan`, `xover`).
The swell is asymmetric (the rise is shorter than the fall, like an exhale). Treble above `xover`
dips in each trough. The period drifts by about 3 % and each wave's depth by about 10 %, but the
wave count over the loop stays exact. All rates use the **same bed**, so the app can crossfade
between rates at a trough.

### 3. Tone layer (`tone.py`, `--tone`)

A warm, open drone of stacked just fifths and octaves (default root 88 Hz, chord `1,3/2,2,3,4`),
with soft 1/h² harmonics and three copies per partial detuned by 0.06 Hz, spread across the stereo
field for slow shimmer. It swells with the bed (`--tone-swell`, default 0.6× the bed's depth), and
its upper harmonics fade in toward each crest. The default level is −12 dB under the bed (`--tone-db`).

Safety rules, enforced automatically (any dropped partial is listed in the JSON):

- no partial within ±20 Hz of any binaural carrier the app may use;
- no two partials 0.5–20 Hz apart: that spacing beats as amplitude modulation in the EEG band,
  sleep spindles included. Coinciding partials are merged;
- every frequency is snapped to a whole number of cycles per loop, so the layer loops sample-exactly.

Changing `--tone-root` or `--tone-chord` is safe: offending partials are dropped and reported.
The default root changed from 55 Hz (A) to 88 Hz for the default carriers 110, 220 and 440 Hz.
Those carriers are octaves of A, so an A root puts partials right on them. With the default chord,
only roots of about 43.5–44 Hz or 87–90 Hz keep every partial at least 20 Hz from all three. 88 Hz
has the widest margin (22 Hz) and stays audible on small speakers.

## Design rules

- **No added modulation in 1–12 Hz.** A 1–12 Hz envelope evokes steady-state responses in exactly the
  theta/alpha bins the controller reads. Swells at 0.1–0.25 Hz sit far below the 2 Hz band-power floor.
- **Keep every possible carrier clear.** `--carrier` lists every binaural carrier the app may use
  (default `110 220 440`), so it can choose one per session from a single set of files. The bed is
  notched −6 dB in a ⅓-octave around each. That removes 0.4–1.7 dB of the bed's power, against
  0.1–0.8 dB for one notch, and the level is normalised back. Takes with tonal lines near any carrier
  are rejected, and the tone layer avoids all of them. A carrier outside the list may beat against
  the tone layer: rebuild with it added (no credits, just CPU).
- **No crashes.** The swell's attack is at least 1 s, its depth is bounded and transients are capped.
  Sudden events can cause arousals.
- **Loop-safe everything.** Circular processing, whole-wave loop lengths, equal-power crossfades.
  Never MP3, whose encoder padding breaks gapless loops. Packs ship AAC in `.m4a`, as the app's
  bundled loops always have.
- **Log the stimulus.** Every output has its exact envelope in the CSV, for EEG alignment.

## Evidence and claims

| Claim | Status |
|---|---|
| Slow rocking at **0.25 Hz** speeds sleep onset and lengthens N2 in naps | Shown with a *physically rocking bed* (Bayer et al., Curr Biol 2011). The audio-only analogue (swell + sway) is a **hypothesis**. |
| 0.1 Hz swell paces breathing toward ~6 breaths/min | Plausible from the resonance-breathing / HRV literature; not sleep-validated. |
| Broadband nature beds help sleep | Evidence is low quality and mostly from masking (Riedy et al. 2021). All-night loud broadband noise reduced REM (Basner et al. 2026). In a ~30 min nap, REM barely occurs. |

Treat rate, sway and tone on/off as **randomised bandit arms**, and judge them against sleep-onset
latency, N3 creep and post-nap alertness. Make no entrainment claims from these tools.

## Licensing of sound sources

- **ElevenLabs:** commercial use requires generating on a **paid plan**.
- **Freesound:** licences are per file (CC0 / CC-BY / CC-BY-NC). Never use NC files.
- **Stock libraries:** many forbid standalone distribution, and some explicitly ban sleep or noise
  apps. Get written confirmation before using them with `--from-dir`.
- **Own recordings:** cleanest.

## Repository layout

```
src/resonance_utils/
├── cli.py            # `ss`: list | gen | deploy | pack, dispatching to the generator registry
├── core/             # shared by every generator
│   ├── types.py      # generator contract + lazy registry (one per app type)
│   ├── audio_io.py   # WAV I/O, decoding API audio, normalisation
│   ├── analysis.py   # block envelopes, band stats, surrogates, octave balance
│   ├── loop.py       # equal-power crossfades, exact-length seamless loops
│   ├── slots.py      # shared carriers + guards, carrier notch
│   ├── elevenlabs.py # API client: auth, retry, PCM fallback signal, usage log (cache/el/usage.jsonl)
│   ├── cache.py      # content-addressed request cache (instrument)
│   ├── layout.py     # sources/<type>/, build/<type>/, deploy/packs/<type>/
│   └── deploy.py     # timestamps, file hashes
├── pack/             # app packs: profile.py (encode, TrackProfile), catalog.py (the app's types),
│                     # writer.py (write, merge, validate, index), cli.py (ss pack)
├── nature/           # gen.py, deploy.py, bed.py, swell.py, tone.py, scenarios.py, freesound_refs.py
├── instrument/       # config.py (params, bed_id), type.py, deploy.py, config/*.yaml; pipeline per the plan
├── soul/             # plan.py, fingerprint.py, seeds.py, vary.py, pack.py (deploy), type.py
└── legacy/           # earlier tools, kept for reference: real-time EEG SwellEngine
                      # (swell_engine.py), ocean_gen.py, elevenlabs_bed_builder.py
sources/              # inputs per type: nature/refs, soul/refs + soul/seeds, instrument/batches
tests/                # golden nature build (bit-identical outputs), packs, CLI, core client/cache
```

Adding a type: add its spec to `pack/catalog.py`, create `resonance_utils/<type>/type.py` with a
`SoundscapeType` subclass, and add it to `core/types.REGISTRY`. Its builds go to `build/<type>/<id>/`
and its deploy adds tracks to `deploy/packs/<type>/` through `pack.writer.PackWriter`.

## Status

v0.2.0. Run against the live API on `rain_soft` and `ocean_distant` (model v2). The API returns
**interleaved stereo** PCM, which the first version decoded as mono, so those takes played at half
speed, an octave low. Fixed: PCM channels are now inferred from the sample count, and WAV is read
from its header. The cached takes were repaired in place, and the originals are kept in
`raw/misdecoded/`.

Built on v3 for carriers 110, 220 and 440 Hz, all seven scenarios: `river`, `rain_soft` (80 s
loops), `ocean_distant`, `airplane`, `train_smooth`, `car_night` (100 s) and `wind_pines` (120 s).
Rain lost one take, which had a hum line at 237 Hz, next to the 220 Hz carrier.
