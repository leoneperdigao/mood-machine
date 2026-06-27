# Watts Mode — Design Spec

**Date:** 2026-06-27
**Status:** Approved (design); pending implementation plan

## Context

The track's spoken-word vocals still sound robotic, and the user wants lyrics in
the style of Alan Watts' talks. The current lyric generator
([mood_machine/lyrics/generator.py](../../../mood_machine/lyrics/generator.py)) is a
template/word-bank engine producing abstract, fragmented imagery ("the hollow
shadow drifts through the static") — the opposite of Watts' flowing, conversational
philosophy. The vocals use edge-tts (Microsoft Neural TTS, already the best engine
available locally), but the default `headache` voice preset layers an artificial
~5 Hz vibrato over the neural voice, which reads as uncanny/robotic on spoken word.

**User decisions captured in brainstorming:**
- Lyrics: **original text in Watts' style**, not verbatim transcripts (his talks are
  under copyright, managed by the Alan Watts Organization — verbatim use in a
  distributed track is a licensing risk).
- Generation: **curated pool + light variation** (offline, deterministic, no new
  dependencies — consistent with the repo's all-procedural design).
- Voice: **a dedicated calm "Watts" voice preset AND** addressing the underlying
  robotic artifacts so every preset benefits.
- Backing for v1: **gentle lo-fi**. Ambient is the natural future variant.

**Intended outcome:** `--mood watts` produces a contemplative track — original
Watts-style philosophy, delivered in a warm measured English voice with lecture-hall
space over a gentle lo-fi bed — and the de-robotizing improvements help all voices.

## Non-goals
- No verbatim Watts text; no LLM/API calls; no new runtime dependencies.
- Not changing the core naturalness ceiling of edge-tts (see Caveat).
- v1 ships lo-fi only; the `watts_ambient` variant is documented, not built.

---

## Architecture: three composable pieces + one convenience bundle

The pieces are independent config axes so they compose; the mood file bundles
sensible defaults.

### 1. Watts lyric generator — `mood_machine/lyrics/watts.py`

A new generator distinct from the abstract one. A **curated pool of ~50 original
lines** I author, grouped by Watts' recurring themes:

- **self-as-universe** — the self as the cosmos experiencing itself
- **wave-ocean** — the wave/ocean non-separateness metaphor
- **play-not-work** — life as play/dance/music, not a journey to a goal
- **paradox** — letting go to hold on, the backwards law
- **impermanence** — flow, water, not gripping the present
- **the-now** — the eternal present

Assembled into flowing passages of 4–7 lines: pick a small set of themes per verse,
draw non-repeating lines, order them so an opening "framing" line leads and a
"resolving" line closes. Light per-seed variation (theme selection + line choice +
optional connective openers like "And so," / "You see,") keeps it deterministic yet
not identical run-to-run. All randomness draws from the seeded `random`/`np.random`
the pipeline seeds.

Representative tone (original, inspired-by, NOT verbatim):
- "You are not a drop in the ocean — you are the ocean, briefly shaped like a drop."
- "You didn't come into this world; you came out of it, the way a leaf comes out of a tree."
- "Stop trying to get somewhere. You are already it, and you always were."
- "The point of the music isn't the final note. The point of the dance isn't the far side of the floor."
- "Trying to hold the present is like trying to keep water in a clenched fist."
- "The self you defend so carefully is a rumor you started and forgot you started."

**Interface:** mirror `LyricGenerator` — `generate_verse(num_lines=None)`,
`generate_lyrics(num_verses, lines_per_verse)`, `generate_title()` — so the pipeline
can swap generators behind one selector.

**Selection:** new config key `lyrics_style` (`"abstract"` default | `"watts"`). The
pipeline picks the generator from this key. Add a `--lyrics {abstract,watts}` CLI flag.

### 2. Watts voice preset — `VOICE_PRESETS["watts"]`

Modeled on the existing `clean` preset
([mood_machine/vocals/processor.py](../../../mood_machine/vocals/processor.py)), tuned
for warm contemplation:
- `vibrato_*` = 0 (no synthetic tremor — the main robotic tell)
- `pitch_shift_semitones` ≈ 0, small `pitch_drift_cents` (~2) for life without wobble
- slow pacing: `pace_bias` negative (~-0.05), modest `pace_drift`
- generous spacing: larger `pause_ms` (~600) and `phrase_gap_beats` (~3)
- natural breaths kept; no lo-fi degradation (`bitcrush_bits`=0, high `lowpass_freq`)
- gentle warmth (`pre_saturation` ~1.05), tiny/no `noise_floor`
- `emotional_arc` off (Watts is steady, not building to a vent)

### 3. Configurable engine voice + hall space

- **Engine voice:** thread `vocals.tts_voice` and `vocals.tts_rate` from config into
  `get_vocal_engine(...)` (currently hardcoded `en-GB-RyanNeural` at `-8%` —
  [pipeline.py:99](../../../mood_machine/pipeline.py:99) passes no kwargs). Watts uses
  **`en-GB-ThomasNeural`** (mature, warm British) at a slow rate (~`-12%`). Defaults
  preserve current behavior for existing moods.
- **Hall reverb:** the vocal reverb `room_size` is hardcoded 0.35 (small) in the
  mixer. Add `vocals.reverb_room` config (default 0.35) and thread it through
  `Mixer` → `effects.reverb`. Watts uses a larger room (~0.7) for lecture-hall space.

### 4. General de-robotizing

- **Dial back default vibrato:** reduce the `headache` preset's vibrato depth/rate so
  the artificial tremor is subtler on neural voices (it's the biggest uncanny tell on
  spoken word).
- **Deliberate inter-line pacing (Watts):** neural engines currently send the whole
  verse as one chunk, so the processor's breath/pause-between-sentences logic never
  fires. Add a preset flag `deliberate_pacing`; when set (Watts), the pipeline
  synthesizes **sentence-by-sentence** even for verse-level engines, so the existing
  breath + pause logic inserts natural gaps between thoughts — the characteristic
  Watts cadence. This is a more robust de-robotizer than DSP pitch tricks and reuses
  code that already exists. (DSP sentence-final declination is deferred to future.)
- Existing moods keep verse-level synthesis (flag defaults off).

### Convenience bundle — `config/moods/watts.yaml`

So `--mood watts` "just works" and still composes with `--lyrics`/`--voice`:
- `bpm` ~72, calm key; warm slow pads; **sparse** warm drums (gentle lo-fi bed);
  warm soft bass; intimate textures (vinyl crackle + ambient wash).
- `lyrics_style: watts`
- `voice: watts`, `vocal_engine: edge-tts`
- `vocals: { tts_voice: en-GB-ThomasNeural, tts_rate: "-12%", reverb_wet: ~0.28,
  reverb_room: 0.7, delay_wet: low }`
- `levels`: **vocal-led** — voice clearly upfront, backing a soft bed underneath
  (like a Watts talk with music behind it), prioritising intelligibility of the words.

**Offline fallback:** Watts mode uses the **standard engine fallback chain** (edge-tts
→ piper → gtts → pyttsx3 → silent); it is *not* special-cased. edge-tts is strongly
recommended for the intended warmth — if it's unavailable the voice quality degrades
down the normal chain, same as every other mode.

---

## Components & data flow

```
config (mood watts.yaml / flags)
  ├─ lyrics_style ──► pick LyricGenerator | WattsLyricGenerator ──► verses
  ├─ vocals.tts_voice/tts_rate ──► get_vocal_engine(voice, rate) ──► raw verse audio
  ├─ voice=watts ──► VocalProcessor(preset) ──► humanised vocals (no vibrato,
  │                     slow pacing, breaths, sentence-final declination)
  └─ vocals.reverb_room ──► Mixer ──► effects.reverb(room_size) ──► hall space
```

Each piece is independently testable: the generator (text in → verses out), the
preset (a data record), the engine-voice threading (kwargs reach `EdgeTTSEngine`),
the declination DSP (array in → array out, same length), the reverb_room threading.

## Testing

- **Watts generator:** deterministic under a fixed seed; returns the requested
  verse/line counts; non-empty, varied lines; title generation works. (Mirror
  existing `tests/test_lyrics.py`.)
- **Watts preset:** present in `VOICE_PRESETS`, `get_voice_preset("watts")` returns a
  copy with vibrato disabled.
- **Engine voice config:** `get_vocal_engine("edge-tts", voice=..., rate=...)` sets
  the fields; pipeline passes config values. (No network — construct only.)
- **Declination:** output length unchanged; end-of-sentence energy/pitch reduced;
  determinism under seed.
- **reverb_room threading:** Mixer forwards the value to `effects.reverb`.
- **Mood file:** `build_config(mood="watts")` loads and merges without error and
  selects the watts lyric/voice.
- Full suite stays green (`pytest -m "not slow"`); ruff clean.

## Verification (manual A/B)

`python generate_track.py --mood watts --seed 42` and listen for: warm measured
delivery, no tremor, lecture-hall space, contemplative pacing, and coherent
Watts-style philosophy. Compare a `--voice watts` over `--mood melancholic` to
confirm composition. Confirm existing moods are unchanged (defaults preserved).

## Caveat

The intrinsic naturalness of edge-tts is a ceiling this design does not move. The
perceptual wins come from the warmer voice, slower measured pacing, real
breaths/pauses, hall space, and removing the artificial tremor. Breaking that ceiling
later would require LLM-scripted SSML or a different TTS model — out of scope here.

## Future (documented, not built)

- `watts_ambient` mood variant: beatless/near-beatless — drop drums, lean on evolving
  pads + textures for an ambient/drone or psybient bed.
