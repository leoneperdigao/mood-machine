# Watts Mode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a contemplative "Watts" mode — original Alan-Watts-style spoken-word lyrics delivered in a warm, measured English voice with lecture-hall space over a gentle lo-fi bed — plus general de-robotizing that helps all voices.

**Architecture:** Three composable config axes (a new `lyrics_style` selecting a curated Watts lyric generator; a new `watts` voice preset; configurable engine voice + vocal-reverb room) bundled by a `config/moods/watts.yaml`. A preset `deliberate_pacing` flag makes the pipeline synthesize sentence-by-sentence so existing breath/pause logic creates Watts' characteristic gaps.

**Tech Stack:** Python 3.13, numpy/scipy, edge-tts (Microsoft Neural TTS), pytest, ruff. Spec: [docs/superpowers/specs/2026-06-27-watts-mode-design.md](../specs/2026-06-27-watts-mode-design.md).

**Conventions:** Lyric generators use Python's `random` (the pipeline seeds both `random` and `np.random`). Run tests with `.venv/bin/python -m pytest`. Lint with `.venv/bin/ruff check` and `.venv/bin/ruff format`. Commit per task.

---

## File structure

- Create: `mood_machine/lyrics/watts.py` — Watts-style curated-pool lyric generator.
- Create: `tests/test_watts_lyrics.py` — generator tests.
- Create: `config/moods/watts.yaml` — convenience mood bundle.
- Modify: `mood_machine/config.py` — add `lyrics_style` + `vocals.tts_voice/tts_rate/reverb_room` defaults.
- Modify: `mood_machine/pipeline.py` — select generator by style; thread engine voice; sentence-level when `deliberate_pacing`; pass reverb room.
- Modify: `mood_machine/vocals/processor.py` — add `deliberate_pacing` field, `watts` preset, dial back `headache` vibrato.
- Modify: `mood_machine/vocals/engine.py` — `get_vocal_engine(name, voice=None, rate=None)`.
- Modify: `mood_machine/mixing/mixer.py` — configurable vocal reverb `room_size`.
- Modify: `generate_track.py` — `--lyrics {abstract,watts}` flag.
- Modify: `tests/test_sequencer.py`/others only if needed (none expected).

---

## Task 1: Watts lyric generator

**Files:**
- Create: `mood_machine/lyrics/watts.py`
- Test: `tests/test_watts_lyrics.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_watts_lyrics.py`:

```python
"""Tests for mood_machine.lyrics.watts."""

import random

from mood_machine.lyrics.watts import WattsLyricGenerator


class TestWattsLyricGenerator:
    def test_generate_verse_line_count(self):
        gen = WattsLyricGenerator()
        verse = gen.generate_verse(num_lines=5)
        lines = verse.strip().split("\n")
        assert len(lines) == 5
        for line in lines:
            assert len(line.strip()) > 0

    def test_generate_lyrics_returns_list(self):
        gen = WattsLyricGenerator()
        verses = gen.generate_lyrics(num_verses=3, lines_per_verse=4)
        assert isinstance(verses, list)
        assert len(verses) == 3
        assert all(isinstance(v, str) and v for v in verses)

    def test_generate_title(self):
        gen = WattsLyricGenerator()
        title = gen.generate_title()
        assert isinstance(title, str)
        assert len(title) > 0

    def test_deterministic_with_seed(self):
        random.seed(42)
        a = WattsLyricGenerator().generate_verse(num_lines=5)
        random.seed(42)
        b = WattsLyricGenerator().generate_verse(num_lines=5)
        assert a == b

    def test_lines_are_watts_like(self):
        # Sample many lines; they should be full sentences, not abstract fragments.
        random.seed(1)
        gen = WattsLyricGenerator()
        text = "\n".join(gen.generate_lyrics(num_verses=5, lines_per_verse=6))
        # Watts lines are sentence-length, not 2-word fragments.
        for line in text.split("\n"):
            assert len(line.split()) >= 4
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_watts_lyrics.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'mood_machine.lyrics.watts'`

- [ ] **Step 3: Write the implementation**

Create `mood_machine/lyrics/watts.py`:

```python
"""
Curated-pool spoken-word generator in the style of Alan Watts' talks.

All text here is ORIGINAL — written to evoke Watts' recurring themes and
conversational cadence, NOT transcribed from his (copyrighted) talks.  Lines are
grouped by theme and assembled into flowing passages with light, seeded variation
so output is deterministic per seed yet not identical run-to-run.

No API calls, no dependencies — combinatorial like the abstract generator.
"""

from __future__ import annotations

import random

# Original lines, grouped by Watts' recurring themes.
WATTS_LINES: dict[str, list[str]] = {
    "self_universe": [
        "You are not a drop in the ocean — you are the ocean, briefly shaped like a drop.",
        "You are the universe, taking a little while to look at itself through a pair of eyes.",
        "You didn't come into this world; you grew out of it, the way an apple grows on a tree.",
        "What you call 'you' is what the whole of everything is doing, right here, right now.",
        "The cosmos isn't out there. You are one of the ways it happens to be looking around.",
        "Behind your face is something with no face at all, and it is older than the stars.",
        "There never was a time when you were not, and there will be no time when you simply end.",
    ],
    "wave_ocean": [
        "A wave doesn't leave the sea to become a wave, and you never left the whole to be yourself.",
        "The water doesn't grasp at the wave, and the wave doesn't cling to the water.",
        "Every wave is the ocean waving; every one of us is existence, briefly standing up.",
        "You rise and you fall, and the sea is none the poorer and none the richer for it.",
        "To be a wave is to already be the ocean, all the way down.",
        "The ocean has no edge where it stops being the ocean and starts being you.",
    ],
    "play_not_work": [
        "The point of the music isn't the final note, and the point of the dance isn't the far wall.",
        "Life is not a problem to be solved. It is a game to be played, and you are already playing.",
        "The universe is not going anywhere in a hurry. It is dancing, and so, secretly, are you.",
        "Your life is not a journey to a destination. It is a song, and a song is meant to be sung.",
        "The whole thing is a kind of cosmic play, and seriousness is just forgetting you came to dance.",
        "Nobody arrives. The flower is in no rush to its end; it simply blooms and is the blooming.",
    ],
    "paradox": [
        "When you try to grasp the present it slips away, and when you let go it is suddenly all there is.",
        "The more you try to be yourself, the harder it gets. Stop trying, and there you already are.",
        "To clutch your life is the surest way to lose it; to open your hand is to hold it completely.",
        "You cannot push the river, and yet the river is carrying you the whole time.",
        "Trying to force yourself calm is like trying to flatten water with your hands.",
        "What you resist, you carry with you. What you allow, you walk straight through.",
    ],
    "impermanence": [
        "Trying to hold the present is like trying to keep water in a clenched fist.",
        "Nothing is more itself than this moment, and this moment is already quietly leaving.",
        "You are not a thing that stays. You are a happening, and happenings are made of change.",
        "The clouds never apologize for moving on, and neither should the morning.",
        "Everything that begins is already on its way to becoming something else.",
        "To be alive is to be a verb, pretending for a little while to be a noun.",
    ],
    "the_now": [
        "There is no other time than now, and there never was, and there never will be.",
        "Tomorrow and yesterday are rumors. The only place anything happens is here.",
        "You have never once lived a second that was not this one.",
        "The present moment is not a doorway to somewhere else. It is the whole house.",
        "Stop waiting for your life to begin. It has been going on this entire time.",
        "Eternity is not a long time; eternity is the depth of this exact moment.",
    ],
}

CONNECTIVES: list[str] = ["And so,", "You see,", "And remember,", "In other words,"]

WATTS_TITLES: list[str] = [
    "The Wave and the Water",
    "You Are It",
    "The Eternal Now",
    "Nothing to Hold",
    "The Cosmic Dance",
    "Out of the World, Not Into It",
    "The Sound of the Sea",
    "Already There",
    "The Play of Things",
    "This Exact Moment",
    "The Clenched Fist",
    "A Verb, Briefly a Noun",
]


class WattsLyricGenerator:
    """Assemble flowing Watts-style passages from a curated pool.

    Mirrors ``LyricGenerator``'s interface so the pipeline can swap generators.
    The *mood* argument is accepted for interface compatibility and ignored —
    the content is philosophical, not mood-specific.
    """

    def __init__(self, mood: str = "watts") -> None:
        self.mood = mood

    def generate_verse(self, num_lines: int | None = None) -> str:
        n = num_lines if num_lines else random.randint(4, 7)
        themes = random.sample(list(WATTS_LINES), k=min(3, len(WATTS_LINES)))
        pool: list[str] = []
        for theme in themes:
            pool.extend(WATTS_LINES[theme])
        random.shuffle(pool)
        chosen = pool[:n]
        # If the pool is smaller than requested, top up by reshuffling.
        while len(chosen) < n:
            random.shuffle(pool)
            chosen.append(pool[0])

        lines: list[str] = []
        for idx, line in enumerate(chosen):
            if idx > 0 and random.random() < 0.22:
                line = f"{random.choice(CONNECTIVES)} {line[0].lower()}{line[1:]}"
            lines.append(line)
        return "\n".join(lines)

    def generate_lyrics(self, num_verses: int = 2, lines_per_verse: int = 6) -> list[str]:
        return [self.generate_verse(num_lines=lines_per_verse) for _ in range(num_verses)]

    def generate_title(self) -> str:
        return random.choice(WATTS_TITLES)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_watts_lyrics.py -q`
Expected: PASS (5 tests)

- [ ] **Step 5: Lint + commit**

```bash
.venv/bin/ruff check mood_machine/lyrics/watts.py tests/test_watts_lyrics.py
.venv/bin/ruff format mood_machine/lyrics/watts.py tests/test_watts_lyrics.py
git add mood_machine/lyrics/watts.py tests/test_watts_lyrics.py
git commit -m "feat(lyrics): add Watts-style curated-pool lyric generator"
```

---

## Task 2: Select lyric generator by `lyrics_style`

**Files:**
- Modify: `mood_machine/config.py` (DEFAULTS, add `"lyrics_style": "abstract"`)
- Modify: `mood_machine/pipeline.py:70-84` (generator selection)
- Modify: `generate_track.py` (`--lyrics` flag)
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_config.py`:

```python
def test_lyrics_style_default_and_override():
    from mood_machine.config import build_config

    cfg = build_config(mood="melancholic")
    assert cfg.get("lyrics_style", "abstract") == "abstract"

    cfg2 = build_config(mood="melancholic", extra_overrides={"lyrics_style": "watts"})
    assert cfg2.get("lyrics_style") == "watts"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_config.py::test_lyrics_style_default_and_override -q`
Expected: FAIL (default missing or assertion error)

- [ ] **Step 3: Add the config default**

In `mood_machine/config.py`, add a top-level key to `DEFAULTS` (next to `"mood"`):

```python
    "mood": "melancholic",
    "lyrics_style": "abstract",  # "abstract" | "watts"
```

- [ ] **Step 4: Run config test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_config.py::test_lyrics_style_default_and_override -q`
Expected: PASS

- [ ] **Step 5: Wire the generator selection in the pipeline**

In `mood_machine/pipeline.py`, update the import and the lyrics step. Change the import line:

```python
from mood_machine.lyrics.generator import LyricGenerator
```
to:
```python
from mood_machine.lyrics.generator import LyricGenerator
from mood_machine.lyrics.watts import WattsLyricGenerator
```

Replace `lyric_gen = LyricGenerator(mood=self.config.mood)` (around line 72) with:

```python
        lyrics_style = self.config.get("lyrics_style", "abstract")
        if lyrics_style == "watts":
            lyric_gen = WattsLyricGenerator()
        else:
            lyric_gen = LyricGenerator(mood=self.config.mood)
```

- [ ] **Step 6: Add the CLI flag**

In `generate_track.py`, add an argument (after `--mood`):

```python
    p.add_argument(
        "--lyrics",
        default=None,
        choices=["abstract", "watts"],
        help="Lyric style (default: from mood config, usually abstract)",
    )
```

And in `main()`, where `extra` is assembled (near `if args.voice:`), add:

```python
    if args.lyrics:
        extra["lyrics_style"] = args.lyrics
```

- [ ] **Step 7: Smoke-test selection (no audio)**

Run:
```bash
.venv/bin/python -c "
from mood_machine.config import build_config
from mood_machine.lyrics.watts import WattsLyricGenerator
from mood_machine.lyrics.generator import LyricGenerator
cfg = build_config(mood='melancholic', extra_overrides={'lyrics_style':'watts'})
style = cfg.get('lyrics_style')
gen = WattsLyricGenerator() if style=='watts' else LyricGenerator(mood='melancholic')
print(type(gen).__name__)
print(gen.generate_verse(num_lines=4))
"
```
Expected: prints `WattsLyricGenerator` and four Watts-style lines.

- [ ] **Step 8: Run config tests + commit**

```bash
.venv/bin/python -m pytest tests/test_config.py -q
git add mood_machine/config.py mood_machine/pipeline.py generate_track.py tests/test_config.py
git commit -m "feat(lyrics): select generator via lyrics_style config and --lyrics flag"
```

---

## Task 3: Watts voice preset + `deliberate_pacing` + dial back headache vibrato

**Files:**
- Modify: `mood_machine/vocals/processor.py` (VoicePreset field, VOICE_PRESETS)
- Test: `tests/test_vocal_processor.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_vocal_processor.py`:

```python
def test_watts_preset_is_calm_and_paced():
    from mood_machine.vocals.processor import get_voice_preset

    p = get_voice_preset("watts")
    assert p.name == "watts"
    assert p.vibrato_depth_cents == 0.0  # no synthetic tremor
    assert p.deliberate_pacing is True
    assert p.pause_ms >= 500.0

def test_headache_vibrato_dialed_back():
    from mood_machine.vocals.processor import get_voice_preset

    p = get_voice_preset("headache")
    assert p.vibrato_depth_cents <= 5.0  # was 8.0 — subtler on neural voice
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vocal_processor.py -k "watts_preset or headache_vibrato" -q`
Expected: FAIL (`watts` preset missing / headache depth still 8.0)

- [ ] **Step 3: Add the `deliberate_pacing` field**

In `mood_machine/vocals/processor.py`, in the `VoicePreset` dataclass, add a field near `tempo_sync` / `phrase_gap_beats`:

```python
    # ── Pacing ────────────────────────────────────────────────────────
    deliberate_pacing: bool = False  # synth sentence-by-sentence for gaps between lines
```

- [ ] **Step 4: Dial back the headache vibrato**

In the `"headache"` preset, change `vibrato_depth_cents=8.0` to `vibrato_depth_cents=4.0` and `vibrato_onset_ms=400.0` to `vibrato_onset_ms=300.0`.

- [ ] **Step 5: Add the Watts preset**

In `VOICE_PRESETS`, after the `"clean"` entry, add:

```python
    # Watts: warm, steady, contemplative — calm spoken-word philosophy
    "watts": VoicePreset(
        name="watts",
        pitch_shift_semitones=0.0,
        pitch_drift_cents=2.0,
        vibrato_rate_hz=0.0,
        vibrato_depth_cents=0.0,
        vibrato_onset_ms=0.0,
        pace_drift=0.06,
        pace_bias=-0.05,  # unhurried
        breath_probability=0.55,
        breath_duration_ms=420.0,
        breath_volume=0.030,
        breath_pitch_hz=150.0,
        dynamic_range=0.12,
        emotional_arc=False,
        pause_ms=600.0,
        pause_variation=0.30,
        tempo_sync=True,
        phrase_gap_beats=3.0,
        chop_probability=0.0,
        bitcrush_bits=0,
        lowpass_freq=12000.0,
        highpass_freq=70.0,
        normalize_peak=0.90,
        pre_saturation=1.05,
        noise_floor=0.0,
        deliberate_pacing=True,
    ),
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vocal_processor.py -k "watts_preset or headache_vibrato" -q`
Expected: PASS

- [ ] **Step 7: Full vocal-processor suite + commit**

```bash
.venv/bin/python -m pytest tests/test_vocal_processor.py -q
git add mood_machine/vocals/processor.py tests/test_vocal_processor.py
git commit -m "feat(vocals): add calm Watts preset, deliberate_pacing flag, softer headache vibrato"
```

---

## Task 4: Configurable engine voice (`tts_voice` / `tts_rate`)

**Files:**
- Modify: `mood_machine/vocals/engine.py` (`get_vocal_engine` signature)
- Modify: `mood_machine/config.py` (vocals defaults)
- Modify: `mood_machine/pipeline.py` (pass voice/rate)
- Test: `tests/test_vocals.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_vocals.py`:

```python
def test_get_vocal_engine_sets_voice_and_rate():
    from mood_machine.vocals.engine import EdgeTTSEngine, get_vocal_engine

    eng = get_vocal_engine("edge-tts", voice="en-GB-ThomasNeural", rate="-12%")
    assert isinstance(eng, EdgeTTSEngine)
    assert eng.voice == "en-GB-ThomasNeural"
    assert eng.rate == "-12%"

def test_get_vocal_engine_voice_ignored_for_non_edge():
    # Voice/rate must not crash engines that don't accept them.
    from mood_machine.vocals.engine import get_vocal_engine

    eng = get_vocal_engine("silent", voice="en-GB-ThomasNeural", rate="-12%")
    assert eng is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_vocals.py -k "voice_and_rate or voice_ignored" -q`
Expected: FAIL (`get_vocal_engine() got an unexpected keyword argument 'voice'`)

- [ ] **Step 3: Update `get_vocal_engine`**

In `mood_machine/vocals/engine.py`, replace the signature and edge/piper branches so voice/rate apply only where supported:

```python
def get_vocal_engine(
    name: str = "edge-tts",
    voice: str | None = None,
    rate: str | None = None,
    **kwargs,
) -> VocalEngine:
    """Instantiate a vocal engine by name.

    Fallback chain: edge-tts -> piper -> gtts -> pyttsx3 -> silent.
    *voice*/*rate* apply only to edge-tts (other engines ignore them).
    """
    if name == "edge-tts":
        try:
            import edge_tts  # noqa: F401

            edge_kwargs = dict(kwargs)
            if voice:
                edge_kwargs["voice"] = voice
            if rate:
                edge_kwargs["rate"] = rate
            return EdgeTTSEngine(**edge_kwargs)
        except ImportError:
            print("[vocals] edge-tts not installed -- falling back to piper")
            name = "piper"
```

Leave the remaining `piper`/`gtts`/`pyttsx3`/`silent` branches unchanged (they already ignore `voice`/`rate` because those names are not forwarded to them).

- [ ] **Step 4: Add vocals config defaults**

In `mood_machine/config.py`, in the `"vocals"` block of `DEFAULTS`, add:

```python
        "tts_voice": "en-GB-RyanNeural",  # edge-tts voice
        "tts_rate": "-8%",                # edge-tts speaking rate
```

- [ ] **Step 5: Pass voice/rate in the pipeline**

In `mood_machine/pipeline.py`, where the engine is created (around line 94-99), read the vocals config and forward voice/rate:

```python
        engine_name = self.config.get("vocal_engine", "edge-tts")
        if engine_name is None:
            engine_name = "edge-tts"
        voc_cfg = self.config.get("vocals", {})
        if not isinstance(voc_cfg, dict):
            voc_cfg = {}
        print(f"[2/6] Synthesising vocals (engine={engine_name}) …")

        vocal_engine = get_vocal_engine(
            engine_name,
            voice=voc_cfg.get("tts_voice"),
            rate=voc_cfg.get("tts_rate"),
        )
```

- [ ] **Step 6: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_vocals.py -q`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add mood_machine/vocals/engine.py mood_machine/config.py mood_machine/pipeline.py tests/test_vocals.py
git commit -m "feat(vocals): make edge-tts voice and rate configurable via config"
```

---

## Task 5: Sentence-level synthesis when `deliberate_pacing`

**Files:**
- Modify: `mood_machine/pipeline.py` (synthesis-granularity decision)
- Test: covered by the full A/B render in Task 8 (no unit test — needs network TTS). Add a unit test for the decision helper instead.

- [ ] **Step 1: Write the failing test**

Add to `tests/test_vocals.py`:

```python
def test_deliberate_pacing_forces_sentence_level():
    # Pure decision logic: a deliberate-pacing preset should request sentence-level
    # synthesis even for a verse-level-preferring engine.
    from mood_machine.vocals.processor import get_voice_preset

    watts = get_voice_preset("watts")
    headache = get_voice_preset("headache")

    def use_sentence_level(prefers_verse_level: bool, preset) -> bool:
        return (not prefers_verse_level) or preset.deliberate_pacing

    assert use_sentence_level(True, watts) is True       # forced by pacing
    assert use_sentence_level(True, headache) is False   # stays verse-level
    assert use_sentence_level(False, headache) is True   # flat engine -> sentences
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_vocals.py::test_deliberate_pacing_forces_sentence_level -q`
Expected: FAIL only if `deliberate_pacing` missing — it exists from Task 3, so this test passes immediately and documents the intended logic. If it passes, proceed (it pins the contract the pipeline must follow).

- [ ] **Step 3: Implement the decision in the pipeline**

In `mood_machine/pipeline.py`, BEFORE the synthesis branch, read the voice preset and compute the granularity. Add the import at the top:

```python
from mood_machine.vocals.processor import VocalProcessor, get_voice_preset, split_into_sentences
```

Right after `vocal_engine = get_vocal_engine(...)` (Task 4) and before `if vocal_engine.prefers_verse_level:`, insert:

```python
        voice_name = self.config.get("voice", "headache") or "headache"
        preset_obj = get_voice_preset(voice_name)
        use_sentence_level = (not vocal_engine.prefers_verse_level) or preset_obj.deliberate_pacing
```

Then change the branch condition from:

```python
        if vocal_engine.prefers_verse_level:
```
to:
```python
        if not use_sentence_level:
```

(The existing `else:` per-sentence branch already splits with `split_into_sentences` and synthesizes each sentence — exactly what Watts needs so the processor inserts breaths/pauses between lines.)

- [ ] **Step 4: Run test + full vocals suite**

Run: `.venv/bin/python -m pytest tests/test_vocals.py -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add mood_machine/pipeline.py tests/test_vocals.py
git commit -m "feat(vocals): synthesize sentence-by-sentence for deliberate-pacing presets"
```

---

## Task 6: Configurable vocal reverb room (hall space)

**Files:**
- Modify: `mood_machine/mixing/mixer.py` (`vocal_reverb_room` param + reverb call)
- Modify: `mood_machine/pipeline.py` (pass `reverb_room`)
- Modify: `mood_machine/config.py` (vocals default)
- Test: `tests/test_mixing.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_mixing.py`:

```python
def test_mixer_accepts_vocal_reverb_room():
    import numpy as np
    from mood_machine.mixing.mixer import Mixer

    stems = {"vocals": np.zeros(1000), "kick": np.zeros(1000)}
    m = Mixer(stems=stems, vocal_reverb_room=0.7)
    assert m.vocal_reverb_room == 0.7
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_mixing.py::test_mixer_accepts_vocal_reverb_room -q`
Expected: FAIL (`unexpected keyword argument 'vocal_reverb_room'`)

- [ ] **Step 3: Add the Mixer parameter**

In `mood_machine/mixing/mixer.py`, add to `__init__` (after `vocal_reverb_wet`):

```python
        vocal_reverb_room: float = 0.35,
```
and store it:
```python
        self.vocal_reverb_room = vocal_reverb_room
```

- [ ] **Step 4: Use it in the reverb call**

In `_apply_stem_effects`, the vocals reverb call currently passes `room_size=0.35`. Change that literal to `room_size=self.vocal_reverb_room`. The call becomes:

```python
            audio = effects.reverb(
                audio,
                wet=self.vocal_reverb_wet,
                room_size=self.vocal_reverb_room,
                damping=0.7,
                sr=self.sr,
            )
```

- [ ] **Step 5: Add config default + pipeline wiring**

In `mood_machine/config.py` `"vocals"` block, add:

```python
        "reverb_room": 0.35,
```

In `mood_machine/pipeline.py`, where `Mixer(...)` is constructed, add the argument:

```python
            vocal_reverb_room=voc_cfg.get("reverb_room", 0.35),
```
(`voc_cfg` is already in scope from Task 4.)

- [ ] **Step 6: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_mixing.py -q`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add mood_machine/mixing/mixer.py mood_machine/pipeline.py mood_machine/config.py tests/test_mixing.py
git commit -m "feat(mix): make vocal reverb room configurable for hall space"
```

---

## Task 7: `config/moods/watts.yaml` bundle

**Files:**
- Create: `config/moods/watts.yaml`
- Test: `tests/test_config.py`

- [ ] **Step 1: Write the failing test**

Add to `tests/test_config.py`:

```python
def test_watts_mood_loads_and_bundles():
    from mood_machine.config import build_config

    cfg = build_config(mood="watts")
    assert cfg.get("lyrics_style") == "watts"
    assert cfg.get("voice") == "watts"
    assert cfg.get("vocals.tts_voice") == "en-GB-ThomasNeural"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_config.py::test_watts_mood_loads_and_bundles -q`
Expected: FAIL (mood file missing → falls back to default melancholic values)

- [ ] **Step 3: Create the mood file**

Create `config/moods/watts.yaml`:

```yaml
# Mood Machine — Watts preset
# Contemplative spoken-word philosophy over a gentle lo-fi bed.

mood: watts
bpm: 72
key: Am
time_signature: 4/4

lyrics_style: watts

synth:
  pad_filter_cutoff: 1300
  pad_attack: 1.4
  pad_release: 3.0
  pad_detune_cents: 8
  bass_character: warm
  drum_tone: dark

drums:
  pattern_style: sparse
  swing: 0.60
  velocity_variation: 0.18
  hihat_density: 0.4

vocals:
  tts_speed: slow
  tts_voice: en-GB-ThomasNeural   # warm, mature British
  tts_rate: "-12%"                # unhurried
  reverb_wet: 0.28
  reverb_room: 0.70               # lecture-hall space
  delay_wet: 0.05
  delay_time_beats: 3

vocal_engine: edge-tts
voice: watts

textures:
  vinyl_crackle_level: 0.10
  ambient_level: 0.10
  tape_hiss_level: 0.04

levels:                  # vocal-led: voice upfront, backing a soft bed
  kick: -5
  snare: -7
  hihat: -14
  bass: -7
  pads: -13
  vocals: 8
  textures: -22

arrangement:
  intro_bars: 8
  verse1_bars: 16
  break_bars: 4
  verse2_bars: 16
  bridge_bars: 8
  outro_bars: 8

progression:
  - { root: A, type: minor7, bars: 2 }
  - { root: C, type: major7, bars: 2 }
  - { root: D, type: minor7, bars: 2 }
  - { root: E, type: dom7,   bars: 2 }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_config.py::test_watts_mood_loads_and_bundles -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add config/moods/watts.yaml tests/test_config.py
git commit -m "feat(config): add watts mood bundle (lo-fi bed, vocal-led, Watts voice)"
```

---

## Task 8: Full verification & A/B render

**Files:** none (verification only)

- [ ] **Step 1: Full suite + lint**

```bash
.venv/bin/python -m pytest -m "not slow" -q
.venv/bin/ruff check mood_machine/ tests/
.venv/bin/ruff format --check mood_machine/ tests/
```
Expected: all tests pass; ruff check OK; format clean (run `.venv/bin/ruff format mood_machine/ tests/` if not).

- [ ] **Step 2: Render the Watts track (needs internet for edge-tts)**

```bash
.venv/bin/python generate_track.py --mood watts --seed 42 --output ab_check
```
Expected: lyrics printed are coherent Watts-style sentences; engine uses edge-tts; QUALITY OK with no failures. Listen: warm measured English voice, no tremor, audible pauses between lines, lecture-hall space, voice clearly upfront.

- [ ] **Step 3: Verify composition (Watts lyrics over a different mood)**

```bash
.venv/bin/python generate_track.py --mood melancholic --lyrics watts --voice watts --seed 7 --output ab_check
```
Expected: Watts lyrics + Watts voice over the melancholic backing — confirms the axes compose.

- [ ] **Step 4: Verify existing moods are unchanged**

```bash
.venv/bin/python generate_track.py --mood melancholic --seed 42 --vocal-engine silent --output ab_check
```
Expected: still renders; abstract lyrics; QUALITY OK (the backing from the prior work is unchanged).

- [ ] **Step 5: Final commit (if any formatting touch-ups)**

```bash
git add -A
git commit -m "chore: formatting and verification for watts mode" || echo "nothing to commit"
```

---

## Self-review notes

- **Spec coverage:** lyrics generator (T1) + selection/CLI (T2); Watts preset + de-robotizing vibrato (T3); sentence-level pacing (T3 flag + T5); engine voice (T4); hall reverb (T6); vocal-led bundle (T7); verification incl. composition + unchanged-moods (T8). All spec sections mapped.
- **Determinism:** Watts generator uses `random` (seeded by the pipeline), mirroring the abstract generator; T1 has a seed test.
- **Fallback safety:** T4 forwards `voice`/`rate` only to edge-tts; other engines never receive them.
- **No placeholders:** every code/edit step shows complete code and exact commands.
