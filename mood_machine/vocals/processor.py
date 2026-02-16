"""
Vocal processor — humanised, expressive vocal textures.

Transforms flat TTS into something that sounds like a real person venting —
with breath, vibrato, pace variation, and emotional dynamics.

Inspired by Headache / Vegyn / Burial's vocal treatments, but prioritising
*soul* over effects: the voice should feel anxious, present, and human.

Processing chain
~~~~~~~~~~~~~~~~

**Per-sentence** (applied before assembly):
  1. Trim silence from TTS edges
  2. Pitch shift (librosa phase-vocoder when available, scipy fallback)
  3. Vibrato / tremor — time-domain pitch modulation with organic jitter
  4. Per-sentence pace variation (time-stretch ± drift)
  5. Per-sentence dynamic contour (some louder, some quieter)

**Assembly:**
  6. Insert synthesised breath sounds between sentences
  7. Add natural pauses with subtle variation

**Global post-processing:**
  8. EQ (bandpass)
  9. Subtle lo-fi (optional bitcrush / SR reduction)
  10. Gentle saturation
  11. Rare stutter/glitch (much less than before)
  12. Noise floor for analog warmth
  13. Final normalise
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import butter, sosfilt

from mood_machine.synth.core import SAMPLE_RATE

# Try high-quality pitch/time manipulation from librosa
try:
    import librosa  # type: ignore[import-untyped]

    _HAS_LIBROSA = True
except ImportError:
    _HAS_LIBROSA = False


# ========================================================================= #
#  Text helpers
# ========================================================================= #


def split_into_sentences(text: str) -> list[str]:
    """Split a verse/paragraph into individual sentences for per-sentence TTS.

    Keeps punctuation attached so TTS intonation is natural.
    """
    # Split on sentence-ending punctuation followed by whitespace
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    # Keep only fragments with real content (>5 chars)
    sentences = [s.strip() for s in parts if len(s.strip()) > 5]
    # If nothing split (no punctuation), return the whole text as one "sentence"
    return sentences if sentences else [text.strip()]


def _trim_silence(
    audio: np.ndarray,
    threshold: float = 0.015,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Trim leading/trailing silence from a TTS clip, keeping a tiny margin."""
    above = np.abs(audio) > threshold
    if not np.any(above):
        return audio
    first = int(np.argmax(above))
    last = len(audio) - int(np.argmax(above[::-1]))
    # Keep ~20 ms margin on each side to avoid cutting transients
    margin = int(0.020 * sr)
    first = max(0, first - margin)
    last = min(len(audio), last + margin)
    return audio[first:last]


# ========================================================================= #
#  Voice presets
# ========================================================================= #


@dataclass
class VoicePreset:
    """Defines the character of a processed voice."""

    name: str = "headache"

    # ── Pitch ──────────────────────────────────────────────────────────
    pitch_shift_semitones: float = -0.5  # negative = lower (gentle for neural TTS)
    pitch_drift_cents: float = 8.0  # random micro-detuning per sentence

    # ── Humanisation: vibrato / tremor ────────────────────────────────
    vibrato_rate_hz: float = 5.0  # LFO speed (5-7 Hz = anxious tremor)
    vibrato_depth_cents: float = 8.0  # pitch wobble depth (subtle for neural TTS)
    vibrato_onset_ms: float = 400.0  # ramp-in so vibrato appears naturally

    # ── Humanisation: pace / timing ───────────────────────────────────
    pace_drift: float = 0.10  # 0-0.4, how much sentence speed varies
    pace_bias: float = 0.0  # positive = tends faster (anxious rushing)

    # ── Humanisation: breath ──────────────────────────────────────────
    breath_probability: float = 0.70  # chance of audible breath between sentences
    breath_duration_ms: float = 350.0
    breath_volume: float = 0.035
    breath_pitch_hz: float = 180.0  # low resonance = chest breath

    # ── Humanisation: dynamics ────────────────────────────────────────
    dynamic_range: float = 0.20  # sentence-to-sentence loudness variation
    emotional_arc: bool = True  # build intensity across the verse

    # ── Sentence pauses ───────────────────────────────────────────────
    pause_ms: float = 380.0  # base silence between sentences
    pause_variation: float = 0.30  # random ± fraction

    # ── Tempo sync ────────────────────────────────────────────────────
    tempo_sync: bool = True
    phrase_gap_beats: float = 2.0

    # ── Granular / chop (very sparse — human first, glitch second) ───
    chop_probability: float = 0.04
    stutter_repeats: int = 2
    stutter_grain_ms: float = 60.0

    # ── Lo-fi degradation (subtle) ───────────────────────────────────
    bitcrush_bits: int = 0  # 0 = off
    sample_rate_reduction: int = 0
    lowpass_freq: float = 10000.0
    highpass_freq: float = 100.0

    # ── Dynamics ──────────────────────────────────────────────────────
    normalize_peak: float = 0.90

    # ── Texture ───────────────────────────────────────────────────────
    pre_saturation: float = 1.08
    noise_floor: float = 0.004

    # ── Formant EQ (voice presence + warmth) ─────────────────────────
    presence_boost_db: float = 3.0  # peak at ~3kHz, voice "cuts through"
    warmth_boost_db: float = 2.0  # peak at ~250Hz, chest resonance

    # ── Room tone (convolution-based spatial feel) ───────────────────
    room_tone: float = 0.08  # wet amount (0 = off)

    # ── Content-aware pauses ─────────────────────────────────────────
    content_aware_pauses: bool = True  # vary pause length by punctuation

    # ── Emotional word emphasis ──────────────────────────────────────
    word_emphasis: bool = True  # detect + emphasise emotionally charged words

    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Named presets
# ---------------------------------------------------------------------------

VOICE_PRESETS: dict[str, VoicePreset] = {
    # Headache: anxious, venting, present — the "main character" voice
    "headache": VoicePreset(
        name="headache",
        pitch_shift_semitones=-0.5,
        pitch_drift_cents=8.0,
        vibrato_rate_hz=5.0,
        vibrato_depth_cents=8.0,
        vibrato_onset_ms=400.0,
        pace_drift=0.10,
        pace_bias=0.03,  # slightly rushed = anxious energy
        breath_probability=0.75,
        breath_duration_ms=320.0,
        breath_volume=0.040,
        breath_pitch_hz=170.0,
        dynamic_range=0.30,
        emotional_arc=True,
        pause_ms=380.0,
        pause_variation=0.35,
        chop_probability=0.03,
        stutter_repeats=2,
        stutter_grain_ms=60.0,
        bitcrush_bits=0,  # no bitcrush — preserve TTS clarity
        lowpass_freq=10000.0,
        highpass_freq=100.0,
        normalize_peak=0.92,
        pre_saturation=1.10,
        noise_floor=0.004,
        presence_boost_db=3.0,
        warmth_boost_db=2.0,
        room_tone=0.08,
        content_aware_pauses=True,
        word_emphasis=True,
    ),
    # Spectral: dreamy, slow, introspective — dissociated monologue
    "spectral": VoicePreset(
        name="spectral",
        pitch_shift_semitones=-1.5,
        pitch_drift_cents=10.0,
        vibrato_rate_hz=3.5,
        vibrato_depth_cents=12.0,
        vibrato_onset_ms=500.0,
        pace_drift=0.08,
        pace_bias=-0.03,  # slightly slow, contemplative
        breath_probability=0.60,
        breath_duration_ms=450.0,
        breath_volume=0.030,
        breath_pitch_hz=160.0,
        dynamic_range=0.20,
        emotional_arc=True,
        pause_ms=500.0,
        pause_variation=0.25,
        chop_probability=0.02,
        stutter_repeats=2,
        stutter_grain_ms=100.0,
        bitcrush_bits=0,
        lowpass_freq=8000.0,
        highpass_freq=100.0,
        normalize_peak=0.85,
        pre_saturation=1.08,
        noise_floor=0.006,
        presence_boost_db=1.5,  # softer presence, more dreamlike
        warmth_boost_db=3.0,  # extra warmth for dreamy quality
        room_tone=0.15,  # more room feel, more distance
        content_aware_pauses=True,
        word_emphasis=False,  # no emphasis — everything feels equal in a dream
    ),
    # Broken Radio: jittery, claustrophobic, nervous — paranoid narrator
    "broken_radio": VoicePreset(
        name="broken_radio",
        pitch_shift_semitones=-0.5,
        pitch_drift_cents=6.0,
        vibrato_rate_hz=6.0,
        vibrato_depth_cents=10.0,
        vibrato_onset_ms=200.0,
        pace_drift=0.15,
        pace_bias=0.08,  # rushing, nervy
        breath_probability=0.85,
        breath_duration_ms=280.0,
        breath_volume=0.045,
        breath_pitch_hz=200.0,
        dynamic_range=0.35,
        emotional_arc=True,
        pause_ms=300.0,
        pause_variation=0.40,
        chop_probability=0.08,
        stutter_repeats=3,
        stutter_grain_ms=45.0,
        bitcrush_bits=10,
        sample_rate_reduction=16000,
        lowpass_freq=6000.0,
        highpass_freq=200.0,
        normalize_peak=0.88,
        pre_saturation=1.4,
        noise_floor=0.012,
        presence_boost_db=4.0,  # aggressive presence, claustrophobic
        warmth_boost_db=1.0,  # less warmth, more midrange
        room_tone=0.04,  # tiny room, close
        content_aware_pauses=True,
        word_emphasis=True,
    ),
    # Clean: minimal processing, natural — just breaths and pacing
    "clean": VoicePreset(
        name="clean",
        pitch_shift_semitones=0.0,
        pitch_drift_cents=0.0,
        vibrato_rate_hz=0.0,
        vibrato_depth_cents=0.0,
        pace_drift=0.05,
        pace_bias=0.0,
        breath_probability=0.50,
        breath_duration_ms=300.0,
        breath_volume=0.025,
        breath_pitch_hz=180.0,
        dynamic_range=0.10,
        emotional_arc=False,
        pause_ms=350.0,
        pause_variation=0.20,
        chop_probability=0.0,
        bitcrush_bits=0,
        lowpass_freq=12000.0,
        highpass_freq=80.0,
        normalize_peak=0.85,
        pre_saturation=1.0,
        noise_floor=0.0,
        presence_boost_db=1.0,
        warmth_boost_db=1.0,
        room_tone=0.0,
        content_aware_pauses=False,
        word_emphasis=False,
    ),
}


def get_voice_preset(name: str) -> VoicePreset:
    """Return a *copy* of a named preset (falls back to ``headache``)."""
    return copy.deepcopy(VOICE_PRESETS.get(name, VOICE_PRESETS["headache"]))


# ========================================================================= #
#  Vocal Processor
# ========================================================================= #


class VocalProcessor:
    """Transforms raw TTS into humanised vocal textures.

    Two main entry points:

    * ``process_verse_sentences(sentence_audios)`` — takes a list of
      per-sentence numpy arrays, applies per-sentence humanisation, inserts
      breaths/pauses, and returns a single concatenated verse audio.

    * ``process_verses(verse_sentence_lists)`` — batch version that
      processes multiple verses.

    * ``process(audio)`` — legacy: process a single contiguous audio clip.
    """

    def __init__(
        self,
        preset: str | VoicePreset = "headache",
        bpm: float = 73.0,
        sr: int = SAMPLE_RATE,
    ) -> None:
        if isinstance(preset, str):
            self.preset = get_voice_preset(preset)
        else:
            self.preset = copy.deepcopy(preset)
        self.bpm = bpm
        self.sr = sr
        self.beat_duration = 60.0 / bpm  # seconds per beat

    # ================================================================== #
    #  Public API
    # ================================================================== #

    def process_verse_sentences(
        self,
        sentence_audios: list[np.ndarray],
        sentence_texts: list[str] | None = None,
    ) -> np.ndarray:
        """Humanise individual sentence audios and assemble into one verse.

        This is the **primary entry point** — it gives per-sentence control
        over pace, pitch, dynamics, and inserts breaths between sentences.

        Parameters
        ----------
        sentence_audios:
            List of per-sentence numpy arrays from the TTS engine.
        sentence_texts:
            Optional list of sentence strings (same length as audios).
            When provided, enables content-aware pauses and emotional
            word emphasis.
        """
        if not sentence_audios:
            return np.zeros(self.sr, dtype=np.float64)

        n_sentences = len(sentence_audios)

        # --- Pre-compute per-sentence parameters --------------------------
        pace_factors = self._sentence_pace_factors(n_sentences)
        dynamic_gains = self._sentence_dynamic_gains(n_sentences)
        pitch_drifts = self._sentence_pitch_drifts(n_sentences)

        # --- Process each sentence ----------------------------------------
        processed_parts: list[np.ndarray] = []

        for i, raw in enumerate(sentence_audios):
            sent = raw.astype(np.float64).copy()

            # Trim TTS silence
            sent = _trim_silence(sent, sr=self.sr)
            if len(sent) < 100:
                continue

            # 1. Pitch shift (base + per-sentence drift)
            sent = self._pitch_shift(sent, extra_cents=pitch_drifts[i])

            # 2. Time-stretch for pace variation
            factor = pace_factors[i]
            if abs(factor - 1.0) > 0.02:
                sent = self._time_stretch(sent, factor)

            # 3. Vibrato / tremor
            sent = self._apply_vibrato(sent)

            # 4. Dynamic contour
            sent *= dynamic_gains[i]

            # 5. Emotional word emphasis (per-sentence, needs text)
            if self.preset.word_emphasis and sentence_texts and i < len(sentence_texts):
                sent = self._apply_word_emphasis(sent, sentence_texts[i])

            # --- Insert breath before this sentence (not the first) -------
            if i > 0 and np.random.random() < self.preset.breath_probability:
                breath = self._generate_breath()
                processed_parts.append(breath)

            # --- Pause between sentences ----------------------------------
            if i > 0:
                sent_text = (
                    sentence_texts[i] if sentence_texts and i < len(sentence_texts) else None
                )
                pause = self._generate_pause(sentence_text=sent_text)
                processed_parts.append(pause)

            processed_parts.append(sent)

        if not processed_parts:
            return np.zeros(self.sr, dtype=np.float64)

        # --- Concatenate --------------------------------------------------
        verse = np.concatenate(processed_parts)

        # --- Global post-processing (applied to the whole verse) ----------
        verse = self._eq(verse)
        verse = self._formant_eq(verse)
        verse = self._lofi_degrade(verse)

        if self.preset.pre_saturation > 1.0:
            verse = self._saturate(verse)

        verse = self._stutter(verse)

        if self.preset.room_tone > 0:
            verse = self._apply_room_tone(verse)

        if self.preset.noise_floor > 0:
            verse = self._add_noise_floor(verse)

        verse = self._normalize(verse)

        return verse

    def process_verses(
        self,
        verses: list[list[np.ndarray]],
        section_durations: list[int] | None = None,
        verse_texts: list[list[str]] | None = None,
    ) -> list[np.ndarray]:
        """Process multiple verses (each is a list of sentence audios).

        Parameters
        ----------
        verse_texts:
            Optional list of per-verse sentence text lists, matching the
            structure of *verses*.  Enables content-aware pauses and
            word emphasis.
        """
        results: list[np.ndarray] = []
        for i, sentence_list in enumerate(verses):
            texts = verse_texts[i] if verse_texts and i < len(verse_texts) else None
            processed = self.process_verse_sentences(sentence_list, sentence_texts=texts)

            # Optional tempo-sync stretch to fit arrangement section
            if self.preset.tempo_sync and section_durations and i < len(section_durations):
                target = section_durations[i]
                gap = int(self.preset.phrase_gap_beats * self.beat_duration * self.sr)
                offset = int(4 * self.beat_duration * self.sr)
                available = target - offset - gap
                if available > 0 and len(processed) > 0:
                    processed = self._time_stretch_to_length(processed, available)

            results.append(processed)
        return results

    def process(self, audio: np.ndarray) -> np.ndarray:
        """Legacy single-clip processing (wraps sentence pipeline)."""
        if len(audio) < 100:
            return audio
        # Treat the whole clip as one "sentence"
        return self.process_verse_sentences([audio])

    # ================================================================== #
    #  Per-sentence parameter generation
    # ================================================================== #

    def _sentence_pace_factors(self, n: int) -> list[float]:
        """Generate per-sentence time-stretch factors.

        Values >1.0 = slower, <1.0 = faster.
        The bias shifts the distribution (positive bias → faster on average).
        """
        drift = self.preset.pace_drift
        bias = self.preset.pace_bias
        if drift <= 0:
            return [1.0] * n
        factors = []
        for _ in range(n):
            # Random factor centred around 1.0 - bias
            f = 1.0 - bias + np.random.uniform(-drift, drift)
            f = np.clip(f, 0.75, 1.35)  # safety bounds
            factors.append(float(f))
        return factors

    def _sentence_dynamic_gains(self, n: int) -> list[float]:
        """Generate per-sentence loudness variations.

        If ``emotional_arc`` is on, sentences build intensity across the verse
        (like someone building up while venting) then dip slightly at the end.
        """
        dr = self.preset.dynamic_range
        if dr <= 0:
            return [1.0] * n

        gains = []
        for i in range(n):
            if self.preset.emotional_arc and n > 2:
                # Build: 0 → 0.8 of verse = rising, last 20% = slight pull-back
                progress = i / max(n - 1, 1)
                if progress < 0.8:
                    arc = 0.7 + 0.3 * (progress / 0.8)  # 0.7 → 1.0
                else:
                    arc = 1.0 - 0.1 * ((progress - 0.8) / 0.2)  # 1.0 → 0.9
            else:
                arc = 1.0

            # Layer random variation on top of the arc
            variation = np.random.uniform(-dr * 0.5, dr * 0.5)
            gain = arc + variation
            gains.append(float(np.clip(gain, 0.5, 1.2)))

        return gains

    def _sentence_pitch_drifts(self, n: int) -> list[float]:
        """Random per-sentence pitch micro-drift in cents."""
        max_drift = self.preset.pitch_drift_cents
        if max_drift <= 0:
            return [0.0] * n
        return [float(np.random.uniform(-max_drift, max_drift)) for _ in range(n)]

    # ================================================================== #
    #  Humanisation stages
    # ================================================================== #

    def _pitch_shift(
        self,
        audio: np.ndarray,
        extra_cents: float = 0.0,
    ) -> np.ndarray:
        """Shift pitch while preserving duration (librosa) or via resample."""
        semitones = self.preset.pitch_shift_semitones + extra_cents / 100.0

        if abs(semitones) < 0.01:
            return audio

        if _HAS_LIBROSA:
            # librosa preserves duration via phase vocoder — much more natural
            shifted = librosa.effects.pitch_shift(
                y=audio,
                sr=self.sr,
                n_steps=semitones,
            )
            return shifted

        # Fallback: resample (changes pitch + speed, lo-fi aesthetic)
        return self._resample_pitch_shift(audio, semitones)

    def _apply_vibrato(self, audio: np.ndarray) -> np.ndarray:
        """Apply pitch vibrato — the emotional tremor of an anxious voice.

        Uses time-domain interpolation: modulate the read position with an
        LFO to create pitch wobble.  Organic jitter is added so it doesn't
        sound mechanical.
        """
        rate = self.preset.vibrato_rate_hz
        depth = self.preset.vibrato_depth_cents

        if rate <= 0 or depth <= 0:
            return audio

        n = len(audio)
        t = np.arange(n, dtype=np.float64) / self.sr

        # ── Onset ramp (vibrato fades in naturally) ──────────────────
        onset_samples = int(self.preset.vibrato_onset_ms / 1000.0 * self.sr)
        onset_ramp = np.ones(n, dtype=np.float64)
        if 0 < onset_samples < n:
            onset_ramp[:onset_samples] = np.linspace(0, 1, onset_samples)

        # ── LFO with organic jitter ─────────────────────────────────
        # Base sine
        lfo = np.sin(2 * np.pi * rate * t)
        # Add slow random walk to the phase for organic feel
        phase_noise = np.cumsum(np.random.randn(n) * 0.0003)
        lfo += np.sin(2 * np.pi * rate * 1.07 * t + phase_noise) * 0.25
        lfo *= onset_ramp

        # ── Convert depth to time-domain displacement ────────────────
        # depth in cents → fractional frequency offset
        max_disp = depth / 1200.0
        displacement = lfo * max_disp

        # Cumulative sum turns frequency modulation into phase modulation
        cumulative = np.cumsum(displacement)

        # New read positions
        positions = np.arange(n, dtype=np.float64) + cumulative
        positions = np.clip(positions, 0, n - 1)

        return np.interp(positions, np.arange(n, dtype=np.float64), audio)

    def _generate_breath(self) -> np.ndarray:
        """Synthesise a realistic inhale breath sound.

        A breath is filtered noise shaped by a vocal-tract resonance with a
        quick attack and slow fade — like someone catching their breath
        between sentences while venting.
        """
        dur = int(self.preset.breath_duration_ms / 1000.0 * self.sr)
        if dur < 100:
            return np.zeros(100, dtype=np.float64)

        nyq = self.sr / 2.0

        # ── Pink-ish noise base (warmer than white) ──────────────────
        white = np.random.randn(dur)
        # Simple 1/f approximation: integrate white noise, then HP to remove DC
        pink = np.cumsum(white)
        pink -= np.mean(pink)
        mx = np.max(np.abs(pink))
        if mx > 1e-10:
            pink /= mx

        # ── Bandpass: chest resonance ────────────────────────────────
        low = max(self.preset.breath_pitch_hz, 60.0) / nyq
        high = min(2200.0 / nyq, 0.95)
        if 0 < low < high < 1.0:
            sos = butter(2, [low, high], btype="band", output="sos")
            breath = sosfilt(sos, pink)
        else:
            breath = pink

        # ── Add airy "hh" quality (higher-frequency component) ──────
        hf_noise = np.random.randn(dur)
        hf_low = min(1500.0 / nyq, 0.9)
        hf_high = min(4500.0 / nyq, 0.95)
        if 0 < hf_low < hf_high < 1.0:
            hf_sos = butter(2, [hf_low, hf_high], btype="band", output="sos")
            hf_part = sosfilt(hf_sos, hf_noise) * 0.25
            breath = breath + hf_part

        # ── Amplitude envelope: quick in, slow out ───────────────────
        env = np.ones(dur, dtype=np.float64)
        attack = max(1, int(0.08 * dur))
        release = max(1, int(0.55 * dur))
        env[:attack] = np.linspace(0, 1, attack) ** 0.7
        env[-release:] = np.linspace(1, 0, release) ** 1.5

        breath *= env * self.preset.breath_volume

        # Random volume variation (breaths aren't identical)
        breath *= np.random.uniform(0.6, 1.0)

        return breath

    def _generate_pause(self, sentence_text: str | None = None) -> np.ndarray:
        """Generate a natural silence gap between sentences.

        When ``content_aware_pauses`` is on and sentence text is available,
        the pause length varies based on trailing punctuation:

        - Period / full stop: base pause
        - Comma: short pause (0.4x base)
        - Dash / ellipsis: long dramatic pause (1.6x base)
        - Question mark: medium pause (0.8x base)
        """
        base_ms = self.preset.pause_ms

        # Content-aware multiplier
        if self.preset.content_aware_pauses and sentence_text:
            text = sentence_text.rstrip()
            if text.endswith("..."):
                base_ms *= 1.6  # dramatic trailing off
            elif text.endswith("--") or text.endswith(" -"):
                base_ms *= 1.5  # interrupted thought
            elif text.endswith(","):
                base_ms *= 0.4  # quick breath between clauses
            elif text.endswith("?"):
                base_ms *= 0.8  # slight pause after question
            # Period is the default (1.0x)

        variation = self.preset.pause_variation
        ms = base_ms * (1.0 + np.random.uniform(-variation, variation))
        ms = max(50.0, ms)  # at least 50 ms
        n = int(ms / 1000.0 * self.sr)
        return np.zeros(n, dtype=np.float64)

    # ================================================================== #
    #  Global post-processing stages
    # ================================================================== #

    def _eq(self, audio: np.ndarray) -> np.ndarray:
        """Bandpass EQ — remove low rumble and tame harsh highs."""
        nyq = self.sr / 2.0

        hp = self.preset.highpass_freq
        if 0 < hp < nyq:
            sos = butter(2, hp / nyq, btype="high", output="sos")
            audio = sosfilt(sos, audio)

        lp = self.preset.lowpass_freq
        if 0 < lp < nyq:
            sos = butter(2, lp / nyq, btype="low", output="sos")
            audio = sosfilt(sos, audio)

        return audio

    def _formant_eq(self, audio: np.ndarray) -> np.ndarray:
        """Presence boost (~3kHz) and chest warmth (~250Hz) for vocal body.

        Makes the voice feel like it's coming from a person in a room rather
        than from a speaker playing a computer.  Uses simple peak EQ via
        a bandpass-add technique.
        """
        nyq = self.sr / 2.0

        # Presence boost: extract the 2-4kHz band, amplify, add back
        presence_db = self.preset.presence_boost_db
        if presence_db > 0.1:
            low_p = min(2000.0 / nyq, 0.95)
            high_p = min(4000.0 / nyq, 0.98)
            if 0 < low_p < high_p < 1.0:
                sos = butter(2, [low_p, high_p], btype="band", output="sos")
                band = sosfilt(sos, audio)
                gain = 10 ** (presence_db / 20.0) - 1.0
                audio = audio + band * gain

        # Warmth boost: extract the 180-350Hz band, amplify, add back
        warmth_db = self.preset.warmth_boost_db
        if warmth_db > 0.1:
            low_w = max(180.0 / nyq, 0.01)
            high_w = min(350.0 / nyq, 0.95)
            if 0 < low_w < high_w < 1.0:
                sos = butter(2, [low_w, high_w], btype="band", output="sos")
                band = sosfilt(sos, audio)
                gain = 10 ** (warmth_db / 20.0) - 1.0
                audio = audio + band * gain

        return audio

    def _apply_room_tone(self, audio: np.ndarray) -> np.ndarray:
        """Apply a small synthetic room impulse response for spatial feel.

        Creates early reflections at typical room distances to make the
        voice feel "in a room" rather than "in a computer".
        """
        wet = self.preset.room_tone
        if wet <= 0:
            return audio

        from scipy.signal import fftconvolve

        # Synthesise a small room IR (early reflections only, ~80ms)
        ir_len = int(0.08 * self.sr)
        ir = np.zeros(ir_len, dtype=np.float64)
        ir[0] = 1.0  # direct sound

        # Early reflections at typical small-room delays
        reflection_times_ms = [7, 13, 21, 29, 41, 53, 67]
        for i, t_ms in enumerate(reflection_times_ms):
            idx = int(t_ms / 1000.0 * self.sr)
            if idx < ir_len:
                # Reflections get quieter and more diffuse with time
                amp = 0.3 * (0.7**i) * np.random.uniform(0.7, 1.0)
                # Alternate polarity for natural feel
                ir[idx] = amp * (1 if i % 2 == 0 else -1)

        # Apply convolution
        wet_signal = fftconvolve(audio, ir, mode="full")[: len(audio)]

        return audio * (1.0 - wet) + wet_signal * wet

    # ── Emotional word emphasis ──────────────────────────────────────

    # Words that trigger subtle emphasis (volume + timing)
    _EMPHASIS_TRIGGERS = frozenset(
        {
            "never",
            "always",
            "nothing",
            "everything",
            "alone",
            "cold",
            "empty",
            "lost",
            "broken",
            "silent",
            "dead",
            "gone",
            "hate",
            "love",
            "god",
            "miserable",
            "sorry",
            "remember",
            "forget",
            "waiting",
            "hoping",
            "honestly",
            "actually",
            "certain",
            "supposed",
            "horrible",
            "wrong",
            "mean",
            "real",
            "true",
            "strange",
            "scared",
            "afraid",
            "tired",
        }
    )

    def _apply_word_emphasis(self, audio: np.ndarray, text: str) -> np.ndarray:
        """Detect emotionally charged words and apply subtle emphasis.

        When a trigger word is found, apply a gentle volume boost across
        the audio.  This is a coarse approximation (we don't have word-level
        timestamps) but still adds perceptible weight to emotional sentences.
        """
        words = set(re.sub(r"[^a-z\s]", "", text.lower()).split())
        n_triggers = len(words & self._EMPHASIS_TRIGGERS)

        if n_triggers == 0:
            return audio

        # More trigger words = more emphasis (capped)
        boost_db = min(n_triggers * 1.0, 3.0)
        gain = 10 ** (boost_db / 20.0)

        # Apply with a gentle fade to avoid clicks
        out = audio * gain
        fade = min(512, len(out) // 4)
        if fade > 0:
            out[:fade] *= np.linspace(1.0 / gain, 1.0, fade)

        return out

    def _lofi_degrade(self, audio: np.ndarray) -> np.ndarray:
        """Subtle bitcrush / sample-rate reduction for warmth."""
        out = audio

        target_sr = self.preset.sample_rate_reduction
        if target_sr and 0 < target_sr < self.sr:
            factor = self.sr // target_sr
            if factor > 1:
                down = out[::factor]
                out = np.repeat(down, factor)[: len(out)]

        bits = self.preset.bitcrush_bits
        if bits and 0 < bits < 16:
            levels = 2**bits
            out = np.round(out * levels) / levels

        return out

    def _saturate(self, audio: np.ndarray) -> np.ndarray:
        """Gentle tanh saturation for warmth."""
        drive = self.preset.pre_saturation
        return np.tanh(audio * drive) / np.tanh(drive)

    def _stutter(self, audio: np.ndarray) -> np.ndarray:
        """Rare repeat-stutter grains for subtle glitch character."""
        if self.preset.chop_probability <= 0:
            return audio

        grain_samples = int(self.preset.stutter_grain_ms / 1000.0 * self.sr)
        if grain_samples < 10:
            return audio

        out = audio.copy()
        chunk_size = int(self.beat_duration * 4 * self.sr)
        pos = 0

        while pos < len(out) - grain_samples:
            if np.random.random() < self.preset.chop_probability:
                grain = out[pos : pos + grain_samples].copy()
                repeats = self.preset.stutter_repeats
                for r in range(repeats):
                    ins = pos + grain_samples * r
                    end = min(ins + grain_samples, len(out))
                    src_len = end - ins
                    if src_len > 0:
                        fade = min(64, src_len)
                        seg = grain[:src_len].copy()
                        if fade > 0:
                            seg[:fade] *= np.linspace(0, 1, fade)
                            seg[-fade:] *= np.linspace(1, 0, fade)
                        out[ins:end] = seg * 0.7 + out[ins:end] * 0.3
                pos += grain_samples * repeats
            else:
                pos += chunk_size

        return out

    def _add_noise_floor(self, audio: np.ndarray) -> np.ndarray:
        """Subtle analog-style noise bed following the vocal envelope."""
        noise = np.random.randn(len(audio)) * self.preset.noise_floor
        env = self._envelope_follower(audio, attack_ms=10, release_ms=100)
        return audio + noise * env

    def _normalize(self, audio: np.ndarray) -> np.ndarray:
        """Final normalize to preset peak level."""
        peak = np.max(np.abs(audio))
        if peak < 1e-10:
            return audio
        return audio / peak * self.preset.normalize_peak

    # ================================================================== #
    #  Pitch / time utilities
    # ================================================================== #

    def _time_stretch(self, audio: np.ndarray, factor: float) -> np.ndarray:
        """Time-stretch audio by *factor* (>1 = slower, <1 = faster).

        Uses librosa when available; falls back to scipy resampling.
        """
        if abs(factor - 1.0) < 0.02 or len(audio) < 256:
            return audio

        # Clamp to sane range
        factor = float(np.clip(factor, 0.6, 1.6))

        if _HAS_LIBROSA:
            # librosa rate >1 = faster, so invert our convention
            stretched = librosa.effects.time_stretch(y=audio, rate=1.0 / factor)
            return stretched

        # Fallback: resample (also changes pitch — acceptable for lo-fi)
        target_len = int(len(audio) * factor)
        if target_len < 1:
            return audio
        return np.interp(
            np.linspace(0, len(audio) - 1, target_len),
            np.arange(len(audio)),
            audio,
        )

    def _time_stretch_to_length(
        self,
        audio: np.ndarray,
        target_length: int,
    ) -> np.ndarray:
        """Stretch/compress audio to fit a target sample count."""
        if target_length <= 0 or len(audio) == 0:
            return audio

        current = len(audio)
        if abs(current - target_length) / max(current, 1) < 0.05:
            if current > target_length:
                return audio[:target_length]
            return np.pad(audio, (0, target_length - current))

        ratio = target_length / current
        ratio = float(np.clip(ratio, 0.7, 1.3))
        return self._time_stretch(audio, ratio)

    @staticmethod
    def _resample_pitch_shift(audio: np.ndarray, semitones: float) -> np.ndarray:
        """Fallback pitch shift via resampling (changes pitch + speed)."""
        from math import gcd

        from scipy.signal import resample_poly

        ratio = 2.0 ** (-semitones / 12.0)
        precision = 1000
        up = round(ratio * precision)
        down = precision

        g = gcd(up, down)
        up //= g
        down //= g

        if up > 50 or down > 50:
            scale = max(up, down) / 50
            up = max(1, int(up / scale))
            down = max(1, int(down / scale))

        if up == down:
            return audio

        resampled = resample_poly(audio, up, down)
        if len(resampled) > len(audio):
            return resampled[: len(audio)]
        return np.pad(resampled, (0, len(audio) - len(resampled)))

    # ================================================================== #
    #  Shared utilities
    # ================================================================== #

    @staticmethod
    def _envelope_follower(
        audio: np.ndarray,
        attack_ms: float = 10.0,
        release_ms: float = 100.0,
        sr: int = SAMPLE_RATE,
    ) -> np.ndarray:
        """Simple peak-follower for gating noise to active regions."""
        attack_coeff = 1.0 - np.exp(-2.2 / (attack_ms / 1000.0 * sr))
        release_coeff = 1.0 - np.exp(-2.2 / (release_ms / 1000.0 * sr))

        env = np.zeros_like(audio)
        level = 0.0
        rect = np.abs(audio)

        for i in range(len(audio)):
            if rect[i] > level:
                level += attack_coeff * (rect[i] - level)
            else:
                level += release_coeff * (rect[i] - level)
            env[i] = level

        return env
