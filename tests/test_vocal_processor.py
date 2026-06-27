"""Tests for the humanised vocal processor module."""

from __future__ import annotations

import numpy as np
import pytest

from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.vocals.processor import (
    VOICE_PRESETS,
    VocalProcessor,
    _trim_silence,
    get_voice_preset,
    split_into_sentences,
)

# ── Helpers ────────────────────────────────────────────────────────────────


def _test_vocal(duration: float = 2.0, freq: float = 200.0) -> np.ndarray:
    """Simulate TTS output: sine wave with amplitude envelope."""
    sr = SAMPLE_RATE
    t = np.linspace(0, duration, int(sr * duration))
    env = np.ones_like(t)
    ramp = int(0.1 * sr)
    env[:ramp] = np.linspace(0, 1, ramp)
    env[-ramp:] = np.linspace(1, 0, ramp)
    return np.sin(2 * np.pi * freq * t) * env * 0.8


def _test_sentences(n: int = 3, duration: float = 1.0) -> list[np.ndarray]:
    """Simulate a list of per-sentence TTS clips."""
    return [_test_vocal(duration=duration, freq=180 + i * 20) for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════════
#  Text splitting
# ═══════════════════════════════════════════════════════════════════════════


class TestSplitIntoSentences:
    def test_splits_on_period(self):
        text = "This is sentence one. This is sentence two. And three."
        result = split_into_sentences(text)
        assert len(result) == 3

    def test_splits_on_mixed_punctuation(self):
        text = "What the hell? I can't believe this! It doesn't matter."
        result = split_into_sentences(text)
        assert len(result) == 3

    def test_single_sentence(self):
        text = "Just one long sentence without any ending punctuation"
        result = split_into_sentences(text)
        assert len(result) == 1
        assert result[0] == text

    def test_filters_short_fragments(self):
        text = "Real sentence here. No. Also this one is fine."
        result = split_into_sentences(text)
        # "No." is ≤5 chars, should be filtered
        assert len(result) == 2

    def test_empty_string(self):
        result = split_into_sentences("")
        assert len(result) == 1


class TestTrimSilence:
    def test_trims_leading_silence(self):
        silence = np.zeros(1000)
        signal = np.ones(500) * 0.5
        audio = np.concatenate([silence, signal])
        trimmed = _trim_silence(audio)
        assert len(trimmed) < len(audio)
        assert np.max(np.abs(trimmed)) > 0.1

    def test_preserves_non_silent_audio(self):
        audio = np.ones(500) * 0.5
        trimmed = _trim_silence(audio)
        assert len(trimmed) > 400  # mostly preserved

    def test_silent_audio_unchanged(self):
        audio = np.zeros(500)
        trimmed = _trim_silence(audio)
        assert len(trimmed) == 500


# ═══════════════════════════════════════════════════════════════════════════
#  Presets
# ═══════════════════════════════════════════════════════════════════════════


class TestVoicePresets:
    def test_all_presets_exist(self):
        for name in ("headache", "spectral", "broken_radio", "clean"):
            assert name in VOICE_PRESETS

    def test_get_voice_preset_returns_copy(self):
        a = get_voice_preset("headache")
        b = get_voice_preset("headache")
        a.pitch_shift_semitones = 999
        assert b.pitch_shift_semitones != 999

    def test_unknown_preset_falls_back(self):
        p = get_voice_preset("nonexistent_xyz")
        assert p.name == "headache"

    def test_presets_have_humanisation_params(self):
        for name, preset in VOICE_PRESETS.items():
            assert hasattr(preset, "vibrato_rate_hz"), f"{name} missing vibrato_rate_hz"
            assert hasattr(preset, "breath_probability"), f"{name} missing breath_probability"
            assert hasattr(preset, "pace_drift"), f"{name} missing pace_drift"
            assert hasattr(preset, "dynamic_range"), f"{name} missing dynamic_range"


# ═══════════════════════════════════════════════════════════════════════════
#  Processor — sentence-level API (primary)
# ═══════════════════════════════════════════════════════════════════════════


class TestProcessVerseSentences:
    @pytest.fixture()
    def processor(self):
        return VocalProcessor(preset="headache", bpm=73)

    def test_returns_array(self, processor):
        sents = _test_sentences(3)
        result = processor.process_verse_sentences(sents)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_output_longer_than_single_sentence(self, processor):
        """Pauses and breaths should make output longer than any one sentence."""
        sents = _test_sentences(3, duration=1.0)
        result = processor.process_verse_sentences(sents)
        longest_input = max(len(s) for s in sents)
        assert len(result) > longest_input

    def test_normalizes_to_preset_peak(self, processor):
        sents = _test_sentences(2)
        result = processor.process_verse_sentences(sents)
        peak = np.max(np.abs(result))
        assert peak == pytest.approx(processor.preset.normalize_peak, abs=0.03)

    def test_empty_list_returns_silence(self, processor):
        result = processor.process_verse_sentences([])
        assert len(result) == SAMPLE_RATE  # 1s fallback

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_all_presets_produce_output(self, preset_name):
        proc = VocalProcessor(preset=preset_name, bpm=80)
        sents = _test_sentences(2, duration=1.0)
        result = proc.process_verse_sentences(sents)
        assert len(result) > 0
        assert np.max(np.abs(result)) > 0.01


class TestProcessVerses:
    def test_processes_multiple_verses(self):
        proc = VocalProcessor(preset="headache", bpm=73)
        verses = [_test_sentences(3), _test_sentences(2)]
        results = proc.process_verses(verses)
        assert len(results) == 2
        for r in results:
            assert isinstance(r, np.ndarray)
            assert len(r) > 0


# ═══════════════════════════════════════════════════════════════════════════
#  Processor — legacy single-clip API
# ═══════════════════════════════════════════════════════════════════════════


class TestLegacyProcess:
    @pytest.fixture()
    def processor(self):
        return VocalProcessor(preset="headache", bpm=73)

    def test_process_returns_array(self, processor):
        audio = _test_vocal()
        result = processor.process(audio)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_process_changes_audio(self, processor):
        audio = _test_vocal()
        result = processor.process(audio)
        assert not np.array_equal(result, audio)

    def test_short_audio_passthrough(self, processor):
        short = np.array([0.1, 0.2, 0.3])
        result = processor.process(short)
        assert np.array_equal(result, short)


# ═══════════════════════════════════════════════════════════════════════════
#  Humanisation stages
# ═══════════════════════════════════════════════════════════════════════════


class TestVibrato:
    def test_vibrato_modifies_audio(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._apply_vibrato(audio)
        assert not np.array_equal(result, audio)

    def test_zero_vibrato_passthrough(self):
        proc = VocalProcessor(preset="clean", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._apply_vibrato(audio)
        assert np.array_equal(result, audio)


class TestBreathGeneration:
    def test_breath_has_correct_duration(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        breath = proc._generate_breath()
        expected_samples = int(proc.preset.breath_duration_ms / 1000.0 * SAMPLE_RATE)
        assert len(breath) == expected_samples

    def test_breath_is_quiet(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        breath = proc._generate_breath()
        # Breath should be very quiet
        assert np.max(np.abs(breath)) < 0.15

    def test_breath_is_not_silence(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        breath = proc._generate_breath()
        assert np.max(np.abs(breath)) > 0.0001


class TestPaceFactors:
    def test_factors_are_near_one(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        factors = proc._sentence_pace_factors(5)
        assert len(factors) == 5
        for f in factors:
            assert 0.75 <= f <= 1.35

    def test_zero_drift_returns_ones(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        proc.preset.pace_drift = 0.0
        factors = proc._sentence_pace_factors(5)
        assert all(f == 1.0 for f in factors)


class TestDynamicGains:
    def test_gains_have_arc_shape(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        gains = proc._sentence_dynamic_gains(10)
        assert len(gains) == 10
        for g in gains:
            assert 0.5 <= g <= 1.2

    def test_emotional_arc_builds(self):
        """Early sentences should generally be quieter than middle ones."""
        np.random.seed(42)
        proc = VocalProcessor(preset="headache", bpm=80)
        gains = proc._sentence_dynamic_gains(10)
        # Average of first 3 vs average of middle 3
        avg_start = np.mean(gains[:3])
        avg_mid = np.mean(gains[4:7])
        assert avg_mid >= avg_start - 0.1  # middle ≥ start (with margin)


class TestPitchShift:
    def test_pitch_down_changes_spectrum(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=400)
        shifted = proc._pitch_shift(audio)
        zc_orig = np.sum(np.diff(np.sign(audio)) != 0)
        zc_shifted = np.sum(np.diff(np.sign(shifted)) != 0)
        assert zc_shifted < zc_orig


class TestLoFiDegrade:
    def test_bitcrush_quantizes(self):
        proc = VocalProcessor(preset="broken_radio", bpm=80)
        audio = np.linspace(-1, 1, 1000)
        crushed = proc._lofi_degrade(audio)
        assert len(np.unique(np.round(crushed, 4))) < len(np.unique(np.round(audio, 4)))


class TestStutter:
    def test_stutter_modifies_audio(self):
        np.random.seed(42)
        proc = VocalProcessor(preset="headache", bpm=80)
        proc.preset.chop_probability = 1.0  # force stutter
        audio = _test_vocal(duration=3.0)
        stuttered = proc._stutter(audio)
        assert not np.array_equal(stuttered, audio)


def test_watts_preset_is_calm_and_paced():
    p = get_voice_preset("watts")
    assert p.name == "watts"
    assert p.vibrato_depth_cents == 0.0  # no synthetic tremor
    assert p.deliberate_pacing is True
    assert p.pause_ms >= 500.0


def test_headache_vibrato_dialed_back():
    p = get_voice_preset("headache")
    assert p.vibrato_depth_cents <= 5.0  # was 8.0 — subtler on neural voice
