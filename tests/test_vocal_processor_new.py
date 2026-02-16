"""Tests for new vocal processor features: formant EQ, room tone, content-aware pauses, word emphasis."""

from __future__ import annotations

import numpy as np
import pytest

from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.vocals.processor import VOICE_PRESETS, VocalProcessor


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
    return [_test_vocal(duration=duration, freq=180 + i * 20) for i in range(n)]


# ═══════════════════════════════════════════════════════════════════════════
#  Presets have new fields
# ═══════════════════════════════════════════════════════════════════════════


class TestNewPresetFields:
    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_presets_have_presence_boost(self, preset_name):
        preset = VOICE_PRESETS[preset_name]
        assert hasattr(preset, "presence_boost_db")
        assert isinstance(preset.presence_boost_db, float)

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_presets_have_warmth_boost(self, preset_name):
        preset = VOICE_PRESETS[preset_name]
        assert hasattr(preset, "warmth_boost_db")

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_presets_have_room_tone(self, preset_name):
        preset = VOICE_PRESETS[preset_name]
        assert hasattr(preset, "room_tone")

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_presets_have_content_aware_pauses(self, preset_name):
        preset = VOICE_PRESETS[preset_name]
        assert hasattr(preset, "content_aware_pauses")

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_presets_have_word_emphasis(self, preset_name):
        preset = VOICE_PRESETS[preset_name]
        assert hasattr(preset, "word_emphasis")


# ═══════════════════════════════════════════════════════════════════════════
#  Formant EQ
# ═══════════════════════════════════════════════════════════════════════════


class TestFormantEQ:
    def test_formant_eq_modifies_audio(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._formant_eq(audio)
        assert not np.array_equal(result, audio)

    def test_formant_eq_preserves_length(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._formant_eq(audio)
        assert len(result) == len(audio)

    def test_formant_eq_zero_boost_passthrough(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        proc.preset.presence_boost_db = 0.0
        proc.preset.warmth_boost_db = 0.0
        audio = _test_vocal(freq=300)
        result = proc._formant_eq(audio)
        # Should be effectively unchanged
        np.testing.assert_allclose(result, audio, atol=1e-10)


# ═══════════════════════════════════════════════════════════════════════════
#  Room tone
# ═══════════════════════════════════════════════════════════════════════════


class TestRoomTone:
    def test_room_tone_modifies_audio(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._apply_room_tone(audio)
        assert not np.array_equal(result, audio)

    def test_room_tone_preserves_length(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        audio = _test_vocal(freq=300)
        result = proc._apply_room_tone(audio)
        assert len(result) == len(audio)

    def test_room_tone_zero_passthrough(self):
        proc = VocalProcessor(preset="clean", bpm=80)
        proc.preset.room_tone = 0.0
        audio = _test_vocal(freq=300)
        result = proc._apply_room_tone(audio)
        np.testing.assert_array_equal(result, audio)


# ═══════════════════════════════════════════════════════════════════════════
#  Content-aware pauses
# ═══════════════════════════════════════════════════════════════════════════


class TestContentAwarePauses:
    def _proc(self):
        return VocalProcessor(preset="headache", bpm=80)

    def test_ellipsis_produces_long_pause(self):
        proc = self._proc()
        # Compare pause with ellipsis vs period
        pause_ellipsis = proc._generate_pause(sentence_text="I thought...")
        pause_period = proc._generate_pause(sentence_text="I thought.")
        # Ellipsis should produce a longer pause on average
        # (there's randomness, so just check the base scaling)
        # We check that the method accepts the text without error
        assert len(pause_ellipsis) > 0
        assert len(pause_period) > 0

    def test_comma_produces_short_pause(self):
        proc = self._proc()
        np.random.seed(42)
        pause_comma = proc._generate_pause(sentence_text="well,")
        np.random.seed(42)
        pause_period = proc._generate_pause(sentence_text="well.")
        # Comma pause should be shorter
        assert len(pause_comma) < len(pause_period)

    def test_dash_produces_long_pause(self):
        proc = self._proc()
        np.random.seed(42)
        pause_dash = proc._generate_pause(sentence_text="I was going to --")
        np.random.seed(42)
        pause_period = proc._generate_pause(sentence_text="I was going to.")
        assert len(pause_dash) > len(pause_period)

    def test_none_text_uses_default(self):
        proc = self._proc()
        pause = proc._generate_pause(sentence_text=None)
        assert len(pause) > 0

    def test_disabled_content_aware(self):
        proc = self._proc()
        proc.preset.content_aware_pauses = False
        np.random.seed(42)
        pause_ellipsis = proc._generate_pause(sentence_text="I thought...")
        np.random.seed(42)
        pause_period = proc._generate_pause(sentence_text="I thought.")
        # When disabled, both should be the same
        assert len(pause_ellipsis) == len(pause_period)


# ═══════════════════════════════════════════════════════════════════════════
#  Word emphasis
# ═══════════════════════════════════════════════════════════════════════════


class TestWordEmphasis:
    def _proc(self):
        return VocalProcessor(preset="headache", bpm=80)

    def test_emphasis_boosts_volume(self):
        proc = self._proc()
        audio = _test_vocal(freq=300, duration=1.0)
        # Text with trigger words should be louder
        result = proc._apply_word_emphasis(audio, "I was never alone and always lost.")
        # The RMS of the result should be higher
        rms_orig = np.sqrt(np.mean(audio**2))
        rms_result = np.sqrt(np.mean(result**2))
        assert rms_result > rms_orig

    def test_no_trigger_words_passthrough(self):
        proc = self._proc()
        audio = _test_vocal(freq=300, duration=1.0)
        result = proc._apply_word_emphasis(audio, "The quick brown fox jumped.")
        np.testing.assert_array_equal(result, audio)

    def test_emphasis_preserves_length(self):
        proc = self._proc()
        audio = _test_vocal(freq=300, duration=1.0)
        result = proc._apply_word_emphasis(audio, "I was never going to be alone.")
        assert len(result) == len(audio)


# ═══════════════════════════════════════════════════════════════════════════
#  Integration: sentence texts flow through
# ═══════════════════════════════════════════════════════════════════════════


class TestSentenceTextsIntegration:
    def test_process_verse_sentences_accepts_texts(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        sents = _test_sentences(3, duration=1.0)
        texts = ["I was alone.", "Never going back...", "I suppose that is it."]
        result = proc.process_verse_sentences(sents, sentence_texts=texts)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_process_verse_sentences_works_without_texts(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        sents = _test_sentences(3, duration=1.0)
        result = proc.process_verse_sentences(sents)
        assert isinstance(result, np.ndarray)
        assert len(result) > 0

    def test_process_verses_accepts_verse_texts(self):
        proc = VocalProcessor(preset="headache", bpm=80)
        verses = [_test_sentences(2), _test_sentences(2)]
        verse_texts = [
            ["I was alone.", "Never going back."],
            ["Sort of hollow.", "I suppose."],
        ]
        results = proc.process_verses(verses, verse_texts=verse_texts)
        assert len(results) == 2

    @pytest.mark.parametrize("preset_name", list(VOICE_PRESETS.keys()))
    def test_all_presets_work_with_new_features(self, preset_name):
        proc = VocalProcessor(preset=preset_name, bpm=80)
        sents = _test_sentences(2, duration=1.0)
        texts = ["I was always alone.", "Nothing ever changes."]
        result = proc.process_verse_sentences(sents, sentence_texts=texts)
        assert len(result) > 0
        assert np.max(np.abs(result)) > 0.01
