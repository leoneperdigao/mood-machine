"""Tests for mood_machine.vocals.engine."""

import numpy as np
import pytest

from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.vocals.engine import SilentEngine, get_vocal_engine


class TestSilentEngine:
    def test_returns_silence(self):
        engine = SilentEngine()
        audio = engine.synthesise("hello world")
        assert isinstance(audio, np.ndarray)
        assert len(audio) == SAMPLE_RATE  # 1 second
        assert np.max(np.abs(audio)) == 0.0


class TestGetVocalEngine:
    def test_silent_engine(self):
        engine = get_vocal_engine("silent")
        assert isinstance(engine, SilentEngine)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown vocal engine"):
            get_vocal_engine("nonexistent_engine_xyz")

    @pytest.mark.slow
    def test_gtts_engine(self):
        """Requires internet — marked slow."""
        engine = get_vocal_engine("gtts")
        audio = engine.synthesise("test")
        assert isinstance(audio, np.ndarray)
        assert len(audio) > SAMPLE_RATE * 0.5  # at least 0.5s


def test_get_vocal_engine_sets_voice_and_rate():
    from mood_machine.vocals.engine import EdgeTTSEngine

    eng = get_vocal_engine("edge-tts", voice="en-GB-ThomasNeural", rate="-12%")
    assert isinstance(eng, EdgeTTSEngine)
    assert eng.voice == "en-GB-ThomasNeural"
    assert eng.rate == "-12%"


def test_get_vocal_engine_voice_ignored_for_non_edge():
    # Voice/rate must not crash engines that don't accept them.
    eng = get_vocal_engine("silent", voice="en-GB-ThomasNeural", rate="-12%")
    assert eng is not None


def test_deliberate_pacing_forces_sentence_level():
    # Pure decision logic: a deliberate-pacing preset should request sentence-level
    # synthesis even for a verse-level-preferring engine.
    from mood_machine.vocals.processor import get_voice_preset

    watts = get_voice_preset("watts")
    headache = get_voice_preset("headache")

    def use_sentence_level(prefers_verse_level, preset):
        return (not prefers_verse_level) or preset.deliberate_pacing

    assert use_sentence_level(True, watts) is True
    assert use_sentence_level(True, headache) is False
    assert use_sentence_level(False, headache) is True
