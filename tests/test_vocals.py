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
