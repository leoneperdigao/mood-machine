"""Tests for Bark, Chatterbox engines and Edge TTS text preparation."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.vocals.engine import (
    BarkEngine,
    ChatterboxEngine,
    EdgeTTSEngine,
    get_vocal_engine,
)

# ═══════════════════════════════════════════════════════════════════════════
#  Edge TTS text preparation
# ═══════════════════════════════════════════════════════════════════════════


class TestEdgeTTSTextPrep:
    def _make_engine(self):
        return EdgeTTSEngine()

    def test_double_dash_becomes_ellipsis(self):
        engine = self._make_engine()
        result = engine._prepare_text("I was going to -- but then I stopped.")
        assert "..." in result
        assert "--" not in result

    def test_ellipsis_gets_spacing(self):
        engine = self._make_engine()
        result = engine._prepare_text("I thought...maybe not.")
        assert "... " in result

    def test_bare_lines_get_period(self):
        engine = self._make_engine()
        result = engine._prepare_text("hello world\nsecond line")
        lines = result.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line:
                assert line[-1] in ".!?…"

    def test_lines_with_punctuation_unchanged(self):
        engine = self._make_engine()
        result = engine._prepare_text("hello world!\nwhat?")
        assert "hello world!" in result
        assert "what?" in result

    def test_default_voice_is_british(self):
        engine = self._make_engine()
        assert "GB" in engine.voice

    def test_prefers_verse_level(self):
        engine = self._make_engine()
        assert engine.prefers_verse_level is True


# ═══════════════════════════════════════════════════════════════════════════
#  Bark engine (mocked)
# ═══════════════════════════════════════════════════════════════════════════


class TestBarkEngine:
    def test_prefers_verse_level(self):
        engine = BarkEngine()
        assert engine.prefers_verse_level is True

    def test_synthesise_returns_array(self):
        import sys

        # Create a fake bark module so the import inside synthesise() works
        mock_gen = MagicMock(
            return_value=np.random.randn(24000).astype(np.float32),
        )
        mock_bark = MagicMock()
        mock_bark.generate_audio = mock_gen
        mock_bark.preload_models = MagicMock()

        sys.modules["bark"] = mock_bark

        try:
            engine = BarkEngine()
            engine._loaded = True
            result = engine.synthesise("Hello world.")
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.float64
            # Should be resampled to SAMPLE_RATE
            expected_len = int(24000 * SAMPLE_RATE / 24000)
            assert abs(len(result) - expected_len) < 100
        finally:
            del sys.modules["bark"]


# ═══════════════════════════════════════════════════════════════════════════
#  Chatterbox engine (mocked)
# ═══════════════════════════════════════════════════════════════════════════


class TestChatterboxEngine:
    def test_prefers_verse_level(self):
        engine = ChatterboxEngine()
        assert engine.prefers_verse_level is True

    def test_default_params(self):
        engine = ChatterboxEngine()
        assert engine.exaggeration == 0.5
        assert engine.cfg_weight == 0.5
        assert engine.voice_reference_path is None


# ═══════════════════════════════════════════════════════════════════════════
#  Factory with new engines
# ═══════════════════════════════════════════════════════════════════════════


class TestFactoryNewEngines:
    def test_bark_falls_back_when_not_installed(self):
        """bark not installed -> should fall through to next engine."""
        # get_vocal_engine("bark") should try bark, fail, and fall back
        # Since bark isn't installed in test env, it should cascade
        engine = get_vocal_engine("bark")
        # Should not be a BarkEngine (bark not installed)
        assert not isinstance(engine, BarkEngine)

    def test_chatterbox_falls_back_when_not_installed(self):
        engine = get_vocal_engine("chatterbox")
        assert not isinstance(engine, ChatterboxEngine)
