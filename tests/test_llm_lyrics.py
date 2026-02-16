"""Tests for the LLM-powered lyric generator and prompts."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from mood_machine.lyrics.llm_generator import LLMLyricGenerator, get_lyric_generator
from mood_machine.lyrics.prompts import (
    FEW_SHOT_EXAMPLES,
    MOOD_OVERLAYS,
    SCENE_SEEDS,
    build_title_prompt,
    build_verse_prompt,
)

# ═══════════════════════════════════════════════════════════════════════════
#  Prompt construction
# ═══════════════════════════════════════════════════════════════════════════


class TestBuildVersePrompt:
    def test_returns_system_and_user(self):
        system, user = build_verse_prompt("melancholic")
        assert isinstance(system, str)
        assert isinstance(user, str)
        assert len(system) > 100
        assert "melancholic" in user.lower()

    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_includes_mood_overlay(self, mood):
        system, _ = build_verse_prompt(mood)
        assert "MOOD-SPECIFIC" in system

    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_includes_few_shot_examples(self, mood):
        system, _ = build_verse_prompt(mood)
        assert "Example 1" in system

    def test_includes_scene_seed(self):
        _, user = build_verse_prompt("melancholic", scene_seed="watching the rain")
        assert "watching the rain" in user

    def test_unknown_mood_falls_back(self):
        system, _ = build_verse_prompt("nonexistent_mood")
        assert "Melancholic" in system

    def test_verse_number_in_prompt(self):
        _, user = build_verse_prompt("melancholic", verse_number=2, total_verses=3)
        assert "verse 2 of 3" in user


class TestBuildTitlePrompt:
    def test_returns_system_and_user(self):
        system, user = build_title_prompt("melancholic")
        assert "title" in system.lower()
        assert "melancholic" in user.lower()


class TestPromptData:
    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_scene_seeds_exist(self, mood):
        assert mood in SCENE_SEEDS
        assert len(SCENE_SEEDS[mood]) >= 5

    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_few_shot_examples_exist(self, mood):
        assert mood in FEW_SHOT_EXAMPLES
        assert len(FEW_SHOT_EXAMPLES[mood]) >= 2

    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_mood_overlays_exist(self, mood):
        assert mood in MOOD_OVERLAYS


# ═══════════════════════════════════════════════════════════════════════════
#  LLM Generator (mocked)
# ═══════════════════════════════════════════════════════════════════════════

_MOCK_VERSE = """\
I left the heating on again.
the flat is warm but it still feels hollow.
I found your mug behind the cookbooks.
sort of sad, sort of nothing.
I washed it and put it back.\
"""


class TestLLMLyricGenerator:
    def _make_gen(self):
        return LLMLyricGenerator(mood="melancholic", model="test-model")

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", False)
    def test_unavailable_without_ollama(self):
        gen = self._make_gen()
        assert gen.is_available() is False

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_available_when_ollama_responds(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        gen = self._make_gen()
        assert gen.is_available() is True

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_unavailable_when_ollama_errors(self, mock_ollama):
        mock_ollama.list.side_effect = ConnectionError("no connection")
        gen = self._make_gen()
        assert gen.is_available() is False

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_generate_verse(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        mock_ollama.chat.return_value = {"message": {"content": _MOCK_VERSE}}
        gen = self._make_gen()
        verse = gen.generate_verse(num_lines=5)
        assert isinstance(verse, str)
        assert len(verse.strip()) > 0
        assert "\n" in verse  # multi-line

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_generate_title(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        mock_ollama.chat.return_value = {"message": {"content": "the heating"}}
        gen = self._make_gen()
        title = gen.generate_title()
        assert isinstance(title, str)
        assert len(title) > 0

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_generate_lyrics_multiple_verses(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        mock_ollama.chat.return_value = {"message": {"content": _MOCK_VERSE}}
        gen = self._make_gen()
        verses = gen.generate_lyrics(num_verses=2, lines_per_verse=5)
        assert len(verses) == 2

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_fallback_on_chat_failure(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        mock_ollama.chat.side_effect = Exception("model not found")
        gen = self._make_gen()
        # Should fall back to template generator
        verse = gen.generate_verse(num_lines=4)
        assert isinstance(verse, str)
        assert len(verse.strip()) > 0

    def test_clean_verse_strips_artifacts(self):
        raw = "Verse 1:\n\nI left the heating on.\nthe flat is warm.\n\n---"
        cleaned = LLMLyricGenerator._clean_verse(raw, target_lines=2)
        assert "Verse 1:" not in cleaned
        assert "---" not in cleaned
        assert "I left the heating on." in cleaned


# ═══════════════════════════════════════════════════════════════════════════
#  Factory
# ═══════════════════════════════════════════════════════════════════════════


class TestGetLyricGenerator:
    def test_template_returns_template_generator(self):
        gen = get_lyric_generator(engine="template", mood="melancholic")
        from mood_machine.lyrics.generator import LyricGenerator

        assert isinstance(gen, LyricGenerator)

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", False)
    def test_llm_falls_back_to_template(self):
        gen = get_lyric_generator(engine="llm", mood="melancholic")
        from mood_machine.lyrics.generator import LyricGenerator

        assert isinstance(gen, LyricGenerator)

    @patch("mood_machine.lyrics.llm_generator._HAS_OLLAMA", True)
    @patch("mood_machine.lyrics.llm_generator._ollama")
    def test_llm_returns_llm_generator(self, mock_ollama):
        mock_ollama.list.return_value = {"models": []}
        gen = get_lyric_generator(engine="llm", mood="melancholic")
        assert isinstance(gen, LLMLyricGenerator)
