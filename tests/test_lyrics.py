"""Tests for mood_machine.lyrics.generator."""

import pytest

from mood_machine.lyrics.generator import LyricGenerator


class TestLyricGenerator:
    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_generate_title(self, mood):
        gen = LyricGenerator(mood=mood)
        title = gen.generate_title()
        assert isinstance(title, str)
        assert len(title) > 0

    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_generate_verse(self, mood):
        gen = LyricGenerator(mood=mood)
        verse = gen.generate_verse(num_lines=4)
        lines = verse.strip().split("\n")
        assert len(lines) == 4
        for line in lines:
            assert len(line.strip()) > 0

    def test_generate_lyrics_returns_list(self):
        gen = LyricGenerator(mood="melancholic")
        verses = gen.generate_lyrics(num_verses=3, lines_per_verse=4)
        assert isinstance(verses, list)
        assert len(verses) == 3

    def test_deterministic_with_seed(self):
        import random

        random.seed(42)
        gen = LyricGenerator(mood="melancholic")
        a = gen.generate_verse(num_lines=4)

        random.seed(42)
        gen2 = LyricGenerator(mood="melancholic")
        b = gen2.generate_verse(num_lines=4)

        assert a == b

    def test_unknown_mood_falls_back(self):
        gen = LyricGenerator(mood="nonexistent")
        title = gen.generate_title()
        assert isinstance(title, str)
