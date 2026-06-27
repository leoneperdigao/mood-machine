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
        for line in text.split("\n"):
            assert len(line.split()) >= 4
