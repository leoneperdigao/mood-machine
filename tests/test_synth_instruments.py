"""Tests for drum, bass, pad, and texture synthesisers."""

import numpy as np
import pytest

from mood_machine.synth.bass import BassSynthesizer
from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.synth.drums import DrumSynthesizer
from mood_machine.synth.pads import PadSynthesizer
from mood_machine.synth.textures import TextureGenerator

# ── Drums ──────────────────────────────────────────────────────────────────


class TestDrumSynthesizer:
    @pytest.fixture()
    def drums(self):
        return DrumSynthesizer(tone="dark")

    def test_kick_shape(self, drums):
        k = drums.kick()
        assert isinstance(k, np.ndarray)
        assert len(k) == int(0.50 * SAMPLE_RATE)

    def test_kick_has_energy(self, drums):
        assert np.max(np.abs(drums.kick())) > 0.01

    def test_snare_shape(self, drums):
        s = drums.snare()
        assert isinstance(s, np.ndarray)
        assert len(s) > 0

    def test_hihat_closed_short(self, drums):
        h = drums.hihat_closed()
        assert len(h) == int(0.035 * SAMPLE_RATE)

    def test_clap_shape(self, drums):
        c = drums.clap()
        assert len(c) > 0

    @pytest.mark.parametrize("tone", ["dark", "crisp", "lo-fi"])
    def test_all_tones_produce_audio(self, tone):
        d = DrumSynthesizer(tone=tone)
        for method in [d.kick, d.snare, d.hihat_closed, d.clap]:
            assert np.max(np.abs(method())) > 0.01


# ── Bass ───────────────────────────────────────────────────────────────────


class TestBassSynthesizer:
    @pytest.fixture()
    def bass(self):
        return BassSynthesizer(character="warm")

    def test_note_shape(self, bass):
        n = bass.note(80.0, 0.5)
        expected_len = int(0.5 * SAMPLE_RATE)
        assert abs(len(n) - expected_len) <= 1

    def test_note_from_midi(self, bass):
        n = bass.note_from_midi(36, 0.5)
        assert len(n) > 0
        assert np.max(np.abs(n)) > 0.01

    def test_render_pattern(self, bass):
        pattern = [
            {"step": 0, "midi": 36, "duration_steps": 4, "velocity": 0.8},
            {"step": 8, "midi": 36, "duration_steps": 4, "velocity": 0.6},
        ]
        audio = bass.render_pattern(pattern, bpm=75, bars=1)
        assert len(audio) > 0

    @pytest.mark.parametrize("character", ["warm", "deep", "distorted"])
    def test_all_characters(self, character):
        b = BassSynthesizer(character=character)
        n = b.note(80.0, 0.3)
        assert np.max(np.abs(n)) > 0.01


# ── Pads ───────────────────────────────────────────────────────────────────


class TestPadSynthesizer:
    @pytest.fixture()
    def pads(self):
        return PadSynthesizer()

    def test_chord_shape(self, pads):
        c = pads.chord([60, 64, 67], 1.0)
        assert isinstance(c, np.ndarray)
        assert len(c) > 0

    def test_chord_has_energy(self, pads):
        c = pads.chord([60, 64, 67], 0.5)
        assert np.max(np.abs(c)) > 0.01

    def test_render_progression(self, pads):
        prog = [
            {"midi_notes": [60, 64, 67], "bars": 2},
            {"midi_notes": [65, 69, 72], "bars": 2},
        ]
        audio = pads.render_progression(prog, bpm=75, loops=1)
        assert len(audio) > 0


# ── Textures ───────────────────────────────────────────────────────────────


class TestTextureGenerator:
    @pytest.fixture()
    def tex(self):
        return TextureGenerator()

    def test_vinyl_crackle(self, tex):
        c = tex.vinyl_crackle(1.0)
        assert len(c) == SAMPLE_RATE
        assert np.max(np.abs(c)) > 0

    def test_tape_hiss(self, tex):
        h = tex.tape_hiss(1.0)
        assert len(h) == SAMPLE_RATE

    def test_ambient_wash(self, tex):
        a = tex.ambient_wash(1.0)
        assert len(a) == SAMPLE_RATE

    def test_full_texture(self, tex):
        f = tex.full_texture(2.0)
        assert len(f) == int(2.0 * SAMPLE_RATE)
        assert np.max(np.abs(f)) > 0
