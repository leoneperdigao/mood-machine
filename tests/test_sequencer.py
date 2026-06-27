"""Tests for mood_machine.sequencer — patterns and arranger."""

import numpy as np
import pytest

from mood_machine.config import build_config
from mood_machine.sequencer.arranger import DEFAULT_ARRANGEMENT, Arranger
from mood_machine.sequencer.patterns import (
    chord_midi_notes,
    get_bass_pattern,
    get_chord_progression,
    get_drum_patterns,
)

# ── Patterns ───────────────────────────────────────────────────────────────


class TestDrumPatterns:
    @pytest.mark.parametrize("style", ["sparse", "standard", "full", "variation"])
    def test_pattern_has_16_steps(self, style):
        pattern = get_drum_patterns(style)
        assert isinstance(pattern, dict)
        for inst, steps in pattern.items():
            assert len(steps) == 16, f"{inst} in {style} has {len(steps)} steps"

    def test_standard_has_kick(self):
        pattern = get_drum_patterns("standard")
        assert "kick" in pattern
        assert sum(pattern["kick"]) > 0


class TestBassPatterns:
    def test_returns_list_of_dicts(self):
        pattern = get_bass_pattern(36, "standard")
        assert isinstance(pattern, list)
        assert all(isinstance(p, dict) for p in pattern)
        assert all("midi" in p for p in pattern)


class TestChordProgressions:
    def test_chord_midi_notes(self):
        notes = chord_midi_notes("C", "major", octave=4)
        assert isinstance(notes, list)
        assert len(notes) >= 3
        assert 60 in notes  # C4

    def test_get_chord_progression(self):
        config = [
            {"root": "A", "type": "minor7", "bars": 2},
            {"root": "F", "type": "major7", "bars": 2},
        ]
        prog = get_chord_progression(config)
        assert len(prog) == 2
        assert "midi_notes" in prog[0]
        assert "bars" in prog[0]


# ── Arranger ───────────────────────────────────────────────────────────────


class TestArranger:
    @pytest.fixture()
    def arranger(self):
        cfg = build_config(mood="melancholic", bpm=120, seed=42)
        return Arranger(bpm=120, config=cfg)

    def test_arrange_returns_stems(self, arranger):
        stems = arranger.arrange()
        assert isinstance(stems, dict)
        expected = {"kick", "snare", "hihat", "clap", "bass", "pads", "textures", "vocals"}
        assert expected == set(stems.keys())

    def test_stems_same_length(self, arranger):
        stems = arranger.arrange()
        lengths = {name: len(arr) for name, arr in stems.items()}
        assert len(set(lengths.values())) == 1, f"Mismatched lengths: {lengths}"

    def test_stems_have_audio(self, arranger):
        stems = arranger.arrange()
        # At least kick and pads should have content
        assert np.max(np.abs(stems["kick"])) > 0.01
        assert np.max(np.abs(stems["pads"])) > 0.01

    def test_default_arrangement_structure(self):
        assert len(DEFAULT_ARRANGEMENT) > 0
        total_bars = sum(bars for _, bars in DEFAULT_ARRANGEMENT)
        assert total_bars > 0


class TestHumanisation:
    """The backing humanisation must be alive (bars vary) yet reproducible."""

    def _drum_render(self, seed: int, bars: int = 16):
        cfg = build_config(mood="melancholic", bpm=120, seed=seed)
        np.random.seed(seed)
        arr = Arranger(bpm=120, config=cfg)
        return arr, arr._render_drums(get_drum_patterns("full"), bars=bars, swing=0.6, vel_var=0.2)

    def test_render_is_deterministic_under_seed(self):
        # Same seed -> bit-identical stems (humanisation draws from seeded RNG).
        _, a = self._drum_render(42)
        _, b = self._drum_render(42)
        assert a.keys() == b.keys()
        for k in a:
            assert np.array_equal(a[k], b[k]), f"{k} not reproducible under a fixed seed"

    def test_bars_are_not_identical(self):
        # Two consecutive verse bars must differ — proves the humanisation
        # (accents, drift, drops/adds) is active rather than a literal repeat.
        arr, stems = self._drum_render(7)
        bar = int(arr.spb * arr.sr)
        hh = stems["hihat"]
        bar0, bar1 = hh[:bar], hh[bar : 2 * bar]
        assert not np.allclose(bar0, bar1)

    def test_bass_is_deterministic_under_seed(self):
        from mood_machine.synth.bass import BassSynthesizer

        pattern = get_bass_pattern(33, "standard")
        kw = dict(
            character="warm",
            timing_offset_ms=8,
            drift_ms=4,
            detune_cents=4,
            drift_cents=5,
            env_jitter=0.15,
        )

        def render():
            np.random.seed(99)
            return BassSynthesizer(**kw).render_pattern(pattern, 120, bars=8)

        assert np.array_equal(render(), render())
