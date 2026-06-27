"""Tests for mood_machine.mixing — effects and mixer."""

import numpy as np
import pytest

from mood_machine.mixing import effects
from mood_machine.mixing.mixer import Mixer
from mood_machine.synth.core import SAMPLE_RATE, sine

# ── Effects ────────────────────────────────────────────────────────────────


class TestReverb:
    def test_output_length(self):
        audio = sine(440, 0.5)
        wet = effects.reverb(audio, wet=0.3)
        assert len(wet) == len(audio)

    def test_wet_zero_is_nearly_dry(self):
        audio = sine(440, 0.5)
        low_wet = effects.reverb(audio, wet=0.05)
        high_wet = effects.reverb(audio, wet=0.8)
        # Higher wetness should change the signal more
        diff_low = np.mean(np.abs(low_wet - audio))
        diff_high = np.mean(np.abs(high_wet - audio))
        assert diff_high > diff_low


class TestDelay:
    def test_output_length(self):
        audio = sine(440, 0.5)
        result = effects.delay(audio, delay_time=0.2)
        assert len(result) == len(audio)

    def test_adds_echoes(self):
        # Impulse → delay should have energy after the impulse
        impulse = np.zeros(SAMPLE_RATE)
        impulse[0] = 1.0
        result = effects.delay(impulse, delay_time=0.1, wet=0.5, feedback=0.3)
        # Check there's energy around the 0.1s mark
        delay_idx = int(0.1 * SAMPLE_RATE)
        assert np.max(np.abs(result[delay_idx : delay_idx + 100])) > 0.1


class TestCompress:
    def test_reduces_peaks(self):
        audio = sine(440, 0.5)
        compressed = effects.compress(audio, threshold_db=-6, ratio=4)
        assert np.max(np.abs(compressed)) < np.max(np.abs(audio))

    def test_makeup_gain(self):
        audio = sine(440, 0.5) * 0.1  # quiet signal
        with_makeup = effects.compress(audio, threshold_db=-30, ratio=4, makeup_db=12)
        without_makeup = effects.compress(audio, threshold_db=-30, ratio=4, makeup_db=0)
        assert np.max(np.abs(with_makeup)) > np.max(np.abs(without_makeup))


class TestFades:
    def test_fade_in(self):
        audio = np.ones(SAMPLE_RATE)
        faded = effects.fade_in(audio, duration=0.5)
        assert faded[0] == pytest.approx(0.0, abs=1e-6)
        assert faded[-1] == pytest.approx(1.0)

    def test_fade_out(self):
        audio = np.ones(SAMPLE_RATE)
        faded = effects.fade_out(audio, duration=0.5)
        assert faded[0] == pytest.approx(1.0)
        assert faded[-1] == pytest.approx(0.0, abs=1e-6)

    def test_fade_stereo(self):
        stereo = np.ones((SAMPLE_RATE, 2))
        faded = effects.fade_in(stereo, duration=0.5)
        assert faded[0, 0] == pytest.approx(0.0, abs=1e-6)
        assert faded[-1, 0] == pytest.approx(1.0)


class TestStereoWiden:
    def test_mono_passthrough(self):
        mono = np.ones(100)
        assert np.array_equal(effects.stereo_widen(mono), mono)

    def test_widen_changes_stereo(self):
        stereo = np.column_stack([np.ones(100) * 0.8, np.ones(100) * 0.6])
        widened = effects.stereo_widen(stereo, amount=0.8)
        # L-R difference should be larger
        orig_diff = np.mean(np.abs(stereo[:, 0] - stereo[:, 1]))
        wide_diff = np.mean(np.abs(widened[:, 0] - widened[:, 1]))
        assert wide_diff > orig_diff


class TestSoftClip:
    def test_limits_output(self):
        audio = np.array([2.0, -3.0, 0.5])
        clipped = effects.soft_clip(audio, drive=1.5)
        # tanh saturation: max is 1/tanh(drive) ≈ 1.105 for drive=1.5
        theoretical_max = 1.0 / np.tanh(1.5)
        assert np.max(np.abs(clipped)) <= theoretical_max + 0.01
        # Values should still be reduced from the originals
        assert np.max(np.abs(clipped)) < np.max(np.abs(audio))


class TestEQ:
    def test_low_shelf_boost(self):
        audio = sine(100, 0.5)
        boosted = effects.low_shelf(audio, gain_db=6.0, freq=200.0)
        assert np.max(np.abs(boosted)) > np.max(np.abs(audio))

    def test_high_shelf_cut(self):
        audio = sine(10000, 0.5)
        cut = effects.high_shelf(audio, gain_db=-6.0, freq=8000.0)
        assert np.std(cut) < np.std(audio)


# ── Mixer ──────────────────────────────────────────────────────────────────


class TestMixer:
    @pytest.fixture()
    def stems(self):
        n = SAMPLE_RATE * 5
        return {
            "kick": np.random.randn(n) * 0.3,
            "snare": np.random.randn(n) * 0.2,
            "hihat": np.random.randn(n) * 0.1,
            "clap": np.zeros(n),
            "bass": np.random.randn(n) * 0.4,
            "pads": np.random.randn(n) * 0.2,
            "textures": np.random.randn(n) * 0.05,
            "vocals": np.random.randn(n) * 0.3,
        }

    def test_mix_returns_stereo(self, stems):
        mixer = Mixer(stems=stems, bpm=75)
        master = mixer.mix()
        assert master.ndim == 2
        assert master.shape[1] == 2

    def test_mix_normalised(self, stems):
        mixer = Mixer(stems=stems, bpm=75)
        master = mixer.mix()
        peak_db = 20 * np.log10(np.max(np.abs(master)) + 1e-10)
        assert peak_db > -3  # should be normalised to ~-1 dBFS

    def test_silent_stems_skipped(self):
        n = SAMPLE_RATE * 2
        stems = {
            "kick": np.zeros(n),
            "bass": np.random.randn(n) * 0.3,
        }
        mixer = Mixer(stems=stems, bpm=75)
        master = mixer.mix()
        assert master.ndim == 2

    def test_export_wav(self, stems, tmp_path):
        mixer = Mixer(stems=stems, bpm=75)
        master = mixer.mix()
        path = mixer.export_wav(master, tmp_path / "test.wav")
        assert path.exists()
        assert path.suffix == ".wav"


def test_mixer_accepts_vocal_reverb_room():
    import numpy as np

    from mood_machine.mixing.mixer import Mixer

    stems = {"vocals": np.zeros(1000), "kick": np.zeros(1000)}
    m = Mixer(stems=stems, vocal_reverb_room=0.7)
    assert m.vocal_reverb_room == 0.7
