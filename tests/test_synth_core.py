"""Tests for mood_machine.synth.core — oscillators, envelopes, filters, utilities."""

import numpy as np
import pytest

from mood_machine.synth.core import (
    SAMPLE_RATE,
    adsr,
    bandpass,
    db_to_gain,
    exp_decay,
    highpass,
    lowpass,
    midi_to_freq,
    mix_arrays,
    noise,
    normalize,
    note_freq,
    note_to_midi,
    numpy_to_pydub,
    pad_to_length,
    pan_stereo,
    place_audio,
    pydub_to_numpy,
    saw,
    sine,
    square,
    stereo_mix,
    triangle,
)

# ── Pitch helpers ──────────────────────────────────────────────────────────


class TestPitchHelpers:
    def test_note_to_midi_a4(self):
        assert note_to_midi("A4") == 69

    def test_note_to_midi_c4(self):
        assert note_to_midi("C4") == 60

    def test_note_to_midi_sharp(self):
        assert note_to_midi("C#4") == 61

    def test_note_to_midi_flat(self):
        assert note_to_midi("Db4") == 61

    def test_midi_to_freq_a4(self):
        assert midi_to_freq(69) == pytest.approx(440.0)

    def test_note_freq_a4(self):
        assert note_freq("A4") == pytest.approx(440.0)

    def test_midi_to_freq_octave(self):
        # One octave up should double the frequency
        assert midi_to_freq(81) == pytest.approx(midi_to_freq(69) * 2)


# ── Oscillators ────────────────────────────────────────────────────────────


class TestOscillators:
    @pytest.fixture()
    def duration(self):
        return 0.1

    def test_sine_length(self, duration):
        s = sine(440, duration)
        assert len(s) == int(SAMPLE_RATE * duration)

    def test_sine_range(self, duration):
        s = sine(440, duration)
        assert np.max(s) <= 1.0 + 1e-9
        assert np.min(s) >= -1.0 - 1e-9

    def test_saw_length(self, duration):
        assert len(saw(440, duration)) == int(SAMPLE_RATE * duration)

    def test_triangle_length(self, duration):
        assert len(triangle(440, duration)) == int(SAMPLE_RATE * duration)

    def test_square_length(self, duration):
        assert len(square(440, duration)) == int(SAMPLE_RATE * duration)

    def test_noise_length(self, duration):
        assert len(noise(duration)) == int(SAMPLE_RATE * duration)

    def test_noise_is_nonzero(self):
        n = noise(0.5)
        assert np.max(np.abs(n)) > 0


# ── Envelopes ──────────────────────────────────────────────────────────────


class TestEnvelopes:
    def test_adsr_length(self):
        env = adsr(SAMPLE_RATE, attack=0.1, decay=0.1, sustain=0.5, release=0.2)
        assert len(env) == SAMPLE_RATE

    def test_adsr_starts_at_zero(self):
        env = adsr(SAMPLE_RATE, attack=0.1, decay=0.1, sustain=0.5, release=0.2)
        assert env[0] == pytest.approx(0.0, abs=1e-6)

    def test_adsr_ends_at_zero(self):
        env = adsr(SAMPLE_RATE, attack=0.1, decay=0.1, sustain=0.5, release=0.2)
        assert env[-1] == pytest.approx(0.0, abs=0.02)

    def test_exp_decay_starts_at_one(self):
        env = exp_decay(SAMPLE_RATE)
        assert env[0] == pytest.approx(1.0, abs=1e-3)

    def test_exp_decay_decays(self):
        env = exp_decay(SAMPLE_RATE)
        assert env[-1] < env[0]


# ── Filters ────────────────────────────────────────────────────────────────


class TestFilters:
    def test_lowpass_attenuates_high_freq(self):
        # Mix a low and high sine, lowpass should attenuate the high one
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        low = np.sin(2 * np.pi * 100 * t)
        high = np.sin(2 * np.pi * 8000 * t)
        mix = low + high
        filtered = lowpass(mix, 500)
        # Energy above 4kHz should be much less after filtering
        assert np.std(filtered) < np.std(mix)

    def test_highpass_attenuates_low_freq(self):
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        low = np.sin(2 * np.pi * 50 * t)
        high = np.sin(2 * np.pi * 5000 * t)
        mix = low + high
        filtered = highpass(mix, 1000)
        # The filtered signal should have less low-freq energy
        assert np.std(filtered) < np.std(mix)

    def test_bandpass_shape(self):
        sig = noise(0.5)
        filtered = bandpass(sig, 200, 2000)
        assert len(filtered) == len(sig)


# ── Utilities ──────────────────────────────────────────────────────────────


class TestUtilities:
    def test_normalize_peak(self):
        audio = np.array([0.5, -0.3, 0.1])
        normed = normalize(audio, peak=0.8)
        assert np.max(np.abs(normed)) == pytest.approx(0.8)

    def test_normalize_silent(self):
        audio = np.zeros(100)
        normed = normalize(audio)
        assert np.max(np.abs(normed)) == 0.0

    def test_db_to_gain(self):
        assert db_to_gain(0) == pytest.approx(1.0)
        assert db_to_gain(-6) == pytest.approx(0.5012, rel=0.01)
        assert db_to_gain(6) == pytest.approx(1.9953, rel=0.01)

    def test_mix_arrays_different_lengths(self):
        a = np.ones(10)
        b = np.ones(20) * 0.5
        result = mix_arrays(a, b)
        assert len(result) == 20
        assert result[5] == pytest.approx(1.5)
        assert result[15] == pytest.approx(0.5)

    def test_pad_to_length_extend(self):
        audio = np.ones(10)
        padded = pad_to_length(audio, 20)
        assert len(padded) == 20
        assert padded[15] == 0.0

    def test_pad_to_length_truncate(self):
        audio = np.ones(20)
        padded = pad_to_length(audio, 10)
        assert len(padded) == 10

    def test_place_audio(self):
        target = np.zeros(100)
        source = np.ones(10) * 0.5
        place_audio(target, source, 20)
        assert target[20] == pytest.approx(0.5)
        assert target[29] == pytest.approx(0.5)
        assert target[30] == pytest.approx(0.0)

    def test_place_audio_clips_at_end(self):
        target = np.zeros(10)
        source = np.ones(20)
        place_audio(target, source, 5)
        assert target[5] == pytest.approx(1.0)
        assert len(target) == 10

    def test_pan_stereo_center(self):
        mono = np.ones(100)
        stereo = pan_stereo(mono, 0.0)
        assert stereo.shape == (100, 2)
        assert stereo[0, 0] == pytest.approx(stereo[0, 1], abs=0.01)

    def test_pan_stereo_hard_left(self):
        mono = np.ones(100)
        stereo = pan_stereo(mono, -1.0)
        assert stereo[0, 0] > stereo[0, 1]
        assert stereo[0, 1] == pytest.approx(0.0, abs=1e-6)

    def test_stereo_mix(self):
        a = np.ones((10, 2)) * 0.5
        b = np.ones((20, 2)) * 0.3
        result = stereo_mix(a, b)
        assert result.shape == (20, 2)
        assert result[5, 0] == pytest.approx(0.8)
        assert result[15, 0] == pytest.approx(0.3)


# ── Pydub conversion round-trip ───────────────────────────────────────────


class TestPydubConversion:
    def test_mono_round_trip(self):
        audio = sine(440, 0.1)
        seg = numpy_to_pydub(audio)
        back = pydub_to_numpy(seg)
        # Allow small quantisation error from int16
        assert np.allclose(audio, back, atol=1e-3)

    def test_stereo_round_trip(self):
        mono = sine(440, 0.1)
        stereo = pan_stereo(mono, 0.3)
        seg = numpy_to_pydub(stereo)
        back = pydub_to_numpy(seg)
        assert back.shape == stereo.shape
        assert np.allclose(stereo, back, atol=1e-3)
