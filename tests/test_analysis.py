"""Tests for the audio analysis / reverse-engineering toolkit."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mood_machine.analysis.analyzer import (
    TrackProfile,
    _bandpass,
    analyze_track,
    load_audio,
)
from mood_machine.analysis.comparator import (
    MatchLevel,
    compare_profiles,
)
from mood_machine.analysis.parameter_mapper import (
    ParameterSuggestion,
    suggest_parameters,
)
from mood_machine.analysis.report import (
    print_analysis_report,
    print_comparison_report,
    print_suggestions,
)
from mood_machine.config import build_config
from mood_machine.synth.core import SAMPLE_RATE

# ── Helpers ─────────────────────────────────────────────────────────────────


def _make_sine_wav(
    tmp_path: Path, freq: float = 440.0, duration: float = 5.0, sr: int = SAMPLE_RATE
) -> Path:
    """Generate a mono sine wave WAV file."""
    from pydub import AudioSegment

    t = np.arange(int(sr * duration)) / sr
    samples = np.sin(2 * np.pi * freq * t) * 0.8
    samples_int = (samples * 32767).astype(np.int16)

    seg = AudioSegment(
        data=samples_int.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )
    path = tmp_path / "sine.wav"
    seg.export(str(path), format="wav")
    return path


def _make_stereo_wav(
    tmp_path: Path, width: float = 0.0, duration: float = 3.0, sr: int = SAMPLE_RATE
) -> Path:
    """Generate a stereo WAV with controllable width.

    *width* = 0 → identical L/R (mono), *width* = 1 → inverted L/R (max width).
    """
    from pydub import AudioSegment

    t = np.arange(int(sr * duration)) / sr
    base = np.sin(2 * np.pi * 440.0 * t) * 0.7

    # Create stereo with side content
    left = base * (1.0 + width * 0.5)
    right = base * (1.0 - width * 0.5)

    stereo = np.column_stack([left, right])
    interleaved = stereo.flatten()
    samples_int = (interleaved * 32767).astype(np.int16)

    seg = AudioSegment(
        data=samples_int.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=2,
    )
    path = tmp_path / "stereo.wav"
    seg.export(str(path), format="wav")
    return path


def _make_click_track(
    tmp_path: Path, bpm: float = 80.0, duration: float = 10.0, sr: int = SAMPLE_RATE
) -> Path:
    """Generate a click track at a specific BPM."""
    from pydub import AudioSegment

    n = int(sr * duration)
    audio = np.zeros(n)
    beat_interval = 60.0 / bpm
    click_len = int(0.005 * sr)  # 5ms click

    t_click = np.arange(click_len) / sr
    click = np.sin(2 * np.pi * 1000 * t_click) * np.exp(-t_click * 300) * 0.9

    pos = 0.0
    while pos < duration:
        idx = int(pos * sr)
        end = min(idx + click_len, n)
        src_len = end - idx
        if src_len > 0:
            audio[idx:end] += click[:src_len]
        pos += beat_interval

    samples_int = (audio * 32767).astype(np.int16)
    seg = AudioSegment(
        data=samples_int.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )
    path = tmp_path / "clicks.wav"
    seg.export(str(path), format="wav")
    return path


def _make_bandpass_noise(
    tmp_path: Path,
    low: float = 200.0,
    high: float = 400.0,
    duration: float = 5.0,
    sr: int = SAMPLE_RATE,
) -> Path:
    """Generate bandpass-filtered noise WAV."""
    from pydub import AudioSegment

    noise = np.random.default_rng(42).normal(0, 0.3, int(sr * duration))
    filtered = _bandpass(noise, low, high, sr)
    # Normalise
    peak = np.max(np.abs(filtered))
    if peak > 0:
        filtered = filtered / peak * 0.7

    samples_int = (filtered * 32767).astype(np.int16)
    seg = AudioSegment(
        data=samples_int.tobytes(),
        sample_width=2,
        frame_rate=sr,
        channels=1,
    )
    path = tmp_path / "noise.wav"
    seg.export(str(path), format="wav")
    return path


# ── TestLoadAudio ───────────────────────────────────────────────────────────


class TestLoadAudio:
    def test_load_mono_wav(self, tmp_path: Path):
        path = _make_sine_wav(tmp_path, duration=2.0)
        audio, sr = load_audio(path)
        assert isinstance(audio, np.ndarray)
        assert audio.ndim == 1  # mono
        assert sr == SAMPLE_RATE
        assert abs(len(audio) / sr - 2.0) < 0.1

    def test_load_stereo_wav(self, tmp_path: Path):
        path = _make_stereo_wav(tmp_path, width=0.5, duration=2.0)
        audio, _sr = load_audio(path)
        assert audio.ndim == 2
        assert audio.shape[1] == 2

    def test_load_stereo_as_mono(self, tmp_path: Path):
        path = _make_stereo_wav(tmp_path, width=0.5, duration=2.0)
        audio, _sr = load_audio(path, mono=True)
        assert audio.ndim == 1

    def test_load_range(self, tmp_path: Path):
        path = _make_sine_wav(tmp_path)
        audio, _ = load_audio(path)
        assert np.max(np.abs(audio)) <= 1.0

    def test_load_nonexistent(self, tmp_path: Path):
        with pytest.raises(FileNotFoundError):
            load_audio(tmp_path / "nope.wav")


# ── TestAnalyzer ────────────────────────────────────────────────────────────


class TestAnalyzer:
    @pytest.fixture()
    def sine_profile(self, tmp_path: Path) -> TrackProfile:
        path = _make_sine_wav(tmp_path, freq=440.0, duration=5.0)
        return analyze_track(path)

    @pytest.fixture()
    def click_profile(self, tmp_path: Path) -> TrackProfile:
        path = _make_click_track(tmp_path, bpm=80.0, duration=10.0)
        return analyze_track(path)

    def test_profile_type(self, sine_profile: TrackProfile):
        assert isinstance(sine_profile, TrackProfile)

    def test_duration(self, sine_profile: TrackProfile):
        assert abs(sine_profile.duration_seconds - 5.0) < 0.5

    def test_frequency_balance_sine(self, sine_profile: TrackProfile):
        """440Hz sine should have most energy in the mid band."""
        assert sine_profile.energy_mid > sine_profile.energy_sub + 10
        assert sine_profile.energy_mid > sine_profile.energy_high + 10

    def test_spectral_centroid_sine(self, sine_profile: TrackProfile):
        """440Hz sine centroid should be near 440Hz."""
        # Allow a reasonable margin since windowing affects centroid
        assert 200 < sine_profile.spectral_centroid_mean < 800

    def test_peak_sine(self, sine_profile: TrackProfile):
        """Sine at 0.8 amplitude should have peak near -2 dBFS."""
        assert -5 < sine_profile.peak_db < 0

    def test_dynamics_constant_signal(self, sine_profile: TrackProfile):
        """Constant-amplitude sine should have low RMS std."""
        assert sine_profile.rms_std_db < 5.0

    def test_bpm_click_track(self, click_profile: TrackProfile):
        """Click track at 80 BPM should detect approximately 80 BPM."""
        # BPM detection can be imprecise, especially for short tracks
        assert 60 < click_profile.bpm < 100

    def test_onset_rate_click(self, click_profile: TrackProfile):
        """Click track should have detectable onsets."""
        assert click_profile.onset_rate > 0.5

    def test_mfcc_populated(self, sine_profile: TrackProfile):
        assert len(sine_profile.mfcc_means) == 13

    def test_stereo_mono_signal(self, tmp_path: Path):
        """Mono signal should have zero stereo width."""
        path = _make_sine_wav(tmp_path)
        profile = analyze_track(path)
        assert profile.stereo_width_mean < 0.05

    def test_stereo_wide_signal(self, tmp_path: Path):
        """Stereo signal with large width should be detected."""
        path = _make_stereo_wav(tmp_path, width=0.8, duration=3.0)
        profile = analyze_track(path)
        assert profile.stereo_width_mean > 0.05

    def test_bandpass_noise_frequency(self, tmp_path: Path):
        """Bandpass noise (200-400Hz) should concentrate energy in the low band."""
        path = _make_bandpass_noise(tmp_path, low=200, high=400)
        profile = analyze_track(path)
        # The 200-400Hz band falls in low (80-250) and low-mid (250-500)
        assert profile.energy_low > profile.energy_high + 10
        assert profile.energy_low_mid > profile.energy_high + 10

    def test_to_dict(self, sine_profile: TrackProfile):
        d = sine_profile.to_dict()
        assert isinstance(d, dict)
        assert "bpm" in d
        assert "energy_sub" in d
        assert "mfcc_means" in d


# ── TestComparator ──────────────────────────────────────────────────────────


class TestComparator:
    def _make_profile(self, **overrides) -> TrackProfile:
        """Create a TrackProfile with defaults + overrides."""
        defaults = {
            "filepath": "test.wav",
            "duration_seconds": 60.0,
            "bpm": 78.0,
            "energy_sub": -20.0,
            "energy_low": -16.0,
            "energy_low_mid": -18.0,
            "energy_mid": -20.0,
            "energy_high_mid": -28.0,
            "energy_high": -35.0,
            "spectral_centroid_mean": 1200.0,
            "spectral_rolloff_mean": 4000.0,
            "spectral_bandwidth_mean": 1800.0,
            "spectral_flatness_mean": 0.05,
            "rms_mean_db": -18.0,
            "dynamic_range_db": 12.0,
            "crest_factor_db": 14.0,
            "stereo_width_mean": 0.3,
            "lr_balance_db": 0.0,
            "drum_density": 8.0,
            "transient_sharpness": 3.0,
            "onset_rate": 2.0,
        }
        defaults.update(overrides)
        return TrackProfile(**defaults)

    def test_identical_profiles(self):
        p = self._make_profile()
        report = compare_profiles(p, p)
        assert report.overall_similarity > 0.95
        for m in report.metrics:
            assert m.severity == MatchLevel.MATCH

    def test_divergent_bpm(self):
        ref = self._make_profile(bpm=78.0)
        gen = self._make_profile(bpm=126.0)
        report = compare_profiles(ref, gen)
        bpm_metric = next(m for m in report.metrics if "BPM" in m.name)
        assert bpm_metric.severity == MatchLevel.FAR
        assert bpm_metric.delta == pytest.approx(48.0)

    def test_close_bpm(self):
        ref = self._make_profile(bpm=78.0)
        gen = self._make_profile(bpm=80.0)
        report = compare_profiles(ref, gen)
        bpm_metric = next(m for m in report.metrics if "BPM" in m.name)
        assert bpm_metric.severity in (MatchLevel.MATCH, MatchLevel.CLOSE)

    def test_frequency_divergence(self):
        ref = self._make_profile(energy_sub=-15.0)
        gen = self._make_profile(energy_sub=-25.0)
        report = compare_profiles(ref, gen)
        sub_metric = next(m for m in report.metrics if "Sub" in m.name)
        assert sub_metric.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR)

    def test_worst_divergences(self):
        ref = self._make_profile(bpm=78, energy_sub=-15)
        gen = self._make_profile(bpm=150, energy_sub=-40)
        report = compare_profiles(ref, gen)
        worst = report.get_worst_divergences(3)
        assert len(worst) == 3
        assert worst[0].severity in (MatchLevel.DIVERGENT, MatchLevel.FAR)

    def test_get_by_category(self):
        p = self._make_profile()
        report = compare_profiles(p, p)
        freq = report.get_by_category("frequency")
        assert len(freq) > 0
        assert all(m.category == "frequency" for m in freq)

    def test_overall_similarity_range(self):
        ref = self._make_profile()
        gen = self._make_profile(bpm=200, energy_sub=-50)
        report = compare_profiles(ref, gen)
        assert 0.0 <= report.overall_similarity <= 1.0


# ── TestParameterMapper ─────────────────────────────────────────────────────


class TestParameterMapper:
    def _make_profile(self, **overrides) -> TrackProfile:
        defaults = {
            "filepath": "test.wav",
            "duration_seconds": 60.0,
            "bpm": 78.0,
            "energy_sub": -20.0,
            "energy_low": -16.0,
            "energy_low_mid": -18.0,
            "energy_mid": -20.0,
            "energy_high_mid": -28.0,
            "energy_high": -35.0,
            "spectral_centroid_mean": 1200.0,
            "spectral_rolloff_mean": 4000.0,
            "spectral_bandwidth_mean": 1800.0,
            "spectral_flatness_mean": 0.05,
            "rms_mean_db": -18.0,
            "dynamic_range_db": 12.0,
            "crest_factor_db": 14.0,
            "stereo_width_mean": 0.3,
            "lr_balance_db": 0.0,
            "drum_density": 8.0,
            "transient_sharpness": 3.0,
            "onset_rate": 2.0,
        }
        defaults.update(overrides)
        return TrackProfile(**defaults)

    def test_no_suggestions_when_matched(self):
        p = self._make_profile()
        report = compare_profiles(p, p)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        assert len(suggestions) == 0

    def test_bpm_suggestion(self):
        ref = self._make_profile(bpm=126.0)
        gen = self._make_profile(bpm=78.0)
        report = compare_profiles(ref, gen)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        bpm_sugg = [s for s in suggestions if s.config_key == "bpm"]
        assert len(bpm_sugg) == 1
        assert bpm_sugg[0].suggested_value == 126

    def test_low_sub_suggests_kick_boost(self):
        ref = self._make_profile(energy_sub=-15.0)
        gen = self._make_profile(energy_sub=-25.0)
        report = compare_profiles(ref, gen)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        kick_sugg = [s for s in suggestions if s.config_key == "levels.kick"]
        assert len(kick_sugg) >= 1
        # Should suggest raising kick level
        assert kick_sugg[0].suggested_value > kick_sugg[0].current_value

    def test_bright_suggests_lower_cutoff(self):
        ref = self._make_profile(spectral_centroid_mean=800.0)
        gen = self._make_profile(spectral_centroid_mean=1500.0)
        report = compare_profiles(ref, gen)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        cutoff_sugg = [s for s in suggestions if s.config_key == "synth.pad_filter_cutoff"]
        assert len(cutoff_sugg) >= 1
        assert cutoff_sugg[0].suggested_value < cutoff_sugg[0].current_value

    def test_suggestions_have_valid_fields(self):
        ref = self._make_profile(bpm=120, energy_sub=-10)
        gen = self._make_profile(bpm=78, energy_sub=-30)
        report = compare_profiles(ref, gen)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        for s in suggestions:
            assert isinstance(s, ParameterSuggestion)
            assert s.config_key
            assert s.reason
            assert s.confidence in ("high", "medium", "low")

    def test_suggestions_deduplicate(self):
        """Same config_key should not appear twice."""
        ref = self._make_profile(energy_sub=-10, energy_low=-10)
        gen = self._make_profile(energy_sub=-25, energy_low=-25)
        report = compare_profiles(ref, gen)
        config = build_config()
        suggestions = suggest_parameters(report, config)
        keys = [s.config_key for s in suggestions]
        assert len(keys) == len(set(keys))


# ── TestReport ──────────────────────────────────────────────────────────────


class TestReport:
    def _make_profile(self, **overrides) -> TrackProfile:
        defaults = {
            "filepath": "test.wav",
            "duration_seconds": 60.0,
            "bpm": 78.0,
            "energy_sub": -20.0,
            "energy_low": -16.0,
            "energy_low_mid": -18.0,
            "energy_mid": -20.0,
            "energy_high_mid": -28.0,
            "energy_high": -35.0,
            "spectral_centroid_mean": 1200.0,
            "rms_mean_db": -18.0,
            "dynamic_range_db": 12.0,
            "crest_factor_db": 14.0,
            "stereo_width_mean": 0.3,
        }
        defaults.update(overrides)
        return TrackProfile(**defaults)

    def test_print_analysis_report(self, capsys):
        p = self._make_profile()
        print_analysis_report(p)
        captured = capsys.readouterr()
        assert "TRACK ANALYSIS" in captured.out
        assert "BPM" in captured.out

    def test_print_comparison_report(self, capsys):
        ref = self._make_profile(bpm=78)
        gen = self._make_profile(bpm=120)
        report = compare_profiles(ref, gen)
        print_comparison_report(report)
        captured = capsys.readouterr()
        assert "REFERENCE vs GENERATED" in captured.out
        assert "similarity" in captured.out.lower()

    def test_print_suggestions_empty(self, capsys):
        print_suggestions([])
        captured = capsys.readouterr()
        assert "No parameter changes" in captured.out

    def test_print_suggestions_nonempty(self, capsys):
        suggestions = [
            ParameterSuggestion(
                config_key="bpm",
                current_value=78,
                suggested_value=120,
                reason="Reference is 120 BPM",
                confidence="high",
                source_metric="bpm",
            )
        ]
        print_suggestions(suggestions)
        captured = capsys.readouterr()
        assert "SUGGESTED" in captured.out
        assert "bpm" in captured.out


# ── TestCLI ─────────────────────────────────────────────────────────────────


class TestCLI:
    def test_analyze_help(self):
        """The analyze subcommand should be registered."""
        from mood_machine.cli import _build_parser

        parser = _build_parser()
        # Should not raise
        args = parser.parse_args(["analyze", "test.wav"])
        assert args.command == "analyze"
        assert args.reference == "test.wav"

    def test_analyze_with_compare(self):
        from mood_machine.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["analyze", "ref.wav", "--compare", "gen.wav", "--suggest"])
        assert args.command == "analyze"
        assert args.compare == "gen.wav"
        assert args.suggest is True

    def test_generate_backward_compat(self):
        """Running without a subcommand should still work (generate)."""
        from mood_machine.cli import _build_parser

        parser = _build_parser()
        args = parser.parse_args(["--mood", "paranoid", "--bpm", "85"])
        assert args.command is None  # no subcommand
        assert args.mood == "paranoid"
        assert args.bpm == 85

    def test_analyze_single_track(self, tmp_path: Path):
        """Full integration: analyze a single WAV file via CLI."""
        path = _make_sine_wav(tmp_path, duration=3.0)
        from mood_machine.cli import _build_parser, _run_analyze

        parser = _build_parser()
        args = parser.parse_args(["analyze", str(path)])
        rc = _run_analyze(args)
        assert rc == 0
