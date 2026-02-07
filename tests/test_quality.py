"""Tests for mood_machine.quality — quality checks and report."""

import numpy as np

from mood_machine.quality import (
    CheckResult,
    QualityReport,
    Severity,
    check_clipping_events,
    check_duration,
    check_dynamic_range,
    check_master_peak,
    check_silence_gaps,
    check_stem_presence,
    check_stereo_balance,
    check_vocal_audibility,
    run_quality_check,
)
from mood_machine.synth.core import SAMPLE_RATE, pan_stereo, sine

# ── Helpers ────────────────────────────────────────────────────────────────


def _stereo_tone(freq=440, duration=5.0, level=0.5):
    """Quick stereo test signal."""
    mono = sine(freq, duration) * level
    return pan_stereo(mono, 0.0)


def _make_stems(n=SAMPLE_RATE * 5, vocal_level=0.3):
    """Minimal stem dict for testing."""
    return {
        "kick": np.random.randn(n) * 0.3,
        "snare": np.random.randn(n) * 0.2,
        "bass": np.random.randn(n) * 0.4,
        "pads": np.random.randn(n) * 0.2,
        "vocals": np.random.randn(n) * vocal_level,
    }


# ── Master peak ───────────────────────────────────────────────────────────


class TestCheckMasterPeak:
    def test_normal_level_passes(self):
        master = _stereo_tone(level=0.8)
        result = check_master_peak(master)
        assert result.severity == Severity.PASS

    def test_clipping_fails(self):
        master = _stereo_tone(level=1.5)
        result = check_master_peak(master)
        assert result.severity == Severity.FAIL

    def test_too_quiet_warns(self):
        master = _stereo_tone(level=0.05)
        result = check_master_peak(master)
        assert result.severity == Severity.WARN


# ── Dynamic range ─────────────────────────────────────────────────────────


class TestCheckDynamicRange:
    def test_normal_range_passes(self):
        # Build a signal with realistic dynamic range: loud peaks then quiet tail
        n_samples = SAMPLE_RATE * 2
        t = np.linspace(0, 2.0, n_samples)
        sig = np.sin(2 * np.pi * 440 * t)
        # Apply envelope with sharp transients and quiet sections
        env = np.zeros(n_samples)
        burst_len = SAMPLE_RATE // 10  # 0.1s bursts
        for start in range(0, n_samples, SAMPLE_RATE // 2):
            end = min(start + burst_len, n_samples)
            env[start:end] = 0.9
        # Add low-level fill between bursts
        env[env == 0] = 0.02
        sig *= env
        master = np.column_stack([sig, sig])
        result = check_dynamic_range(master)
        assert result.severity == Severity.PASS

    def test_silent_fails(self):
        master = np.zeros((SAMPLE_RATE, 2))
        result = check_dynamic_range(master)
        assert result.severity == Severity.FAIL


# ── Stereo balance ────────────────────────────────────────────────────────


class TestCheckStereoBalance:
    def test_centered_passes(self):
        master = _stereo_tone()
        result = check_stereo_balance(master)
        assert result.severity == Severity.PASS

    def test_imbalanced_warns(self):
        n = SAMPLE_RATE * 2
        master = np.column_stack([np.ones(n) * 0.8, np.ones(n) * 0.1])
        result = check_stereo_balance(master)
        assert result.severity == Severity.WARN


# ── Silence gaps ──────────────────────────────────────────────────────────


class TestCheckSilenceGaps:
    def test_no_gaps(self):
        master = _stereo_tone(duration=10.0)
        result = check_silence_gaps(master)
        assert result.severity == Severity.PASS

    def test_long_gap_warns(self):
        n = SAMPLE_RATE * 30
        master = np.zeros((n, 2))
        # Audio only in first and last 3 seconds
        t = np.arange(SAMPLE_RATE * 3) / SAMPLE_RATE
        burst = np.sin(2 * np.pi * 440 * t) * 0.5
        master[: len(burst), 0] = burst
        master[: len(burst), 1] = burst
        master[-len(burst) :, 0] = burst
        master[-len(burst) :, 1] = burst
        result = check_silence_gaps(master)
        assert result.severity == Severity.WARN


# ── Stem presence ─────────────────────────────────────────────────────────


class TestCheckStemPresence:
    def test_all_present(self):
        stems = _make_stems()
        result = check_stem_presence(stems)
        assert result.severity == Severity.PASS

    def test_missing_stem_fails(self):
        stems = _make_stems()
        stems["kick"] = np.zeros(len(stems["kick"]))
        result = check_stem_presence(stems)
        assert result.severity == Severity.FAIL


# ── Vocal audibility ─────────────────────────────────────────────────────


class TestCheckVocalAudibility:
    def test_audible_vocals_pass(self):
        stems = _make_stems(vocal_level=0.5)
        master = _stereo_tone(duration=5.0, level=0.5)
        result = check_vocal_audibility(stems, master)
        assert result.severity == Severity.PASS

    def test_silent_vocals_warn(self):
        stems = _make_stems(vocal_level=0.0)
        master = _stereo_tone(duration=5.0)
        result = check_vocal_audibility(stems, master)
        assert result.severity == Severity.WARN

    def test_no_vocal_stem(self):
        stems = {"kick": np.random.randn(SAMPLE_RATE * 5) * 0.3}
        master = _stereo_tone(duration=5.0)
        result = check_vocal_audibility(stems, master)
        assert result.severity == Severity.WARN


# ── Clipping events ──────────────────────────────────────────────────────


class TestCheckClippingEvents:
    def test_no_clipping(self):
        master = _stereo_tone(level=0.5)
        result = check_clipping_events(master)
        assert result.severity == Severity.PASS

    def test_clipping_detected(self):
        master = _stereo_tone(level=0.5)
        # Inject clipping
        master[1000:1500, 0] = 1.0
        result = check_clipping_events(master)
        assert result.severity in (Severity.WARN, Severity.FAIL)


# ── Duration ──────────────────────────────────────────────────────────────


class TestCheckDuration:
    def test_normal_duration(self):
        master = _stereo_tone(duration=120.0)
        result = check_duration(master, expected_seconds=120.0)
        assert result.severity == Severity.PASS

    def test_too_short_fails(self):
        master = _stereo_tone(duration=5.0)
        result = check_duration(master)
        assert result.severity == Severity.FAIL


# ── Full report ───────────────────────────────────────────────────────────


class TestQualityReport:
    def test_report_all_pass(self):
        report = QualityReport()
        report.add(CheckResult("test1", Severity.PASS, "ok"))
        report.add(CheckResult("test2", Severity.PASS, "ok"))
        assert report.passed
        assert report.n_pass == 2

    def test_report_with_failure(self):
        report = QualityReport()
        report.add(CheckResult("test1", Severity.PASS, "ok"))
        report.add(CheckResult("test2", Severity.FAIL, "bad"))
        assert not report.passed
        assert report.n_fail == 1


class TestRunQualityCheck:
    def test_full_check(self):
        master = _stereo_tone(duration=60.0, level=0.7)
        stems = _make_stems(n=SAMPLE_RATE * 60, vocal_level=0.3)
        report = run_quality_check(master, stems=stems, print_report=False)
        assert isinstance(report, QualityReport)
        assert len(report.checks) >= 7
