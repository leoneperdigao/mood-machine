"""
Quality check — validates a generated track meets production standards.

Can be used in two ways:
  1. **Inline** — called by the pipeline after mixing (operates on numpy arrays).
  2. **Standalone** — run from the command line on exported WAV / stems.

Each check returns a :class:`CheckResult` with a severity
(``PASS``, ``WARN``, ``FAIL``) and a human-readable message.
"""

from __future__ import annotations

import os
import glob
import textwrap
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, sosfilt

from mood_machine.synth.core import SAMPLE_RATE


# ========================================================================= #
#  Data model
# ========================================================================= #

class Severity(Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"

    def __str__(self) -> str:
        icons = {"pass": "✓", "warn": "⚠", "fail": "✗"}
        return icons[self.value]


@dataclass
class CheckResult:
    name: str
    severity: Severity
    message: str
    detail: str = ""

    def __str__(self) -> str:
        s = f"  {self.severity}  {self.name:32s}  {self.message}"
        if self.detail:
            s += f"\n{'':>39}{self.detail}"
        return s


@dataclass
class QualityReport:
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return all(c.severity != Severity.FAIL for c in self.checks)

    @property
    def n_pass(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.PASS)

    @property
    def n_warn(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.WARN)

    @property
    def n_fail(self) -> int:
        return sum(1 for c in self.checks if c.severity == Severity.FAIL)

    def add(self, result: CheckResult) -> None:
        self.checks.append(result)

    def print_report(self, header: str = "Quality Report") -> None:
        w = 60
        print(f"\n{'─' * w}")
        print(f"  🔍  {header}")
        print(f"{'─' * w}")
        for c in self.checks:
            print(c)
        print(f"{'─' * w}")
        summary = f"  {self.n_pass} passed · {self.n_warn} warnings · {self.n_fail} failures"
        if self.passed:
            print(f"  ✓ QUALITY OK{summary}")
        else:
            print(f"  ✗ QUALITY ISSUES{summary}")
        print(f"{'─' * w}\n")


# ========================================================================= #
#  Helpers
# ========================================================================= #

def _db(val: float) -> float:
    """Linear amplitude → dBFS."""
    return 20.0 * np.log10(val + 1e-10)


def _rms(audio: np.ndarray, start: int = 0, end: int | None = None) -> float:
    region = audio[start:end]
    if region.ndim == 2:
        region = region.mean(axis=1)
    return float(np.sqrt(np.mean(region ** 2)))


def _peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio)))


def _bandpass(audio: np.ndarray, low: float, high: float,
              sr: int = SAMPLE_RATE, order: int = 3) -> np.ndarray:
    nyq = sr / 2.0
    low_n = max(low / nyq, 1e-5)
    high_n = min(high / nyq, 0.9999)
    sos = butter(order, [low_n, high_n], btype="band", output="sos")
    if audio.ndim == 1:
        return sosfilt(sos, audio)
    return np.column_stack([sosfilt(sos, audio[:, ch]) for ch in range(audio.shape[1])])


def _find_non_silent_region(mono: np.ndarray, threshold: float = 0.005,
                            frame_size: int = 4096) -> tuple[int, int]:
    """Return (start_sample, end_sample) of the non-silent region."""
    n_frames = len(mono) // frame_size
    first, last = len(mono), 0
    for i in range(n_frames):
        chunk = mono[i * frame_size:(i + 1) * frame_size]
        if np.max(np.abs(chunk)) > threshold:
            first = min(first, i * frame_size)
            last = max(last, (i + 1) * frame_size)
    return first, min(last, len(mono))


# ========================================================================= #
#  Individual checks
# ========================================================================= #

def check_master_peak(master: np.ndarray) -> CheckResult:
    """Master should be normalised to ~ -1 dBFS with no hard clipping."""
    peak = _peak(master)
    peak_db = _db(peak)

    if peak > 1.0:
        return CheckResult("Master peak", Severity.FAIL,
                           f"{peak_db:+.1f} dBFS — hard clipping detected",
                           f"peak amplitude = {peak:.4f}")
    if peak_db < -6:
        return CheckResult("Master peak", Severity.WARN,
                           f"{peak_db:+.1f} dBFS — too quiet (expected ≥ -3 dBFS)")
    if peak_db > -0.3:
        return CheckResult("Master peak", Severity.WARN,
                           f"{peak_db:+.1f} dBFS — very hot, risk of inter-sample clipping")
    return CheckResult("Master peak", Severity.PASS,
                       f"{peak_db:+.1f} dBFS")


def check_dynamic_range(master: np.ndarray, sr: int = SAMPLE_RATE) -> CheckResult:
    """Check crest factor (peak-to-RMS ratio) as a dynamic range proxy."""
    if master.ndim == 2:
        mono = master.mean(axis=1)
    else:
        mono = master
    peak = _peak(mono)
    rms = _rms(mono)
    if rms < 1e-10:
        return CheckResult("Dynamic range", Severity.FAIL, "Track is silent")

    crest_db = _db(peak) - _db(rms)

    if crest_db < 6:
        return CheckResult("Dynamic range", Severity.WARN,
                           f"crest = {crest_db:.1f} dB — over-compressed",
                           "Expected 8–20 dB for trip-hop")
    if crest_db > 25:
        return CheckResult("Dynamic range", Severity.WARN,
                           f"crest = {crest_db:.1f} dB — very sparse, may feel empty")
    return CheckResult("Dynamic range", Severity.PASS,
                       f"crest = {crest_db:.1f} dB")


def check_stereo_balance(master: np.ndarray) -> CheckResult:
    """Left–right balance should be roughly even."""
    if master.ndim != 2 or master.shape[1] != 2:
        return CheckResult("Stereo balance", Severity.PASS, "mono — N/A")

    rms_l = _rms(master[:, 0])
    rms_r = _rms(master[:, 1])
    if rms_l < 1e-10 and rms_r < 1e-10:
        return CheckResult("Stereo balance", Severity.FAIL, "Silent")

    diff_db = abs(_db(rms_l) - _db(rms_r))
    if diff_db > 3.0:
        louder = "left" if rms_l > rms_r else "right"
        return CheckResult("Stereo balance", Severity.WARN,
                           f"{diff_db:.1f} dB imbalance toward {louder}")
    return CheckResult("Stereo balance", Severity.PASS,
                       f"L/R difference = {diff_db:.1f} dB")


def check_frequency_balance(master: np.ndarray, sr: int = SAMPLE_RATE) -> CheckResult:
    """Basic spectral tilt: compare low (60-250), mid (250-4k), high (4k-16k) energy."""
    if master.ndim == 2:
        mono = master.mean(axis=1)
    else:
        mono = master

    low = _rms(_bandpass(mono, 60, 250, sr))
    mid = _rms(_bandpass(mono, 250, 4000, sr))
    high = _rms(_bandpass(mono, 4000, min(16000, sr // 2 - 1), sr))

    low_db, mid_db, high_db = _db(low), _db(mid), _db(high)

    issues: list[str] = []
    if low_db - mid_db > 10:
        issues.append("very bass-heavy")
    if mid_db - low_db > 10:
        issues.append("thin/no bass")
    if high_db - mid_db > 6:
        issues.append("harsh/bright")

    detail = f"low={low_db:+.1f}  mid={mid_db:+.1f}  high={high_db:+.1f} dBFS"
    if issues:
        return CheckResult("Frequency balance", Severity.WARN,
                           ", ".join(issues), detail)
    return CheckResult("Frequency balance", Severity.PASS, detail)


def check_silence_gaps(master: np.ndarray, sr: int = SAMPLE_RATE,
                       max_gap_s: float = 8.0) -> CheckResult:
    """Detect unexpected silence gaps > *max_gap_s* seconds inside the track."""
    if master.ndim == 2:
        mono = np.abs(master).max(axis=1)
    else:
        mono = np.abs(master)

    frame = int(0.1 * sr)  # 100 ms frames
    n_frames = len(mono) // frame
    threshold = 0.002

    silent_run = 0
    longest_gap = 0.0
    gap_position = 0.0

    # Skip first/last 2 seconds (fade in/out)
    margin = int(2.0 * sr) // frame
    for i in range(margin, n_frames - margin):
        chunk_peak = np.max(mono[i * frame:(i + 1) * frame])
        if chunk_peak < threshold:
            silent_run += 1
            gap_s = silent_run * 0.1
            if gap_s > longest_gap:
                longest_gap = gap_s
                gap_position = (i - silent_run + 1) * 0.1
        else:
            silent_run = 0

    if longest_gap > max_gap_s:
        return CheckResult("Silence gaps", Severity.WARN,
                           f"{longest_gap:.1f}s gap at {gap_position:.1f}s",
                           f"Expected max {max_gap_s}s")
    return CheckResult("Silence gaps", Severity.PASS,
                       f"longest gap = {longest_gap:.1f}s")


def check_vocal_audibility(
    stems: dict[str, np.ndarray],
    master: np.ndarray,
    instrumental: np.ndarray | None = None,
    sr: int = SAMPLE_RATE,
) -> CheckResult:
    """Ensure vocals are audible relative to the backing."""
    vox = stems.get("vocals")
    if vox is None or _peak(vox) < 1e-8:
        return CheckResult("Vocal audibility", Severity.WARN,
                           "No vocal stem present")

    # Find where vocals are active
    start, end = _find_non_silent_region(vox)
    if end <= start:
        return CheckResult("Vocal audibility", Severity.WARN,
                           "Vocal stem is silent")

    # Compare full mix with and without vocals
    if instrumental is not None:
        mix_region = master[start:end]
        inst_region = instrumental[start:min(end, len(instrumental))]
        if mix_region.ndim == 2:
            mix_region = mix_region.mean(axis=1)
        if inst_region.ndim == 2:
            inst_region = inst_region.mean(axis=1)

        # Trim to same length
        min_len = min(len(mix_region), len(inst_region))
        diff = mix_region[:min_len] - inst_region[:min_len]
        vocal_rms = _rms(diff)
        backing_rms = _rms(inst_region[:min_len])
    else:
        # Estimate from stems: sum everything except vocals
        backing = np.zeros(end - start)
        for name, arr in stems.items():
            if name == "vocals":
                continue
            region = arr[start:end]
            backing[:len(region)] += region[:len(backing)]
        vocal_rms = _rms(vox[start:end])
        backing_rms = _rms(backing)

    if backing_rms < 1e-10:
        return CheckResult("Vocal audibility", Severity.PASS,
                           "Vocals present, no backing to compare")

    ratio_db = _db(vocal_rms) - _db(backing_rms)
    vox_dur = (end - start) / sr

    detail = (f"vocal RMS={_db(vocal_rms):+.1f} dBFS, "
              f"backing RMS={_db(backing_rms):+.1f} dBFS, "
              f"active {vox_dur:.1f}s")

    if ratio_db < -12:
        return CheckResult("Vocal audibility", Severity.FAIL,
                           f"vocals buried at {ratio_db:+.1f} dB vs backing",
                           detail)
    if ratio_db < -6:
        return CheckResult("Vocal audibility", Severity.WARN,
                           f"vocals quiet at {ratio_db:+.1f} dB vs backing",
                           detail)
    return CheckResult("Vocal audibility", Severity.PASS,
                       f"vocals at {ratio_db:+.1f} dB vs backing", detail)


def check_stem_presence(
    stems: dict[str, np.ndarray],
    expected: set[str] | None = None,
) -> CheckResult:
    """Every expected stem should have non-trivial audio."""
    if expected is None:
        expected = {"kick", "snare", "bass", "pads", "vocals"}

    silent = []
    present = []
    for name in sorted(expected):
        arr = stems.get(name)
        if arr is None or _peak(arr) < 1e-8:
            silent.append(name)
        else:
            present.append(name)

    if silent:
        if "vocals" in silent and len(silent) == 1:
            sev = Severity.WARN  # might be intentional instrumental
        else:
            sev = Severity.FAIL
        return CheckResult("Stem presence", sev,
                           f"silent: {', '.join(silent)}",
                           f"present: {', '.join(present)}")
    return CheckResult("Stem presence", Severity.PASS,
                       f"all {len(present)} stems active")


def check_duration(
    master: np.ndarray,
    expected_seconds: float | None = None,
    sr: int = SAMPLE_RATE,
) -> CheckResult:
    """Track length sanity check."""
    length = master.shape[0] if master.ndim == 2 else len(master)
    actual_s = length / sr

    if actual_s < 30:
        return CheckResult("Duration", Severity.FAIL,
                           f"{actual_s:.0f}s — suspiciously short")
    if expected_seconds is not None:
        diff = abs(actual_s - expected_seconds)
        if diff > 10:
            return CheckResult("Duration", Severity.WARN,
                               f"{actual_s:.0f}s (expected ~{expected_seconds:.0f}s)")
    return CheckResult("Duration", Severity.PASS,
                       f"{actual_s:.0f}s ({actual_s/60:.1f} min)")


def check_clipping_events(master: np.ndarray, sr: int = SAMPLE_RATE) -> CheckResult:
    """Count consecutive-sample clipping (samples at ±1.0)."""
    if master.ndim == 2:
        mono = np.max(np.abs(master), axis=1)
    else:
        mono = np.abs(master)

    clipped = mono >= 0.999
    # Count runs of clipped samples
    if not np.any(clipped):
        return CheckResult("Clipping events", Severity.PASS, "none detected")

    diffs = np.diff(clipped.astype(int))
    starts = np.where(diffs == 1)[0]
    n_events = len(starts)
    total_clipped = int(np.sum(clipped))
    dur_ms = total_clipped / sr * 1000

    if dur_ms > 10:
        return CheckResult("Clipping events", Severity.FAIL,
                           f"{n_events} events, {dur_ms:.1f}ms total")
    if n_events > 0:
        return CheckResult("Clipping events", Severity.WARN,
                           f"{n_events} events, {dur_ms:.1f}ms total (minor)")
    return CheckResult("Clipping events", Severity.PASS, "none detected")


# ========================================================================= #
#  Main runner
# ========================================================================= #

def run_quality_check(
    master: np.ndarray,
    stems: dict[str, np.ndarray] | None = None,
    instrumental: np.ndarray | None = None,
    expected_duration: float | None = None,
    sr: int = SAMPLE_RATE,
    print_report: bool = True,
) -> QualityReport:
    """Run all quality checks and return a :class:`QualityReport`.

    Parameters
    ----------
    master : np.ndarray
        The final stereo (N, 2) or mono master audio.
    stems : dict, optional
        Raw per-instrument stems (before mixing) for stem-level checks.
    instrumental : np.ndarray, optional
        The instrumental-only master, used for precise vocal-isolation checks.
    expected_duration : float, optional
        Expected track length in seconds for duration validation.
    sr : int
        Sample rate.
    print_report : bool
        If True, prints a formatted report to stdout.
    """
    report = QualityReport()

    # Master-level checks
    report.add(check_master_peak(master))
    report.add(check_clipping_events(master, sr))
    report.add(check_dynamic_range(master, sr))
    report.add(check_stereo_balance(master))
    report.add(check_frequency_balance(master, sr))
    report.add(check_silence_gaps(master, sr))
    report.add(check_duration(master, expected_duration, sr))

    # Stem-level checks
    if stems is not None:
        report.add(check_stem_presence(stems))
        report.add(check_vocal_audibility(stems, master, instrumental, sr))

    if print_report:
        report.print_report()

    return report


# ========================================================================= #
#  Standalone CLI — analyse exported files
# ========================================================================= #

def _load_wav(path: str | Path) -> np.ndarray:
    """Load a WAV file as float64 numpy."""
    from pydub import AudioSegment

    seg = AudioSegment.from_wav(str(path))
    samples = np.array(seg.get_array_of_samples(), dtype=np.float64) / 32768.0
    if seg.channels == 2:
        samples = samples.reshape(-1, 2)
    return samples


def analyse_from_files(
    master_path: str | Path,
    stems_dir: str | Path | None = None,
    instrumental_path: str | Path | None = None,
) -> QualityReport:
    """Run the quality check on exported files.

    Parameters
    ----------
    master_path : path
        Path to the final master WAV file.
    stems_dir : path, optional
        Directory containing ``stem_*.wav`` files.
    instrumental_path : path, optional
        Path to the instrumental WAV for vocal-isolation comparison.
    """
    master = _load_wav(master_path)

    instrumental = _load_wav(instrumental_path) if instrumental_path else None

    stems = None
    if stems_dir is not None:
        stems_dir = Path(stems_dir)
        stems = {}
        for p in sorted(stems_dir.glob("stem_*.wav")):
            name = p.stem.replace("stem_", "")
            seg_data = _load_wav(p)
            if seg_data.ndim == 2:
                seg_data = seg_data.mean(axis=1)
            stems[name] = seg_data

    return run_quality_check(
        master=master,
        stems=stems,
        instrumental=instrumental,
        print_report=True,
    )


def main() -> None:
    """CLI entry point: ``python -m mood_machine.quality <master.wav> [--stems DIR] [--instrumental FILE]``."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Mood Machine — post-hoc quality check for generated tracks"
    )
    parser.add_argument("master", help="Path to the master WAV file")
    parser.add_argument("--stems", default=None,
                        help="Path to the stems directory (stem_*.wav)")
    parser.add_argument("--instrumental", default=None,
                        help="Path to the instrumental WAV file")
    args = parser.parse_args()

    # Auto-detect stems/instrumental from naming convention
    master = Path(args.master)
    stems_dir = args.stems
    instrumental = args.instrumental

    if stems_dir is None:
        candidate = master.with_name(master.stem + "_stems")
        if candidate.is_dir():
            stems_dir = str(candidate)

    if instrumental is None:
        candidate = master.with_name(master.stem + "_instrumental.wav")
        if candidate.exists():
            instrumental = str(candidate)

    report = analyse_from_files(master, stems_dir, instrumental)

    raise SystemExit(0 if report.passed else 1)


if __name__ == "__main__":
    main()
