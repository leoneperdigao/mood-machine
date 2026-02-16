"""
Comparison engine — side-by-side comparison of two :class:`TrackProfile` objects.

Produces a :class:`ComparisonReport` with per-metric severities and
an overall weighted similarity score.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from mood_machine.analysis.analyzer import TrackProfile

# ========================================================================= #
#  Data model
# ========================================================================= #


class MatchLevel(Enum):
    """How well a metric matches between reference and generated."""

    MATCH = "match"
    CLOSE = "close"
    DIVERGENT = "divergent"
    FAR = "far"

    def __str__(self) -> str:
        icons = {"match": "=", "close": "~", "divergent": "!", "far": "!!"}
        return icons[self.value]


@dataclass
class MetricComparison:
    """Single metric comparison result."""

    name: str
    category: str  # tempo, frequency, spectral, dynamics, stereo, rhythm, timbre
    reference_value: float
    generated_value: float
    delta: float  # generated - reference
    delta_percent: float  # percentage difference
    severity: MatchLevel
    unit: str = ""

    def __str__(self) -> str:
        sev = str(self.severity).rjust(2)
        name = self.name.ljust(22)
        ref = f"{self.reference_value:>8.1f}"
        gen = f"{self.generated_value:>8.1f}"
        d = f"{self.delta:>+8.1f}"
        return f"  {sev} {name} {ref}  {gen}  {d} {self.unit}"


@dataclass
class ComparisonReport:
    """Full comparison between a reference and generated track."""

    reference_path: str = ""
    generated_path: str = ""
    metrics: list[MetricComparison] = field(default_factory=list)
    overall_similarity: float = 0.0

    def get_worst_divergences(self, n: int = 5) -> list[MetricComparison]:
        """Return the *n* metrics with the worst divergence."""
        severity_order = {
            MatchLevel.FAR: 0,
            MatchLevel.DIVERGENT: 1,
            MatchLevel.CLOSE: 2,
            MatchLevel.MATCH: 3,
        }
        ranked = sorted(self.metrics, key=lambda m: (severity_order[m.severity], -abs(m.delta)))
        return ranked[:n]

    def get_by_category(self, category: str) -> list[MetricComparison]:
        """Filter metrics by category."""
        return [m for m in self.metrics if m.category == category]


# ========================================================================= #
#  Severity thresholds
# ========================================================================= #

# Thresholds: (close_threshold, divergent_threshold)
# Values within *close* are acceptable; beyond *divergent* is a problem.
_THRESHOLDS: dict[str, tuple[float, float]] = {
    "bpm": (3.0, 10.0),
    "energy_sub": (3.0, 6.0),  # dB
    "energy_low": (3.0, 6.0),
    "energy_low_mid": (3.0, 6.0),
    "energy_mid": (3.0, 6.0),
    "energy_high_mid": (3.0, 6.0),
    "energy_high": (4.0, 8.0),  # high band is more variable
    "spectral_centroid_mean": (200.0, 500.0),  # Hz
    "spectral_rolloff_mean": (500.0, 1500.0),  # Hz
    "spectral_bandwidth_mean": (200.0, 600.0),  # Hz
    "spectral_flatness_mean": (0.05, 0.15),
    "rms_mean_db": (3.0, 6.0),  # dB
    "dynamic_range_db": (3.0, 8.0),  # dB
    "crest_factor_db": (3.0, 6.0),  # dB
    "stereo_width_mean": (0.08, 0.20),
    "drum_density": (3.0, 8.0),  # events/bar
    "transient_sharpness": (1.5, 4.0),
    "onset_rate": (1.0, 3.0),  # onsets/sec
}

# Weights for overall similarity score.
# Higher = more important for subjective similarity.
_WEIGHTS: dict[str, float] = {
    "bpm": 0.10,
    "energy_sub": 0.12,
    "energy_low": 0.10,
    "energy_low_mid": 0.06,
    "energy_mid": 0.08,
    "energy_high_mid": 0.06,
    "energy_high": 0.05,
    "spectral_centroid_mean": 0.08,
    "spectral_rolloff_mean": 0.03,
    "spectral_bandwidth_mean": 0.02,
    "spectral_flatness_mean": 0.02,
    "rms_mean_db": 0.05,
    "dynamic_range_db": 0.06,
    "crest_factor_db": 0.04,
    "stereo_width_mean": 0.04,
    "drum_density": 0.05,
    "transient_sharpness": 0.02,
    "onset_rate": 0.02,
}


# ========================================================================= #
#  Comparison logic
# ========================================================================= #


def _classify_severity(metric_name: str, delta: float) -> MatchLevel:
    """Classify the severity of a delta using metric-specific thresholds."""
    thresholds = _THRESHOLDS.get(metric_name, (3.0, 6.0))
    close_t, divergent_t = thresholds
    abs_delta = abs(delta)

    if abs_delta <= close_t * 0.3:
        return MatchLevel.MATCH
    if abs_delta <= close_t:
        return MatchLevel.CLOSE
    if abs_delta <= divergent_t:
        return MatchLevel.DIVERGENT
    return MatchLevel.FAR


def _metric_similarity(metric_name: str, delta: float) -> float:
    """Convert a delta to a 0-1 similarity score for this metric."""
    thresholds = _THRESHOLDS.get(metric_name, (3.0, 6.0))
    _, divergent_t = thresholds
    if divergent_t <= 0:
        return 1.0
    # Linear decay from 1.0 (at delta=0) to 0.0 (at delta=2*divergent)
    score = max(0.0, 1.0 - abs(delta) / (2.0 * divergent_t))
    return score


_CATEGORIES: dict[str, str] = {
    "bpm": "tempo",
    "onset_rate": "rhythm",
    "energy_sub": "frequency",
    "energy_low": "frequency",
    "energy_low_mid": "frequency",
    "energy_mid": "frequency",
    "energy_high_mid": "frequency",
    "energy_high": "frequency",
    "spectral_centroid_mean": "spectral",
    "spectral_rolloff_mean": "spectral",
    "spectral_bandwidth_mean": "spectral",
    "spectral_flatness_mean": "spectral",
    "rms_mean_db": "dynamics",
    "rms_std_db": "dynamics",
    "dynamic_range_db": "dynamics",
    "crest_factor_db": "dynamics",
    "stereo_width_mean": "stereo",
    "lr_balance_db": "stereo",
    "drum_density": "rhythm",
    "transient_sharpness": "rhythm",
}

_UNITS: dict[str, str] = {
    "bpm": "BPM",
    "energy_sub": "dB",
    "energy_low": "dB",
    "energy_low_mid": "dB",
    "energy_mid": "dB",
    "energy_high_mid": "dB",
    "energy_high": "dB",
    "spectral_centroid_mean": "Hz",
    "spectral_rolloff_mean": "Hz",
    "spectral_bandwidth_mean": "Hz",
    "rms_mean_db": "dB",
    "rms_std_db": "dB",
    "dynamic_range_db": "dB",
    "crest_factor_db": "dB",
    "stereo_width_mean": "",
    "lr_balance_db": "dB",
    "drum_density": "/bar",
    "transient_sharpness": "",
    "onset_rate": "/sec",
}


# Metrics to compare (must be float fields on TrackProfile)
_COMPARE_METRICS = [
    "bpm",
    "onset_rate",
    "energy_sub",
    "energy_low",
    "energy_low_mid",
    "energy_mid",
    "energy_high_mid",
    "energy_high",
    "spectral_centroid_mean",
    "spectral_rolloff_mean",
    "spectral_bandwidth_mean",
    "spectral_flatness_mean",
    "rms_mean_db",
    "dynamic_range_db",
    "crest_factor_db",
    "stereo_width_mean",
    "lr_balance_db",
    "drum_density",
    "transient_sharpness",
]

# Human-readable names for metrics
_DISPLAY_NAMES: dict[str, str] = {
    "bpm": "BPM",
    "onset_rate": "Onset rate",
    "energy_sub": "Sub (20-80Hz)",
    "energy_low": "Bass (80-250Hz)",
    "energy_low_mid": "Low-mid (250-500Hz)",
    "energy_mid": "Mid (500-2kHz)",
    "energy_high_mid": "Presence (2-6kHz)",
    "energy_high": "Brilliance (6-16kHz)",
    "spectral_centroid_mean": "Spectral centroid",
    "spectral_rolloff_mean": "Spectral rolloff",
    "spectral_bandwidth_mean": "Spectral bandwidth",
    "spectral_flatness_mean": "Spectral flatness",
    "rms_mean_db": "RMS loudness",
    "dynamic_range_db": "Dynamic range",
    "crest_factor_db": "Crest factor",
    "stereo_width_mean": "Stereo width",
    "lr_balance_db": "L/R balance",
    "drum_density": "Drum density",
    "transient_sharpness": "Transient sharpness",
}


def compare_profiles(
    reference: TrackProfile,
    generated: TrackProfile,
) -> ComparisonReport:
    """Compare two track profiles and produce a detailed report.

    Parameters
    ----------
    reference : TrackProfile
        The reference (target) track's analysis.
    generated : TrackProfile
        The generated track's analysis.

    Returns
    -------
    ComparisonReport
        Detailed per-metric comparison with severities and overall score.
    """
    comparisons: list[MetricComparison] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for metric in _COMPARE_METRICS:
        ref_val = getattr(reference, metric, 0.0)
        gen_val = getattr(generated, metric, 0.0)

        if isinstance(ref_val, (list, tuple)):
            continue  # skip list fields

        delta = gen_val - ref_val
        ref_abs = abs(ref_val) if ref_val != 0 else 1.0
        delta_pct = (delta / ref_abs) * 100.0 if ref_abs > 1e-10 else 0.0

        severity = _classify_severity(metric, delta)
        display_name = _DISPLAY_NAMES.get(metric, metric)
        category = _CATEGORIES.get(metric, "other")
        unit = _UNITS.get(metric, "")

        comparisons.append(
            MetricComparison(
                name=display_name,
                category=category,
                reference_value=ref_val,
                generated_value=gen_val,
                delta=delta,
                delta_percent=delta_pct,
                severity=severity,
                unit=unit,
            )
        )

        # Accumulate weighted similarity
        weight = _WEIGHTS.get(metric, 0.01)
        sim = _metric_similarity(metric, delta)
        weighted_sum += sim * weight
        total_weight += weight

    overall = weighted_sum / total_weight if total_weight > 0 else 0.0

    return ComparisonReport(
        reference_path=reference.filepath,
        generated_path=generated.filepath,
        metrics=comparisons,
        overall_similarity=overall,
    )
