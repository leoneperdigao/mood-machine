"""
Formatted terminal output for analysis reports.

Follows the same visual style as :mod:`mood_machine.quality`.
"""

from __future__ import annotations

from mood_machine.analysis.analyzer import TrackProfile
from mood_machine.analysis.comparator import ComparisonReport, MatchLevel
from mood_machine.analysis.parameter_mapper import ParameterSuggestion

_W = 68  # report width


def _severity_icon(level: MatchLevel) -> str:
    icons = {
        MatchLevel.MATCH: "  ",
        MatchLevel.CLOSE: "~ ",
        MatchLevel.DIVERGENT: "! ",
        MatchLevel.FAR: "!!",
    }
    return icons.get(level, "  ")


# ========================================================================= #
#  Single-track analysis report
# ========================================================================= #


def print_analysis_report(profile: TrackProfile) -> None:
    """Print a formatted analysis of a single track."""
    print(f"\n{'─' * _W}")
    print(f"  TRACK ANALYSIS: {profile.filepath}")
    print(f"{'─' * _W}")

    print(
        f"  Duration       {profile.duration_seconds:.1f}s ({profile.duration_seconds / 60:.1f} min)"
    )
    print(f"  Sample rate    {profile.sample_rate} Hz")

    print(f"\n  {'TEMPO & RHYTHM':─<{_W - 2}}")
    print(f"  BPM            {profile.bpm:.1f} (confidence: {profile.bpm_confidence:.2f})")
    print(f"  Beat regularity{profile.beat_regularity:.2f}")
    print(f"  Onset rate     {profile.onset_rate:.1f} /sec")
    print(f"  Drum density   ~{profile.drum_density:.1f} events/bar")

    print(f"\n  {'FREQUENCY BALANCE (dBFS)':─<{_W - 2}}")
    print(f"  Sub   (20-80Hz)    {profile.energy_sub:>+7.1f}")
    print(f"  Bass  (80-250Hz)   {profile.energy_low:>+7.1f}")
    print(f"  LMid  (250-500Hz)  {profile.energy_low_mid:>+7.1f}")
    print(f"  Mid   (500-2kHz)   {profile.energy_mid:>+7.1f}")
    print(f"  Pres  (2-6kHz)     {profile.energy_high_mid:>+7.1f}")
    print(f"  Brill (6-16kHz)    {profile.energy_high:>+7.1f}")

    print(f"\n  {'SPECTRAL SHAPE':─<{_W - 2}}")
    print(
        f"  Centroid       {profile.spectral_centroid_mean:.0f} Hz (std: {profile.spectral_centroid_std:.0f})"
    )
    print(f"  Rolloff        {profile.spectral_rolloff_mean:.0f} Hz")
    print(f"  Bandwidth      {profile.spectral_bandwidth_mean:.0f} Hz")
    print(f"  Flatness       {profile.spectral_flatness_mean:.4f}")

    print(f"\n  {'DYNAMICS':─<{_W - 2}}")
    print(f"  RMS            {profile.rms_mean_db:+.1f} dBFS (std: {profile.rms_std_db:.1f})")
    print(f"  Peak           {profile.peak_db:+.1f} dBFS")
    print(f"  Crest factor   {profile.crest_factor_db:.1f} dB")
    print(f"  Dynamic range  {profile.dynamic_range_db:.1f} dB")

    print(f"\n  {'STEREO':─<{_W - 2}}")
    print(f"  Width          {profile.stereo_width_mean:.3f} (std: {profile.stereo_width_std:.3f})")
    print(f"  L/R balance    {profile.lr_balance_db:+.1f} dB")

    print(f"{'─' * _W}\n")


# ========================================================================= #
#  Comparison report
# ========================================================================= #


def print_comparison_report(report: ComparisonReport) -> None:
    """Print a side-by-side comparison of two tracks."""
    print(f"\n{'─' * _W}")
    print("  REFERENCE vs GENERATED")
    print(f"{'─' * _W}")
    print(f"  Reference: {report.reference_path}")
    print(f"  Generated: {report.generated_path}")
    print(f"  Overall similarity: {report.overall_similarity:.1%}")
    print(f"{'─' * _W}")

    # Group by category
    categories = ["tempo", "frequency", "spectral", "dynamics", "stereo", "rhythm"]
    category_names = {
        "tempo": "TEMPO",
        "frequency": "FREQUENCY BALANCE",
        "spectral": "SPECTRAL SHAPE",
        "dynamics": "DYNAMICS",
        "stereo": "STEREO",
        "rhythm": "RHYTHM",
    }

    header = f"  {'':2s} {'Metric':22s} {'Reference':>8s}  {'Generated':>8s}  {'Delta':>8s}"
    print(header)
    print(f"  {'─' * (_W - 4)}")

    for cat in categories:
        metrics = report.get_by_category(cat)
        if not metrics:
            continue

        print(f"  {category_names.get(cat, cat)}")
        for m in metrics:
            icon = _severity_icon(m.severity)
            name = m.name[:22].ljust(22)
            ref = f"{m.reference_value:>8.1f}"
            gen = f"{m.generated_value:>8.1f}"
            delta = f"{m.delta:>+8.1f}"
            unit = m.unit[:4] if m.unit else ""
            print(f"  {icon} {name} {ref}  {gen}  {delta} {unit}")
        print()

    # Worst divergences
    worst = report.get_worst_divergences(5)
    divergent = [m for m in worst if m.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR)]
    if divergent:
        print(f"  {'TOP ISSUES':─<{_W - 2}}")
        for m in divergent:
            direction = "higher" if m.delta > 0 else "lower"
            print(f"  !! {m.name}: generated is {abs(m.delta):.1f} {m.unit} {direction}")
        print()

    print(f"{'─' * _W}\n")


# ========================================================================= #
#  Parameter suggestions
# ========================================================================= #


def print_suggestions(suggestions: list[ParameterSuggestion]) -> None:
    """Print parameter change suggestions."""
    if not suggestions:
        print("\n  No parameter changes suggested — profiles match well.\n")
        return

    print(f"\n{'─' * _W}")
    print("  SUGGESTED PARAMETER CHANGES")
    print(f"{'─' * _W}")

    conf_labels = {"high": "HIGH", "medium": "MED ", "low": "LOW "}

    for s in suggestions:
        conf = conf_labels.get(s.confidence, "    ")
        print(f"  [{conf}]  {s.config_key}:")
        print(f"           {s.current_value} -> {s.suggested_value}")
        print(f"           {s.reason}")
        print()

    print(f"{'─' * _W}")
    n_high = sum(1 for s in suggestions if s.confidence == "high")
    n_med = sum(1 for s in suggestions if s.confidence == "medium")
    n_low = sum(1 for s in suggestions if s.confidence == "low")
    print(
        f"  {len(suggestions)} suggestions: {n_high} high, {n_med} medium, {n_low} low confidence"
    )
    print(f"{'─' * _W}\n")
