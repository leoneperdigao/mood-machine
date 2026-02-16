"""
Audio analysis and reference-track reverse-engineering toolkit.

Analyse any audio file (WAV / MP3) to extract a sonic fingerprint
(BPM, frequency balance, dynamics, stereo width, etc.), compare
it against a generated track, and get data-driven parameter
suggestions for closing the gap.

Public API::

    from mood_machine.analysis import analyze_track, compare_profiles, suggest_parameters

    ref = analyze_track("reference.wav")
    gen = analyze_track("generated.wav")
    report = compare_profiles(ref, gen)
    suggestions = suggest_parameters(report, current_config)
"""

from mood_machine.analysis.analyzer import TrackProfile, analyze_batch, analyze_track, load_audio
from mood_machine.analysis.comparator import ComparisonReport, MetricComparison, compare_profiles
from mood_machine.analysis.parameter_mapper import ParameterSuggestion, suggest_parameters
from mood_machine.analysis.report import (
    print_analysis_report,
    print_comparison_report,
    print_suggestions,
)

__all__ = [
    "ComparisonReport",
    "MetricComparison",
    "ParameterSuggestion",
    "TrackProfile",
    "analyze_batch",
    "analyze_track",
    "compare_profiles",
    "load_audio",
    "print_analysis_report",
    "print_comparison_report",
    "print_suggestions",
    "suggest_parameters",
]
