"""
Parameter mapper — translate analysis divergences into config suggestions.

Takes a :class:`ComparisonReport` and the current :class:`MoodConfig`,
then produces a list of :class:`ParameterSuggestion` objects that describe
what to change and why.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mood_machine.analysis.comparator import ComparisonReport, MatchLevel, MetricComparison
from mood_machine.config import MoodConfig


@dataclass
class ParameterSuggestion:
    """A suggested config change based on analysis."""

    config_key: str  # dotted key, e.g. "levels.kick"
    current_value: Any
    suggested_value: Any
    reason: str  # human-readable explanation
    confidence: str  # "high", "medium", "low"
    source_metric: str  # which analysis metric drove this

    def __str__(self) -> str:
        conf = {"high": "+++", "medium": "++", "low": "+"}
        return (
            f"  {conf.get(self.confidence, '+')}  "
            f"{self.config_key}: {self.current_value} -> {self.suggested_value}  "
            f"({self.reason})"
        )


# ========================================================================= #
#  Mapping rules
# ========================================================================= #


def _find_metric(report: ComparisonReport, name_substring: str) -> MetricComparison | None:
    """Find a metric comparison by display-name substring."""
    for m in report.metrics:
        if name_substring.lower() in m.name.lower():
            return m
    return None


def _map_bpm(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map BPM divergence."""
    m = _find_metric(report, "BPM")
    if m is None or m.severity in (MatchLevel.MATCH, MatchLevel.CLOSE):
        return []

    current = config.get("bpm", 78)
    suggested = round(m.reference_value)

    return [
        ParameterSuggestion(
            config_key="bpm",
            current_value=current,
            suggested_value=suggested,
            reason=f"Reference is {m.reference_value:.0f} BPM, generated is {m.generated_value:.0f}",
            confidence="high",
            source_metric="bpm",
        )
    ]


def _map_frequency_balance(
    report: ComparisonReport, config: MoodConfig
) -> list[ParameterSuggestion]:
    """Map frequency balance divergences to level and tone adjustments."""
    suggestions: list[ParameterSuggestion] = []

    # Sub-bass (20-80 Hz) -> kick and bass levels
    sub = _find_metric(report, "Sub (20-80Hz)")
    if sub and sub.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = sub.delta  # positive = generated has MORE sub than reference

        if delta < -3:
            # We need MORE sub -> raise kick and/or bass
            current_kick = config.get("levels.kick", 0)
            boost = min(abs(delta) * 0.5, 4.0)
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.kick",
                    current_value=current_kick,
                    suggested_value=round(current_kick + boost, 1),
                    reason=f"Reference has {abs(delta):.1f}dB more sub-bass",
                    confidence="high",
                    source_metric="energy_sub",
                )
            )
            current_bass = config.get("levels.bass", -1)
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.bass",
                    current_value=current_bass,
                    suggested_value=round(current_bass + boost * 0.6, 1),
                    reason=f"Reference has {abs(delta):.1f}dB more sub-bass",
                    confidence="medium",
                    source_metric="energy_sub",
                )
            )
        elif delta > 3:
            # We have TOO MUCH sub -> lower kick/bass
            current_kick = config.get("levels.kick", 0)
            cut = min(delta * 0.4, 3.0)
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.kick",
                    current_value=current_kick,
                    suggested_value=round(current_kick - cut, 1),
                    reason=f"Generated has {delta:.1f}dB more sub-bass than reference",
                    confidence="high",
                    source_metric="energy_sub",
                )
            )

    # Bass (80-250 Hz) -> bass level
    bass = _find_metric(report, "Bass (80-250Hz)")
    if bass and bass.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = bass.delta
        current_bass = config.get("levels.bass", -1)
        adj = -delta * 0.4  # reduce if we have too much, boost if too little
        suggestions.append(
            ParameterSuggestion(
                config_key="levels.bass",
                current_value=current_bass,
                suggested_value=round(current_bass + adj, 1),
                reason=f"Bass band off by {delta:+.1f}dB",
                confidence="medium",
                source_metric="energy_low",
            )
        )

    # Presence (2-6kHz) -> hi-hat level and drum tone
    presence = _find_metric(report, "Presence (2-6kHz)")
    if presence and presence.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = presence.delta
        if delta > 3:
            # Too much presence -> lower hi-hat, consider darker tone
            current_hh = config.get("levels.hihat", -6)
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.hihat",
                    current_value=current_hh,
                    suggested_value=round(current_hh - min(delta * 0.5, 4), 1),
                    reason=f"Generated has {delta:.1f}dB more presence than reference",
                    confidence="high",
                    source_metric="energy_high_mid",
                )
            )
        elif delta < -3:
            # Not enough presence -> raise hi-hat
            current_hh = config.get("levels.hihat", -6)
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.hihat",
                    current_value=current_hh,
                    suggested_value=round(current_hh + min(abs(delta) * 0.4, 3), 1),
                    reason=f"Reference has {abs(delta):.1f}dB more presence",
                    confidence="medium",
                    source_metric="energy_high_mid",
                )
            )

    # High (6-16kHz) -> drum tone brightness
    high = _find_metric(report, "Brilliance (6-16kHz)")
    if high and high.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = high.delta
        current_tone = config.get("synth.drum_tone", "dark")
        if delta > 4:
            # Too bright -> suggest darker tone
            if current_tone != "dark":
                suggestions.append(
                    ParameterSuggestion(
                        config_key="synth.drum_tone",
                        current_value=current_tone,
                        suggested_value="dark",
                        reason=f"Generated is {delta:.1f}dB brighter than reference in high band",
                        confidence="medium",
                        source_metric="energy_high",
                    )
                )
        elif delta < -4 and current_tone != "crisp":
            suggestions.append(
                ParameterSuggestion(
                    config_key="synth.drum_tone",
                    current_value=current_tone,
                    suggested_value="crisp",
                    reason=f"Reference has {abs(delta):.1f}dB more high-frequency energy",
                    confidence="low",
                    source_metric="energy_high",
                )
            )

    return suggestions


def _map_spectral(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map spectral centroid divergence to pad cutoff."""
    suggestions: list[ParameterSuggestion] = []

    centroid = _find_metric(report, "Spectral centroid")
    if centroid and centroid.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = centroid.delta  # positive = generated is brighter
        current_cutoff = config.get("synth.pad_filter_cutoff", 1500)

        if delta > 200:
            # Too bright -> lower pad cutoff
            new_cutoff = max(800, int(current_cutoff - delta * 0.4))
            suggestions.append(
                ParameterSuggestion(
                    config_key="synth.pad_filter_cutoff",
                    current_value=current_cutoff,
                    suggested_value=new_cutoff,
                    reason=f"Spectral centroid is {delta:.0f}Hz higher than reference (too bright)",
                    confidence="medium",
                    source_metric="spectral_centroid_mean",
                )
            )
        elif delta < -200:
            # Too dark -> raise pad cutoff
            new_cutoff = min(3000, int(current_cutoff - delta * 0.3))
            suggestions.append(
                ParameterSuggestion(
                    config_key="synth.pad_filter_cutoff",
                    current_value=current_cutoff,
                    suggested_value=new_cutoff,
                    reason=f"Spectral centroid is {abs(delta):.0f}Hz lower than reference (too dark)",
                    confidence="medium",
                    source_metric="spectral_centroid_mean",
                )
            )

    return suggestions


def _map_dynamics(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map dynamics divergences to velocity variation and compression."""
    suggestions: list[ParameterSuggestion] = []

    dr = _find_metric(report, "Dynamic range")
    if dr and dr.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = dr.delta  # positive = generated is more dynamic
        current_vel = config.get("drums.velocity_variation", 0.22)

        if delta < -3:
            # Generated is too compressed / flat -> increase variation
            new_vel = min(0.45, current_vel + abs(delta) * 0.02)
            suggestions.append(
                ParameterSuggestion(
                    config_key="drums.velocity_variation",
                    current_value=current_vel,
                    suggested_value=round(new_vel, 2),
                    reason=f"Reference has {abs(delta):.1f}dB more dynamic range",
                    confidence="medium",
                    source_metric="dynamic_range_db",
                )
            )
        elif delta > 3:
            new_vel = max(0.05, current_vel - delta * 0.015)
            suggestions.append(
                ParameterSuggestion(
                    config_key="drums.velocity_variation",
                    current_value=current_vel,
                    suggested_value=round(new_vel, 2),
                    reason=f"Generated has {delta:.1f}dB more dynamic range than reference",
                    confidence="medium",
                    source_metric="dynamic_range_db",
                )
            )

    return suggestions


def _map_stereo(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map stereo width divergence."""
    suggestions: list[ParameterSuggestion] = []

    width = _find_metric(report, "Stereo width")
    if width and width.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = width.delta
        # We can't easily map this to a single config param since stereo width
        # comes from the mixer's stereo_widen amount, but it's hardcoded at 0.6.
        # Still worth reporting.
        if delta < -0.1:
            suggestions.append(
                ParameterSuggestion(
                    config_key="mixer.stereo_widen_amount",
                    current_value=0.6,
                    suggested_value=round(min(1.0, 0.6 + abs(delta) * 1.5), 2),
                    reason=f"Reference is wider by {abs(delta):.2f} (mid/side ratio)",
                    confidence="low",
                    source_metric="stereo_width_mean",
                )
            )
        elif delta > 0.1:
            suggestions.append(
                ParameterSuggestion(
                    config_key="mixer.stereo_widen_amount",
                    current_value=0.6,
                    suggested_value=round(max(0.0, 0.6 - delta * 1.5), 2),
                    reason=f"Generated is wider by {delta:.2f} (mid/side ratio)",
                    confidence="low",
                    source_metric="stereo_width_mean",
                )
            )

    return suggestions


def _map_rhythm(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map drum density to pattern style and hi-hat density."""
    suggestions: list[ParameterSuggestion] = []

    density = _find_metric(report, "Drum density")
    if density and density.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = density.delta  # positive = generated has more events
        current_style = config.get("drums.pattern_style", "sparse")
        current_hh = config.get("drums.hihat_density", 0.5)

        if delta > 5:
            # Too many hits -> simplify
            if current_style != "sparse":
                suggestions.append(
                    ParameterSuggestion(
                        config_key="drums.pattern_style",
                        current_value=current_style,
                        suggested_value="sparse",
                        reason=f"Generated has {delta:.0f} more events/bar than reference",
                        confidence="medium",
                        source_metric="drum_density",
                    )
                )
            if current_hh > 0.3:
                suggestions.append(
                    ParameterSuggestion(
                        config_key="drums.hihat_density",
                        current_value=current_hh,
                        suggested_value=round(max(0.1, current_hh - 0.2), 2),
                        reason=f"Generated has {delta:.0f} more events/bar than reference",
                        confidence="medium",
                        source_metric="drum_density",
                    )
                )
        elif delta < -5:
            # Too few hits -> make busier
            if current_style != "full":
                suggestions.append(
                    ParameterSuggestion(
                        config_key="drums.pattern_style",
                        current_value=current_style,
                        suggested_value="standard",
                        reason=f"Reference has {abs(delta):.0f} more events/bar",
                        confidence="medium",
                        source_metric="drum_density",
                    )
                )

    # Transient sharpness -> drum tone
    sharp = _find_metric(report, "Transient sharpness")
    if sharp and sharp.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = sharp.delta
        current_tone = config.get("synth.drum_tone", "dark")

        if delta > 2 and current_tone != "dark":
            suggestions.append(
                ParameterSuggestion(
                    config_key="synth.drum_tone",
                    current_value=current_tone,
                    suggested_value="dark",
                    reason="Generated transients are sharper than reference",
                    confidence="low",
                    source_metric="transient_sharpness",
                )
            )
        elif delta < -2 and current_tone != "crisp":
            suggestions.append(
                ParameterSuggestion(
                    config_key="synth.drum_tone",
                    current_value=current_tone,
                    suggested_value="crisp",
                    reason="Reference has sharper transients",
                    confidence="low",
                    source_metric="transient_sharpness",
                )
            )

    return suggestions


def _map_pad_level(report: ComparisonReport, config: MoodConfig) -> list[ParameterSuggestion]:
    """Map mid-frequency energy to pad level."""
    suggestions: list[ParameterSuggestion] = []

    mid = _find_metric(report, "Mid (500-2kHz)")
    if mid and mid.severity in (MatchLevel.DIVERGENT, MatchLevel.FAR):
        delta = mid.delta
        current_pads = config.get("levels.pads", -14)

        if abs(delta) > 3:
            adj = -delta * 0.3
            suggestions.append(
                ParameterSuggestion(
                    config_key="levels.pads",
                    current_value=current_pads,
                    suggested_value=round(current_pads + adj, 1),
                    reason=f"Mid-band energy off by {delta:+.1f}dB (pads dominate this band)",
                    confidence="low",
                    source_metric="energy_mid",
                )
            )

    return suggestions


# ========================================================================= #
#  Public API
# ========================================================================= #


def suggest_parameters(
    comparison: ComparisonReport,
    config: MoodConfig,
) -> list[ParameterSuggestion]:
    """Generate parameter suggestions from a comparison report.

    Parameters
    ----------
    comparison : ComparisonReport
        The result of comparing a reference and generated track.
    config : MoodConfig
        The current configuration to base suggestions on.

    Returns
    -------
    list[ParameterSuggestion]
        Actionable suggestions sorted by confidence (high first).
    """
    suggestions: list[ParameterSuggestion] = []

    suggestions.extend(_map_bpm(comparison, config))
    suggestions.extend(_map_frequency_balance(comparison, config))
    suggestions.extend(_map_spectral(comparison, config))
    suggestions.extend(_map_dynamics(comparison, config))
    suggestions.extend(_map_stereo(comparison, config))
    suggestions.extend(_map_rhythm(comparison, config))
    suggestions.extend(_map_pad_level(comparison, config))

    # Deduplicate by config_key (keep higher-confidence one)
    seen: dict[str, ParameterSuggestion] = {}
    conf_order = {"high": 0, "medium": 1, "low": 2}
    for s in suggestions:
        if s.config_key not in seen or conf_order.get(s.confidence, 3) < conf_order.get(
            seen[s.config_key].confidence, 3
        ):
            seen[s.config_key] = s

    # Sort by confidence
    result = sorted(seen.values(), key=lambda s: conf_order.get(s.confidence, 3))
    return result
