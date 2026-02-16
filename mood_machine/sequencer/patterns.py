"""
Drum patterns, bass lines and chord progressions for various moods.

All patterns use a **16-step** grid per bar (i.e. 16th-note resolution).
Velocities are 0.0 - 1.0.

Hip-hop / Mac Miller influenced patterns — laid-back, soulful, with
swing pocket and ghost notes.  Multiple variations per style allow
per-bar rotation to avoid robotic repetition.
"""

from __future__ import annotations

# ========================================================================= #
#  Chord types
# ========================================================================= #

CHORD_INTERVALS: dict[str, list[int]] = {
    "major": [0, 4, 7],
    "minor": [0, 3, 7],
    "major7": [0, 4, 7, 11],
    "minor7": [0, 3, 7, 10],
    "dom7": [0, 4, 7, 10],
    "dim": [0, 3, 6],
    "aug": [0, 4, 8],
    "sus2": [0, 2, 7],
    "sus4": [0, 5, 7],
    "add9": [0, 4, 7, 14],
    "min9": [0, 3, 7, 10, 14],
}

# Root note → MIDI number at octave 3 (for pads)
_ROOT_MIDI: dict[str, int] = {
    "C": 48,
    "C#": 49,
    "Db": 49,
    "D": 50,
    "D#": 51,
    "Eb": 51,
    "E": 52,
    "F": 53,
    "F#": 54,
    "Gb": 54,
    "G": 55,
    "G#": 56,
    "Ab": 56,
    "A": 57,
    "A#": 58,
    "Bb": 58,
    "B": 59,
}


def chord_midi_notes(root: str, chord_type: str, octave: int = 3) -> list[int]:
    """Return a list of MIDI note numbers for a chord.

    >>> chord_midi_notes("A", "minor7")
    [57, 60, 64, 67]
    """
    base = _ROOT_MIDI[root] + (octave - 3) * 12
    intervals = CHORD_INTERVALS.get(chord_type, CHORD_INTERVALS["minor"])
    return [base + i for i in intervals]


# ========================================================================= #
#  Velocity helpers
# ========================================================================= #


def _v(
    pattern: list[int],
    strong: float = 0.95,
    weak: float = 0.65,
    ghost: float = 0.30,
) -> list[float]:
    """Convert a 0/1/2/3 pattern to velocities.

    3 = strong hit, 2 = normal hit, 1 = ghost note, 0 = silence.
    """
    mapping = {0: 0.0, 1: ghost, 2: weak, 3: strong}
    return [mapping.get(x, 0.0) for x in pattern]


# ========================================================================= #
#  Drum patterns — hip-hop / boom-bap / lo-fi with multiple variations
# ========================================================================= #
#
# Grid:  1 e & a  2 e & a  3 e & a  4 e & a
# Steps: 0 1 2 3  4 5 6 7  8 9 A B  C D E F
#
# 3 = strong, 2 = normal, 1 = ghost note, 0 = silence
#
# Each style has a list of pattern variations.  The arranger rotates
# through them per bar for organic variation.

DRUM_PATTERNS: dict[str, list[dict[str, list[float]]]] = {}

# -- SPARSE (intro / minimal) --------------------------------------------- #
DRUM_PATTERNS["sparse"] = [
    {
        #        1 e & a  2 e & a  3 e & a  4 e & a
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    },
]

# -- STANDARD (verse — laid-back hip-hop pocket) --------------------------- #
# Kick on 1 with ghost kicks for bounce, snare on 3 (backbeat).
# Hi-hats on quarter notes only — sparse and understated.
# Clap is subtle (level 2) to avoid stacking too hard with snare.
DRUM_PATTERNS["standard"] = [
    {
        #        1 e & a  2 e & a  3 e & a  4 e & a
        "kick": _v([3, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 2, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 1, 0, 0, 0, 0]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: kick anticipates beat 3
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 1, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 1, 0, 0]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: syncopated kick, ghost snare
        "kick": _v([3, 0, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 0, 1]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 1, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: double kick before snare
        "kick": _v([3, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 1, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]),
        "hihat": _v([2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
]

# -- FULL (busy sections — 8th-note hats, more energy) -------------------- #
# Full sections get 8th-note hi-hats for drive, but still using
# normal velocity (2) not strong — keeps them in the background.
DRUM_PATTERNS["full"] = [
    {
        #        1 e & a  2 e & a  3 e & a  4 e & a
        "kick": _v([3, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 2, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 1, 0, 0]),
        "hihat": _v([2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: broken beat
        "kick": _v([3, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 2, 0, 0, 1]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 0]),
        "hihat": _v([2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: soulful, open hat on &s
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 1]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0]),
        "hihat": _v([2, 0, 2, 0, 2, 0, 1, 0, 2, 0, 2, 0, 2, 0, 1, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
]

# -- TRIPHOP (Headache / Vegyn-style — 16th-note hats, dense ~16 events/bar) #
# Reference analysis shows ~16 events/bar.  16th-note hi-hats give 16 hat
# events alone; combined with ghost kicks and snare ghosts this creates the
# hypnotic, sample-machine density typical of Vegyn's production.
DRUM_PATTERNS["triphop"] = [
    {
        #        1 e & a  2 e & a  3 e & a  4 e & a
        "kick": _v([3, 0, 0, 1, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 1, 3, 0, 0, 0, 0, 1, 0, 0]),
        "hihat": _v([2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: syncopated kick, consistent 16th hats
        "kick": _v([3, 0, 0, 0, 0, 1, 0, 2, 0, 0, 0, 0, 2, 0, 0, 1]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 1, 0, 0, 0, 0, 0]),
        "hihat": _v([2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1, 2, 1]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: accent shifts, ghost snare on "a" of 4
        "kick": _v([3, 0, 0, 1, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 1]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0]),
        "hihat": _v([2, 1, 2, 1, 2, 1, 1, 1, 2, 1, 2, 1, 2, 1, 1, 1]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    },
]

# -- VARIATION (bridge / breakdown — half-time, spacious) ----------------- #
DRUM_PATTERNS["variation"] = [
    {
        #        1 e & a  2 e & a  3 e & a  4 e & a
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]),
        "hihat": _v([2, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 2, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    },
    {
        # Variation: with rim ghost
        "kick": _v([3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
        "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 1, 0]),
        "hihat": _v([2, 0, 0, 1, 0, 0, 2, 0, 0, 0, 0, 1, 0, 0, 2, 0]),
        "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
    },
]


def get_drum_patterns(style: str = "standard") -> list[dict[str, list[float]]]:
    """Return the list of pattern variations for a given style.

    The arranger picks from these per bar for organic variation.
    """
    return DRUM_PATTERNS.get(style, DRUM_PATTERNS["standard"])


def get_drum_pattern_for_bar(style: str, bar_index: int, total_bars: int) -> dict[str, list[float]]:
    """Pick a specific pattern variation for a given bar.

    Uses a deterministic rotation with occasional random picks
    to stay musical but avoid exact repetition.
    """
    variations = get_drum_patterns(style)
    n = len(variations)
    if n == 1:
        return variations[0]

    # Primary pattern for most bars, variations sprinkled in
    # Every 4th bar, consider a variation
    if bar_index % 4 == 3:
        # Last bar of each 4-bar phrase: pick a variation
        idx = (bar_index // 4 + 1) % n
    elif bar_index == total_bars - 1:
        # Final bar of section: use last variation (often a fill)
        idx = n - 1
    else:
        # Main groove: stick to primary (index 0)
        idx = 0

    return variations[idx]


# ========================================================================= #
#  Bass patterns
# ========================================================================= #


def get_bass_pattern(root_midi: int, style: str = "standard") -> list[dict]:
    """Return a bass pattern (list of note events) for one bar.

    Each event: {step, midi, duration_steps, velocity}
    """
    if style == "sparse":
        return [
            {"step": 0, "midi": root_midi, "duration_steps": 6, "velocity": 0.85},
            {"step": 10, "midi": root_midi, "duration_steps": 4, "velocity": 0.70},
        ]
    elif style == "full":
        fifth = root_midi + 7
        return [
            {"step": 0, "midi": root_midi, "duration_steps": 4, "velocity": 0.90},
            {"step": 4, "midi": root_midi, "duration_steps": 2, "velocity": 0.65},
            {"step": 8, "midi": fifth, "duration_steps": 4, "velocity": 0.80},
            {"step": 12, "midi": root_midi, "duration_steps": 3, "velocity": 0.75},
        ]
    elif style == "variation":
        oct_up = root_midi + 12
        return [
            {"step": 0, "midi": root_midi, "duration_steps": 8, "velocity": 0.85},
            {"step": 10, "midi": oct_up, "duration_steps": 2, "velocity": 0.60},
            {"step": 14, "midi": root_midi, "duration_steps": 2, "velocity": 0.70},
        ]
    else:  # standard
        return [
            {"step": 0, "midi": root_midi, "duration_steps": 6, "velocity": 0.85},
            {"step": 8, "midi": root_midi, "duration_steps": 4, "velocity": 0.75},
            {"step": 14, "midi": root_midi, "duration_steps": 2, "velocity": 0.60},
        ]


# ========================================================================= #
#  Chord progressions
# ========================================================================= #


def get_chord_progression(
    progression_config: list[dict],
    pad_octave: int = 3,
) -> list[dict]:
    """Convert a config-style progression to midi note lists.

    *progression_config* example::

        [
            {"root": "A", "type": "minor7", "bars": 2},
            {"root": "F", "type": "major7", "bars": 2},
        ]

    Returns list of ``{"midi_notes": [...], "bars": int}`` dicts.
    """
    result = []
    for chord_def in progression_config:
        root = chord_def["root"]
        ctype = chord_def.get("type", "minor")
        bars = chord_def.get("bars", 2)
        midi_notes = chord_midi_notes(root, ctype, octave=pad_octave)
        result.append({"midi_notes": midi_notes, "bars": bars})
    return result
