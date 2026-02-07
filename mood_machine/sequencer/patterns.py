"""
Drum patterns, bass lines and chord progressions for various moods.

All patterns use a **16-step** grid per bar (i.e. 16th-note resolution).
Velocities are 0.0 - 1.0.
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
#  Drum patterns — each is a dict of { instrument: list[16 velocities] }
# ========================================================================= #


def _v(pattern: list[int], strong: float = 0.95, weak: float = 0.65) -> list[float]:
    """Convert a 0/1 pattern to velocities."""
    return [strong if x == 2 else (weak if x == 1 else 0.0) for x in pattern]


# noinspection PyDictCreation
DRUM_PATTERNS: dict[str, dict[str, list[float]]] = {}

# -- SPARSE (intro / minimal sections) ----------------------------------- #
DRUM_PATTERNS["sparse"] = {
    #                  1 . . .  2 . . .  3 . . .  4 . . .
    "kick": _v([2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]),
    "snare": _v([0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
    "hihat": _v([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]),
    "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
}

# -- STANDARD (main verse) ----------------------------------------------- #
DRUM_PATTERNS["standard"] = {
    "kick": _v([2, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0]),
    "snare": _v([0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0]),
    "hihat": _v([1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]),
    "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
}

# -- FULL (busy sections) ------------------------------------------------ #
DRUM_PATTERNS["full"] = {
    "kick": _v([2, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0]),
    "snare": _v([0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 0, 0, 2, 0, 0, 1]),
    "hihat": _v([1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1]),
    "clap": _v([0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0]),
}

# -- VARIATION (bridge / breakdown) --------------------------------------- #
DRUM_PATTERNS["variation"] = {
    "kick": _v([2, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
    "snare": _v([0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]),
    "hihat": _v([1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0]),
    "clap": _v([0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0]),
}


def get_drum_patterns(style: str = "standard") -> dict[str, list[float]]:
    """Return the drum pattern dict for a given style."""
    return DRUM_PATTERNS.get(style, DRUM_PATTERNS["standard"])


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
