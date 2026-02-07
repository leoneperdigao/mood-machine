"""
Arranger — builds a full-length track from section definitions.

Takes synthesisers, patterns, and vocal audio and assembles them into
a complete arrangement with proper section structure.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mood_machine.sequencer.patterns import (
    get_bass_pattern,
    get_chord_progression,
    get_drum_patterns,
)
from mood_machine.synth.bass import BassSynthesizer
from mood_machine.synth.core import (
    SAMPLE_RATE,
    pad_to_length,
    place_audio,
)
from mood_machine.synth.drums import DrumSynthesizer
from mood_machine.synth.pads import PadSynthesizer
from mood_machine.synth.textures import TextureGenerator

# ========================================================================= #
#  Section definitions
# ========================================================================= #

# Each section type describes which layers are active and their style.
SECTION_DEFS: dict[str, dict[str, Any]] = {
    "intro": {
        "drums": None,
        "bass": None,
        "pads": True,
        "textures": True,
        "vocals": False,
    },
    "build": {
        "drums": "sparse",
        "bass": None,
        "pads": True,
        "textures": True,
        "vocals": False,
    },
    "verse": {
        "drums": "standard",
        "bass": "standard",
        "pads": True,
        "textures": True,
        "vocals": True,
    },
    "verse_full": {
        "drums": "full",
        "bass": "full",
        "pads": True,
        "textures": True,
        "vocals": True,
    },
    "break": {
        "drums": None,
        "bass": None,
        "pads": True,
        "textures": True,
        "vocals": False,
    },
    "bridge": {
        "drums": "variation",
        "bass": "variation",
        "pads": True,
        "textures": True,
        "vocals": False,
    },
    "outro": {
        "drums": "sparse",
        "bass": "sparse",
        "pads": True,
        "textures": True,
        "vocals": False,
        "fade_out": True,
    },
}

# Default arrangement order  →  (section_type, bars)
DEFAULT_ARRANGEMENT = [
    ("intro", 8),
    ("verse", 16),
    ("break", 4),
    ("verse_full", 16),
    ("bridge", 8),
    ("outro", 8),
]


# ========================================================================= #
#  Arranger
# ========================================================================= #


class Arranger:
    """Render a full arrangement into a dict of stems (numpy mono arrays)."""

    def __init__(
        self,
        bpm: float,
        config: Any,
        sr: int = SAMPLE_RATE,
    ) -> None:
        self.bpm = bpm
        self.config = config
        self.sr = sr
        self.spb = 4 * 60.0 / bpm  # seconds per bar

        # Instantiate synthesisers using config
        synth_cfg = config.get("synth", {}) if hasattr(config, "get") else {}
        if isinstance(synth_cfg, dict):
            pass  # it's already a dict
        else:
            synth_cfg = synth_cfg if synth_cfg else {}

        self.drums = DrumSynthesizer(
            sr=sr,
            tone=synth_cfg.get("drum_tone", "dark") if isinstance(synth_cfg, dict) else "dark",
        )
        self.bass = BassSynthesizer(
            sr=sr,
            character=synth_cfg.get("bass_character", "warm")
            if isinstance(synth_cfg, dict)
            else "warm",
        )
        self.pads = PadSynthesizer(
            sr=sr,
            detune_cents=synth_cfg.get("pad_detune_cents", 7) if isinstance(synth_cfg, dict) else 7,
            filter_cutoff=synth_cfg.get("pad_filter_cutoff", 1500)
            if isinstance(synth_cfg, dict)
            else 1500,
            attack=synth_cfg.get("pad_attack", 1.0) if isinstance(synth_cfg, dict) else 1.0,
            release=synth_cfg.get("pad_release", 2.0) if isinstance(synth_cfg, dict) else 2.0,
        )
        self.textures = TextureGenerator(sr=sr)

    # ------------------------------------------------------------------ #
    #  Build the arrangement
    # ------------------------------------------------------------------ #

    def _get_synth_config(self, key: str, default=None):
        """Safely get synth config value."""
        val = self.config.get(f"synth.{key}", default)
        if val is None:
            val = default
        return val

    def arrange(
        self,
        vocal_audio: list[np.ndarray] | None = None,
        arrangement: list[tuple[str, int]] | None = None,
        progression_config: list[dict] | None = None,
    ) -> dict[str, np.ndarray]:
        """Render the full arrangement.

        Returns a dict of stem names → mono numpy arrays, all the same length.

        Keys: 'kick', 'snare', 'hihat', 'clap', 'bass', 'pads',
              'textures', 'vocals'.
        """
        if arrangement is None:
            arrangement = self._arrangement_from_config()
        if progression_config is None:
            progression_config = self.config.get("progression", None)
            if progression_config is None:
                progression_config = [
                    {"root": "A", "type": "minor7", "bars": 2},
                    {"root": "F", "type": "major7", "bars": 2},
                    {"root": "D", "type": "minor7", "bars": 2},
                    {"root": "E", "type": "dom7", "bars": 2},
                ]

        # -- Calculate total length ----------------------------------------
        total_bars = sum(bars for _, bars in arrangement)
        total_samples = int(total_bars * self.spb * self.sr)

        # -- Prepare stems -------------------------------------------------
        stems: dict[str, np.ndarray] = {
            "kick": np.zeros(total_samples),
            "snare": np.zeros(total_samples),
            "hihat": np.zeros(total_samples),
            "clap": np.zeros(total_samples),
            "bass": np.zeros(total_samples),
            "pads": np.zeros(total_samples),
            "textures": np.zeros(total_samples),
            "vocals": np.zeros(total_samples),
        }

        # -- Pre-render pad progression for the full track -----------------
        chord_prog = get_chord_progression(progression_config, pad_octave=3)
        prog_bars = sum(c["bars"] for c in chord_prog)
        loops_needed = max(1, int(np.ceil(total_bars / prog_bars)))
        full_pads = self.pads.render_progression(chord_prog, self.bpm, loops=loops_needed)
        full_pads = pad_to_length(full_pads, total_samples)

        # -- Pre-render textures for the full track ------------------------
        tex_cfg = self.config.get("textures", {}) if hasattr(self.config, "get") else {}
        if not isinstance(tex_cfg, dict):
            tex_cfg = {}
        full_textures = self.textures.full_texture(
            duration=total_samples / self.sr,
            crackle_level=tex_cfg.get("vinyl_crackle_level", 0.12),
            hiss_level=tex_cfg.get("tape_hiss_level", 0.04),
            ambient_level=tex_cfg.get("ambient_level", 0.08),
        )
        full_textures = pad_to_length(full_textures, total_samples)

        # -- Iterate sections ----------------------------------------------
        bar_offset = 0
        vocal_idx = 0
        swing = self.config.get("drums.swing", 0.58)
        if swing is None:
            swing = 0.58
        vel_var = self.config.get("drums.velocity_variation", 0.2)
        if vel_var is None:
            vel_var = 0.2

        for section_type, section_bars in arrangement:
            sec_def = SECTION_DEFS.get(section_type, SECTION_DEFS["verse"])
            sample_offset = int(bar_offset * self.spb * self.sr)
            section_samples = int(section_bars * self.spb * self.sr)

            # -- Drums -----------------------------------------------------
            if sec_def["drums"] is not None:
                drum_pattern = get_drum_patterns(sec_def["drums"])
                drum_audio = self._render_drums(drum_pattern, section_bars, swing, vel_var)
                for inst in ["kick", "snare", "hihat", "clap"]:
                    if inst in drum_audio:
                        place_audio(stems[inst], drum_audio[inst], sample_offset)

            # -- Bass ------------------------------------------------------
            if sec_def["bass"] is not None:
                bass_audio = self._render_bass(progression_config, section_bars, sec_def["bass"])
                place_audio(stems["bass"], bass_audio, sample_offset)

            # -- Pads (copy slice from pre-rendered) -----------------------
            if sec_def["pads"]:
                end = min(sample_offset + section_samples, total_samples)
                stems["pads"][sample_offset:end] += full_pads[sample_offset:end]

            # -- Textures --------------------------------------------------
            if sec_def["textures"]:
                end = min(sample_offset + section_samples, total_samples)
                stems["textures"][sample_offset:end] += full_textures[sample_offset:end]

            # -- Vocals ----------------------------------------------------
            if sec_def["vocals"] and vocal_audio and vocal_idx < len(vocal_audio):
                vox = vocal_audio[vocal_idx]
                vocal_idx += 1
                # Place vocal starting ~1 bar into the section
                vox_offset = sample_offset + int(self.spb * self.sr)
                place_audio(stems["vocals"], vox, vox_offset)

            # -- Fade out for outro ----------------------------------------
            if sec_def.get("fade_out", False):
                fade_len = section_samples
                fade_env = np.linspace(1.0, 0.0, fade_len)
                for stem_name in stems:
                    end = min(sample_offset + fade_len, total_samples)
                    actual = end - sample_offset
                    stems[stem_name][sample_offset:end] *= fade_env[:actual]

            bar_offset += section_bars

        return stems

    # ------------------------------------------------------------------ #
    #  Internal renderers
    # ------------------------------------------------------------------ #

    def _arrangement_from_config(self) -> list[tuple[str, int]]:
        """Build arrangement from the config's ``arrangement`` block."""
        arr_cfg = self.config.get("arrangement", None)
        if arr_cfg is None or not isinstance(arr_cfg, dict):
            return list(DEFAULT_ARRANGEMENT)

        return [
            ("intro", arr_cfg.get("intro_bars", 8)),
            ("verse", arr_cfg.get("verse1_bars", 16)),
            ("break", arr_cfg.get("break_bars", 4)),
            ("verse_full", arr_cfg.get("verse2_bars", 16)),
            ("bridge", arr_cfg.get("bridge_bars", 8)),
            ("outro", arr_cfg.get("outro_bars", 8)),
        ]

    def _render_drums(
        self,
        pattern: dict[str, list[float]],
        bars: int,
        swing: float = 0.58,
        vel_var: float = 0.2,
    ) -> dict[str, np.ndarray]:
        """Render drum pattern for *bars* bars with swing and humanisation."""
        step_dur = 60.0 / self.bpm / 4  # 16th note duration
        bar_samples = int(self.spb * self.sr)
        total = bar_samples * bars

        result: dict[str, np.ndarray] = {}

        # Pre-render one-shots
        sounds = {
            "kick": self.drums.kick(),
            "snare": self.drums.snare(),
            "hihat": self.drums.hihat_closed(),
            "clap": self.drums.clap(),
        }

        for inst, velocities in pattern.items():
            if inst not in sounds:
                continue
            stem = np.zeros(total)
            one_shot = sounds[inst]

            for bar_i in range(bars):
                for step, vel in enumerate(velocities):
                    if vel < 0.01:
                        continue

                    # Apply velocity variation
                    v = vel * (1.0 + np.random.uniform(-vel_var, vel_var))
                    v = np.clip(v, 0.05, 1.0)

                    # Swing: delay odd-numbered 8th-note positions
                    # Steps 1,3,5,7,9,11,13,15 are the off-beats in 16th-note grid
                    # But typically swing applies to the "and" of each beat (steps 2,6,10,14)
                    swing_offset = 0.0
                    if step % 2 == 1:
                        swing_offset = (swing - 0.5) * step_dur * 2

                    # Timing jitter for humanisation
                    jitter = np.random.uniform(-0.004, 0.004)

                    time_s = bar_i * self.spb + step * step_dur + swing_offset + jitter
                    pos = int(time_s * self.sr)
                    if pos < 0:
                        pos = 0

                    hit = one_shot * v
                    end = min(pos + len(hit), total)
                    src_len = end - pos
                    if src_len > 0:
                        stem[pos:end] += hit[:src_len]

            result[inst] = stem

        return result

    def _render_bass(
        self,
        progression_config: list[dict],
        section_bars: int,
        style: str,
    ) -> np.ndarray:
        """Render bass line following the chord progression."""
        bar_samples = int(self.spb * self.sr)
        total = bar_samples * section_bars
        out = np.zeros(total)

        # Build per-bar root notes from progression
        prog_roots: list[int] = []
        for chord_def in progression_config:
            root_name = chord_def["root"]
            root_midi = _ROOT_MIDI_BASS.get(root_name, 33)  # bass octave = 2
            for _ in range(chord_def.get("bars", 2)):
                prog_roots.append(root_midi)

        prog_len = len(prog_roots)
        if prog_len == 0:
            return out

        for bar_i in range(section_bars):
            root = prog_roots[bar_i % prog_len]
            pattern = get_bass_pattern(root, style)
            bar_audio = self.bass.render_pattern(pattern, self.bpm, bars=1)
            offset = bar_i * bar_samples
            end = min(offset + len(bar_audio), total)
            out[offset:end] += bar_audio[: end - offset]

        return out


# Bass root notes at octave 2 for deep sub-bass
_ROOT_MIDI_BASS: dict[str, int] = {
    "C": 36,
    "C#": 37,
    "Db": 37,
    "D": 38,
    "D#": 39,
    "Eb": 39,
    "E": 40,
    "F": 41,
    "F#": 42,
    "Gb": 42,
    "G": 43,
    "G#": 44,
    "Ab": 44,
    "A": 45,
    "A#": 46,
    "Bb": 46,
    "B": 47,
}
