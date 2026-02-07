"""
Bass synthesiser — from deep sub-bass to warm and gritty.
"""

from __future__ import annotations

import numpy as np

from .core import (
    SAMPLE_RATE,
    adsr,
    lowpass,
    midi_to_freq,
    normalize,
    saw,
    sine,
    triangle,
)


class BassSynthesizer:
    """Render bass notes and full bass-line patterns."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        character: str = "warm",
    ) -> None:
        self.sr = sr
        self.character = character  # warm | deep | distorted

    # --------------------------------------------------------------------- #
    # Single note
    # --------------------------------------------------------------------- #

    def note(
        self,
        freq: float,
        duration: float,
        velocity: float = 1.0,
    ) -> np.ndarray:
        """Synthesise one bass note.

        *freq*: fundamental in Hz.
        *duration*: seconds.
        *velocity*: 0-1.
        """
        n = int(self.sr * duration)

        if self.character == "deep":
            # Pure sub-bass
            osc = sine(freq, duration, self.sr)
            osc += sine(freq * 2, duration, self.sr) * 0.1
            osc = lowpass(osc, 150, self.sr, order=3)
        elif self.character == "distorted":
            # Saw + soft-clip saturation
            osc = saw(freq, duration, self.sr) * 0.6
            osc += sine(freq, duration, self.sr) * 0.5
            osc = lowpass(osc, 800, self.sr, order=3)
            # Soft clip
            osc = np.tanh(osc * 2.5)
        else:
            # Warm: sine + triangle harmonics
            osc = sine(freq, duration, self.sr) * 0.7
            osc += triangle(freq, duration, self.sr) * 0.3
            osc += sine(freq * 2, duration, self.sr) * 0.15
            osc = lowpass(osc, 600, self.sr, order=3)

        # Envelope: quick attack, medium sustain, smooth release
        env = adsr(
            n, attack=0.008, decay=0.06, sustain=0.8, release=min(0.08, duration * 0.3), sr=self.sr
        )
        osc = osc[:n] * env * velocity

        return normalize(osc, peak=0.95)

    def note_from_midi(
        self,
        midi_note: int,
        duration: float,
        velocity: float = 1.0,
    ) -> np.ndarray:
        return self.note(midi_to_freq(midi_note), duration, velocity)

    # --------------------------------------------------------------------- #
    # Render a pattern over several bars
    # --------------------------------------------------------------------- #

    def render_pattern(
        self,
        pattern: list[dict],
        bpm: float,
        bars: int = 1,
    ) -> np.ndarray:
        """Render a looped bass pattern over *bars* bars.

        *pattern*: list of dicts, each with keys
            ``step`` (0-based 16th-note index within a bar),
            ``midi`` (MIDI note number),
            ``duration_steps`` (length in 16th-notes),
            ``velocity`` (0-1, optional).

        Returns a mono numpy array covering *bars* bars.
        """
        step_dur = 60.0 / bpm / 4  # duration of one 16th note
        bar_samples = int(self.sr * 4 * 60.0 / bpm)
        total_samples = bar_samples * bars
        out = np.zeros(total_samples)

        for bar_idx in range(bars):
            bar_offset = bar_idx * bar_samples
            for evt in pattern:
                step = evt["step"]
                midi_note = evt["midi"]
                dur_steps = evt.get("duration_steps", 4)
                vel = evt.get("velocity", 0.85)

                # Add slight humanisation
                time_jitter = np.random.uniform(-0.003, 0.003)
                vel_jitter = np.random.uniform(-0.05, 0.05)
                vel = np.clip(vel + vel_jitter, 0.1, 1.0)

                onset = bar_offset + int((step * step_dur + time_jitter) * self.sr)
                note_dur = dur_steps * step_dur

                note_audio = self.note(midi_to_freq(midi_note), note_dur, vel)
                end = min(onset + len(note_audio), total_samples)
                src_len = end - onset
                if src_len > 0 and onset >= 0:
                    out[onset:end] += note_audio[:src_len]

        # Soft-clip to avoid inter-note clipping
        out = np.tanh(out)
        return out
