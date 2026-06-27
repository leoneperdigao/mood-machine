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
)


class BassSynthesizer:
    """Render bass notes and full bass-line patterns."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        character: str = "warm",
        timing_offset_ms: float = 0.0,
        drift_ms: float = 0.0,
        detune_cents: float = 0.0,
        drift_cents: float = 0.0,
        env_jitter: float = 0.0,
        glide: bool = False,
        filter_env_depth: float = 0.0,
    ) -> None:
        self.sr = sr
        self.character = character  # warm | deep | distorted
        # Humanisation: lazy, behind-the-beat feel + slow per-bar tempo drift.
        self.timing_offset_ms = timing_offset_ms
        self.drift_ms = drift_ms
        # Per-note pitch/envelope micro-variation (analog imperfection).
        self.detune_cents = detune_cents  # static per-note tuning offset range
        self.drift_cents = drift_cents  # slow intra-note pitch-drift depth
        self.env_jitter = env_jitter  # A/D/R micro-variation fraction
        self.glide = glide  # portamento between consecutive notes
        self.filter_env_depth = filter_env_depth  # velocity-tracked cutoff sweep

    # --------------------------------------------------------------------- #
    # Oscillator helpers (phase-based so pitch drift carries through harmonics)
    # --------------------------------------------------------------------- #

    def _phase(self, freq: float, n: int, prev_freq: float | None = None) -> np.ndarray:
        """Instantaneous phase for a note with detune, slow drift and glide.

        Building phase by integrating a time-varying frequency means every
        harmonic derived from it (``k * phase``) drifts together - the source of
        analog warmth a fixed-frequency oscillator can't have.
        """
        t = np.arange(n) / self.sr
        # Static per-note detune (a few cents off perfect tuning).
        detune = np.random.uniform(-self.detune_cents, self.detune_cents)
        # Slow organic drift: a sub-Hz sine with a random rate/phase.
        drift_rate = np.random.uniform(0.4, 1.2)
        drift_phase = np.random.uniform(0, 2 * np.pi)
        cents = detune + self.drift_cents * np.sin(2 * np.pi * drift_rate * t + drift_phase)
        f_inst = freq * (2.0 ** (cents / 1200.0))
        # Glide: ramp from the previous note's pitch over the first ~35 ms.
        if self.glide and prev_freq and prev_freq > 0:
            g = min(n, int(0.035 * self.sr))
            if g > 1:
                ramp = np.ones(n)
                ramp[:g] = np.linspace(prev_freq / freq, 1.0, g)
                f_inst = f_inst * ramp
        return 2 * np.pi * np.cumsum(f_inst) / self.sr

    @staticmethod
    def _saw_from_phase(phase: np.ndarray, harmonics: int = 18) -> np.ndarray:
        out = np.zeros_like(phase)
        for k in range(1, harmonics + 1):
            out += ((-1) ** (k + 1)) / k * np.sin(k * phase)
        return out * (2 / np.pi)

    @staticmethod
    def _tri_from_phase(phase: np.ndarray, harmonics: int = 9) -> np.ndarray:
        out = np.zeros_like(phase)
        for k in range(harmonics):
            nh = 2 * k + 1
            out += ((-1) ** k) / (nh * nh) * np.sin(nh * phase)
        return out * (8 / (np.pi**2))

    def _filter_env(
        self, osc: np.ndarray, base_cut: float, velocity: float, depth: float
    ) -> np.ndarray:
        """Velocity-tracked filter envelope: cutoff starts brighter on the attack
        and decays to *base_cut*, so harder notes sound harder (more "pluck").

        Implemented as a two-filter morph (base vs. peak cutoff, crossfaded by an
        exponential envelope) - cheap and click-free.
        """
        if depth <= 0:
            return lowpass(osc, base_cut, self.sr, order=3)
        n = len(osc)
        peak_cut = min(base_cut * (1.0 + depth * velocity * 3.0), self.sr / 2 - 100)
        t = np.arange(n) / self.sr
        env = np.exp(-t * 14.0)  # 1 -> 0 over the note
        lo = lowpass(osc, base_cut, self.sr, order=3)
        hi = lowpass(osc, peak_cut, self.sr, order=3)
        return lo * (1.0 - env) + hi * env

    # --------------------------------------------------------------------- #
    # Single note
    # --------------------------------------------------------------------- #

    def note(
        self,
        freq: float,
        duration: float,
        velocity: float = 1.0,
        prev_freq: float | None = None,
    ) -> np.ndarray:
        """Synthesise one bass note.

        *freq*: fundamental in Hz.
        *duration*: seconds.
        *velocity*: 0-1.
        *prev_freq*: previous note's pitch, for optional glide.
        """
        n = int(self.sr * duration)
        phase = self._phase(freq, n, prev_freq)

        if self.character == "deep":
            # Pure sub-bass - keep the filter movement very subtle here.
            osc = np.sin(phase)
            osc += np.sin(2 * phase) * 0.1
            osc = self._filter_env(osc, 150, velocity, self.filter_env_depth * 0.3)
        elif self.character == "distorted":
            # Saw + soft-clip saturation
            osc = self._saw_from_phase(phase) * 0.6
            osc += np.sin(phase) * 0.5
            osc = self._filter_env(osc, 800, velocity, self.filter_env_depth)
            # Soft clip
            osc = np.tanh(osc * 2.5)
        else:
            # Warm: sine + triangle harmonics, with a slightly detuned octave
            # for analog beating.
            osc = np.sin(phase) * 0.7
            osc += self._tri_from_phase(phase) * 0.3
            octave_detune = np.random.uniform(-self.detune_cents, self.detune_cents) / 1200.0
            osc += np.sin(2 * phase * (2.0**octave_detune)) * 0.15
            osc = self._filter_env(osc, 600, velocity, self.filter_env_depth)

        # Envelope: quick attack, medium sustain, smooth release - with a touch
        # of per-note micro-variation so no two notes articulate identically.
        j = self.env_jitter
        a_mul = 1.0 + np.random.normal(0.0, j)
        d_mul = 1.0 + np.random.normal(0.0, j)
        r_mul = 1.0 + np.random.normal(0.0, j)
        attack = float(np.clip(0.008 * a_mul, 0.002, 0.05))
        decay = float(np.clip(0.06 * d_mul, 0.02, 0.2))
        release = float(np.clip(min(0.08, duration * 0.3) * r_mul, 0.01, 0.2))
        env = adsr(n, attack=attack, decay=decay, sustain=0.8, release=release, sr=self.sr)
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

        offset_s = self.timing_offset_ms / 1000.0  # static behind-the-beat lag
        prev_freq: float | None = None

        for bar_idx in range(bars):
            bar_offset = bar_idx * bar_samples
            # Slow per-bar drift so the bass breathes with the groove.
            bar_drift = float(
                np.clip(
                    np.random.normal(0.0, self.drift_ms / 1000.0 * 0.5),
                    -self.drift_ms / 1000.0,
                    self.drift_ms / 1000.0,
                )
            )
            for evt in pattern:
                step = evt["step"]
                midi_note = evt["midi"]
                dur_steps = evt.get("duration_steps", 4)
                vel = evt.get("velocity", 0.85)

                # Add slight humanisation
                time_jitter = np.random.normal(0.0, 0.0015)
                vel_jitter = np.random.uniform(-0.05, 0.05)
                vel = np.clip(vel + vel_jitter, 0.1, 1.0)

                onset = bar_offset + int(
                    (step * step_dur + offset_s + bar_drift + time_jitter) * self.sr
                )
                note_dur = dur_steps * step_dur

                freq = midi_to_freq(midi_note)
                note_audio = self.note(freq, note_dur, vel, prev_freq=prev_freq)
                prev_freq = freq
                end = min(onset + len(note_audio), total_samples)
                src_len = end - onset
                if src_len > 0 and onset >= 0:
                    out[onset:end] += note_audio[:src_len]

        # Soft-clip to avoid inter-note clipping
        out = np.tanh(out)
        return out
