"""
Atmospheric pad / chord synthesiser.

Detuned-oscillator "super-saw"-style pads with slow envelopes, filtered for warmth.
"""

from __future__ import annotations

import numpy as np

from .core import (
    SAMPLE_RATE,
    adsr,
    lowpass,
    midi_to_freq,
    noise_gaussian,
    normalize,
)


class PadSynthesizer:
    """Rich, evolving pad tones suitable for trip-hop atmospherics."""

    def __init__(
        self,
        sr: int = SAMPLE_RATE,
        detune_cents: float = 7.0,
        voices: int = 5,
        filter_cutoff: float = 1500.0,
        attack: float = 1.0,
        release: float = 2.0,
    ) -> None:
        self.sr = sr
        self.detune_cents = detune_cents
        self.voices = voices
        self.filter_cutoff = filter_cutoff
        self.attack = attack
        self.release = release

    # --------------------------------------------------------------------- #
    # Single chord
    # --------------------------------------------------------------------- #

    def chord(
        self,
        midi_notes: list[int],
        duration: float,
        velocity: float = 0.7,
    ) -> np.ndarray:
        """Synthesise a sustained pad chord.

        *midi_notes*: list of MIDI note numbers forming the chord.
        *duration*: total duration in seconds (including attack + release).
        """
        n = int(self.sr * duration)
        out = np.zeros(n, dtype=np.float64)

        for note in midi_notes:
            base_freq = midi_to_freq(note)
            # Multiple detuned voices per note
            detune_spread = np.linspace(-self.detune_cents, self.detune_cents, self.voices)
            for cents in detune_spread:
                freq = base_freq * (2.0 ** (cents / 1200.0))
                t = np.arange(n) / self.sr
                # Rich harmonic stack: fundamental through 5th partial
                # pushes energy into the 500Hz-2kHz mid-range band
                phase = np.random.uniform(0, 2 * np.pi)
                voice = (
                    np.sin(2 * np.pi * freq * t + phase) * 0.50  # fundamental
                    + np.sin(2 * np.pi * freq * 2 * t + phase * 1.3) * 0.18  # 2nd harmonic
                    + np.sin(2 * np.pi * freq * 3 * t + phase * 0.7) * 0.10  # 3rd harmonic
                    + np.sin(2 * np.pi * freq * 4 * t + phase * 1.1) * 0.06  # 4th harmonic
                    + np.sin(2 * np.pi * freq * 5 * t + phase * 0.5) * 0.03  # 5th harmonic
                )
                out += voice

        # Octave-doubled layer: adds body in the 500Hz-1kHz mid region
        # (base notes at octave 3 are ~130-250Hz, doubling puts them at 260-500Hz
        # and their harmonics land squarely in the mid band)
        octave_up = np.zeros(n, dtype=np.float64)
        for note in midi_notes:
            freq_up = midi_to_freq(note + 12)  # one octave higher
            t = np.arange(n) / self.sr
            phase = np.random.uniform(0, 2 * np.pi)
            octave_up += (
                np.sin(2 * np.pi * freq_up * t + phase) * 0.25
                + np.sin(2 * np.pi * freq_up * 2 * t + phase * 0.8) * 0.08
            )
        out += octave_up

        # Normalise before envelope so envelope shapes the dynamics
        n_voices_total = len(midi_notes) * self.voices + len(midi_notes)  # main + octave layer
        out = out / n_voices_total * 2.0

        # Slow LFO on filter cutoff for movement
        lfo_rate = np.random.uniform(0.06, 0.15)  # Hz
        lfo_depth = self.filter_cutoff * 0.25
        t_full = np.arange(n) / self.sr
        cutoff_mod = self.filter_cutoff + lfo_depth * np.sin(2 * np.pi * lfo_rate * t_full)

        # Apply time-varying filter (approximate: use average cutoff)
        avg_cutoff = float(np.mean(cutoff_mod))
        out = lowpass(out, avg_cutoff, self.sr, order=3)

        # ADSR envelope
        env = adsr(
            n,
            attack=self.attack,
            decay=0.3,
            sustain=0.75,
            release=self.release,
            sr=self.sr,
        )
        out *= env * velocity

        # Subtle noise layer for "air"
        air = noise_gaussian(duration, self.sr)[:n]
        air = lowpass(air, 1200, self.sr, order=2) * 0.02
        out += air

        return normalize(out, peak=0.85)

    # --------------------------------------------------------------------- #
    # Render a chord progression over multiple bars
    # --------------------------------------------------------------------- #

    def render_progression(
        self,
        progression: list[dict],
        bpm: float,
        loops: int = 1,
    ) -> np.ndarray:
        """Render a chord progression that loops *loops* times.

        *progression*: list of dicts with keys:
            ``midi_notes``: list[int]
            ``bars``: int - how many bars the chord sustains.
        """
        spb = 4 * 60.0 / bpm  # seconds per bar
        total_samples = 0

        # Pre-calculate total length
        single_loop_bars = sum(ch["bars"] for ch in progression)
        total_bars = single_loop_bars * loops
        total_samples = int(total_bars * spb * self.sr)

        out = np.zeros(total_samples, dtype=np.float64)
        pos = 0

        for _ in range(loops):
            for ch in progression:
                dur = ch["bars"] * spb
                n_samples = int(dur * self.sr)
                chord_audio = self.chord(ch["midi_notes"], dur)
                end = min(pos + len(chord_audio), total_samples)
                out[pos:end] += chord_audio[: end - pos]
                pos += n_samples

        return out
