"""
Synthesised drum sounds — no samples required.

Each method returns a **mono float64 numpy array** (normalised to [-1, 1]).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .core import SAMPLE_RATE, normalize, exp_decay, noise_gaussian, lowpass, highpass


class DrumSynthesizer:
    """Create individual drum hits via additive / subtractive synthesis."""

    def __init__(self, sr: int = SAMPLE_RATE, tone: str = "dark") -> None:
        self.sr = sr
        self.tone = tone  # dark | crisp | lo-fi

    # --------------------------------------------------------------------- #
    # Kick
    # --------------------------------------------------------------------- #

    def kick(self, duration: float = 0.45, pitch: float = 52.0,
             punch: float = 0.8) -> np.ndarray:
        """Sub-heavy kick with pitch sweep and transient click.

        *pitch*: fundamental in Hz (40-80 typical).
        *punch*: 0-1, amount of high-frequency click.
        """
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # -- body: sine with pitch envelope (150 → *pitch* Hz) --
        start_freq = 150 + pitch
        freq_env = (start_freq - pitch) * np.exp(-t * 35) + pitch
        phase = 2 * np.pi * np.cumsum(freq_env) / self.sr
        body = np.sin(phase) * np.exp(-t * 7)

        # -- click / transient --
        click = noise_gaussian(0.008, self.sr)
        click *= np.exp(-np.arange(len(click)) / self.sr * 200)
        click = click * punch * 0.6
        click = np.pad(click, (0, max(0, n - len(click))))[:n]

        # -- sub thump --
        sub = np.sin(2 * np.pi * pitch * t) * np.exp(-t * 12) * 0.5

        kick = body + click + sub

        # Tone shaping
        if self.tone == "dark":
            kick = lowpass(kick, 120, self.sr, order=2)
            kick += body * 0.3  # bring back some body after filter
        elif self.tone == "lo-fi":
            kick = lowpass(kick, 200, self.sr, order=1)
            # Bit-crush effect
            kick = np.round(kick * 16) / 16

        return normalize(kick)

    # --------------------------------------------------------------------- #
    # Snare
    # --------------------------------------------------------------------- #

    def snare(self, duration: float = 0.28, tone_freq: float = 200.0,
              noise_amount: float = 0.7) -> np.ndarray:
        """Snare with tonal body + noise burst.

        *noise_amount*: balance between tone (0) and noise (1).
        """
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # -- tonal component --
        tone = np.sin(2 * np.pi * tone_freq * t) * np.exp(-t * 28)
        # Second partial for body
        tone += np.sin(2 * np.pi * tone_freq * 1.6 * t) * np.exp(-t * 35) * 0.4

        # -- noise component --
        nz = noise_gaussian(duration, self.sr)[:n]
        if self.tone == "dark":
            # Band-pass the noise around 2-5 kHz
            sos = butter(3, [1500 / (self.sr / 2), 6000 / (self.sr / 2)],
                         btype="band", output="sos")
            nz = sosfilt(sos, nz)
        elif self.tone == "crisp":
            nz = highpass(nz, 3000, self.sr, order=3)
        else:  # lo-fi
            nz = lowpass(nz, 4000, self.sr, order=2)

        nz *= np.exp(-t * 14)

        snare = tone * (1 - noise_amount) + nz * noise_amount

        return normalize(snare)

    # --------------------------------------------------------------------- #
    # Hi-hat (closed)
    # --------------------------------------------------------------------- #

    def hihat_closed(self, duration: float = 0.06) -> np.ndarray:
        """Short, metallic closed hi-hat."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # Metallic: sum of inharmonic square-ish partials
        freqs = [3578, 4210, 5765, 6890, 8230, 9540]
        metal = np.zeros(n)
        for f in freqs:
            if f < self.sr / 2:
                metal += np.sin(2 * np.pi * f * t + np.random.uniform(0, 2 * np.pi))

        # Noise layer
        nz = noise_gaussian(duration, self.sr)[:n]
        nz = highpass(nz, 7000, self.sr, order=3)

        hat = (metal * 0.4 + nz * 0.6) * np.exp(-t * 55)

        if self.tone == "lo-fi":
            hat = lowpass(hat, 9000, self.sr, order=2)

        return normalize(hat)

    # --------------------------------------------------------------------- #
    # Hi-hat (open)
    # --------------------------------------------------------------------- #

    def hihat_open(self, duration: float = 0.25) -> np.ndarray:
        """Longer, ringy open hat."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        freqs = [3578, 4210, 5765, 6890, 8230]
        metal = np.zeros(n)
        for f in freqs:
            if f < self.sr / 2:
                metal += np.sin(2 * np.pi * f * t + np.random.uniform(0, 2 * np.pi))

        nz = noise_gaussian(duration, self.sr)[:n]
        nz = highpass(nz, 5000, self.sr, order=3)

        hat = (metal * 0.35 + nz * 0.65) * np.exp(-t * 8)

        return normalize(hat)

    # --------------------------------------------------------------------- #
    # Clap
    # --------------------------------------------------------------------- #

    def clap(self, duration: float = 0.18) -> np.ndarray:
        """Layered noise bursts for a clap sound."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        clap = np.zeros(n)
        # 3–4 micro-bursts with tiny offsets (flam)
        for offset_ms in [0, 8, 14, 22]:
            start = int(offset_ms * self.sr / 1000)
            burst_len = int(0.012 * self.sr)
            if start + burst_len > n:
                break
            burst = noise_gaussian(burst_len / self.sr, self.sr)
            burst *= np.exp(-np.arange(burst_len) / self.sr * 100)
            clap[start: start + burst_len] += burst * 0.6

        # Tail
        tail = noise_gaussian(duration, self.sr)[:n]
        sos = butter(3, [800 / (self.sr / 2), 5000 / (self.sr / 2)],
                     btype="band", output="sos")
        tail = sosfilt(sos, tail) * np.exp(-t * 18) * 0.5
        clap += tail

        return normalize(clap)

    # --------------------------------------------------------------------- #
    # Rim-shot
    # --------------------------------------------------------------------- #

    def rimshot(self, duration: float = 0.05) -> np.ndarray:
        """Short, sharp rim click."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        tone = np.sin(2 * np.pi * 1800 * t) * np.exp(-t * 120)
        nz = noise_gaussian(duration, self.sr)[:n]
        nz = highpass(nz, 2000, self.sr, order=3) * np.exp(-t * 100)

        rim = tone * 0.5 + nz * 0.5
        return normalize(rim)
