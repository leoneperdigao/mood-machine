"""
Synthesised drum sounds — no samples required.

Hip-hop / lo-fi influenced:  warm, round kicks with analog-modeled
pitch sweep; snares with adjustable noise/tone balance and longer
tails; hi-hats with natural variation between hits.

Each method returns a **mono float64 numpy array**.  Kick and snare are
normalised to [-1, 1]; hi-hat and clap stay at natural (quiet) levels
so they blend as texture rather than competing with the main sounds.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .core import SAMPLE_RATE, highpass, lowpass, noise_gaussian, normalize


class DrumSynthesizer:
    """Create individual drum hits via additive / subtractive synthesis."""

    def __init__(self, sr: int = SAMPLE_RATE, tone: str = "dark") -> None:
        self.sr = sr
        self.tone = tone  # dark | crisp | lo-fi

    # --------------------------------------------------------------------- #
    # Kick
    # --------------------------------------------------------------------- #

    def kick(
        self,
        duration: float = 0.50,
        pitch: float = 42.0,
        punch: float = 0.35,
    ) -> np.ndarray:
        """Deep, sub-heavy kick — the foundation of the beat.

        *pitch*: fundamental in Hz (38-55 typical for hip-hop — low).
        *punch*: 0-1, amount of high-frequency click transient.
        """
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # -- Body: sine with slow pitch sweep for round, deep feel --
        start_freq = pitch * 2.5  # ~105 Hz start for 42 Hz pitch
        freq_env = (start_freq - pitch) * np.exp(-t * 18) + pitch
        phase = 2 * np.pi * np.cumsum(freq_env) / self.sr
        body = np.sin(phase) * np.exp(-t * 4.5)

        # -- Minimal click transient (less is more for hip-hop) --
        click_dur = int(0.004 * self.sr)
        click_t = np.arange(click_dur) / self.sr
        click = np.sin(2 * np.pi * 2500 * click_t) * np.exp(-click_t * 400)
        click = click * punch * 0.25
        click = np.pad(click, (0, max(0, n - len(click))))[:n]

        # -- Strong sub layer (this is what gives the bass weight) --
        sub = np.sin(2 * np.pi * pitch * t) * np.exp(-t * 5) * 0.9

        # -- Slight second harmonic for warmth --
        harmonic = np.sin(2 * np.pi * pitch * 2 * t) * np.exp(-t * 12) * 0.2

        kick = body + click + sub + harmonic

        # Tone shaping
        if self.tone == "dark":
            kick = lowpass(kick, 120, self.sr, order=2)
            kick += (body + sub) * 0.4  # bring back sub after filter
        elif self.tone == "lo-fi":
            kick = lowpass(kick, 150, self.sr, order=1)
            kick = np.tanh(kick * 1.3) / np.tanh(1.3)

        return normalize(kick)

    # --------------------------------------------------------------------- #
    # Snare
    # --------------------------------------------------------------------- #

    def snare(
        self,
        duration: float = 0.32,
        tone_freq: float = 185.0,
        noise_amount: float = 0.75,
    ) -> np.ndarray:
        """Snare with tonal body + noise burst.

        Longer tail and warmer noise band for hip-hop feel.
        *noise_amount*: balance between tone (0) and noise (1).
        """
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # -- Tonal component (two partials, longer decay for body) --
        tone = np.sin(2 * np.pi * tone_freq * t) * np.exp(-t * 20)
        # Second partial slightly detuned for width
        tone += np.sin(2 * np.pi * tone_freq * 1.55 * t) * np.exp(-t * 28) * 0.35

        # -- Noise component --
        nz = noise_gaussian(duration, self.sr)[:n]
        if self.tone == "dark":
            # Wider band-pass for more body (1-5.5kHz)
            sos = butter(
                3,
                [1000 / (self.sr / 2), 5500 / (self.sr / 2)],
                btype="band",
                output="sos",
            )
            nz = sosfilt(sos, nz)
        elif self.tone == "crisp":
            nz = highpass(nz, 2500, self.sr, order=3)
        else:  # lo-fi
            nz = lowpass(nz, 4500, self.sr, order=2)

        # Longer noise decay for hip-hop snare tail
        nz *= np.exp(-t * 10)

        snare = tone * (1 - noise_amount) + nz * noise_amount

        return normalize(snare)

    # --------------------------------------------------------------------- #
    # Hi-hat (closed)
    # --------------------------------------------------------------------- #

    def hihat_closed(self, duration: float = 0.035) -> np.ndarray:
        """Ultra-short noise tick at natural (quiet) amplitude.

        NOT normalised — the sound stays quiet on its own so it
        blends as texture rather than standing out as an instrument.
        Peak is around 0.15-0.25, which disappears into the mix
        at any reasonable level setting.
        """
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        # Short noise impulse with very fast decay
        nz = noise_gaussian(duration, self.sr)[:n]
        hat = nz * np.exp(-t * 200) * 0.18  # quiet — texture, not a note

        # Gentle bandpass so it doesn't rumble or hiss
        lo = 2000 / (self.sr / 2)
        hi = min(5000, self.sr / 2 - 100) / (self.sr / 2)
        sos = butter(1, [lo, hi], btype="band", output="sos")
        hat = sosfilt(sos, hat)

        if self.tone == "dark":
            hat = lowpass(hat, 4000, self.sr, order=1)
        elif self.tone == "lo-fi":
            hat = lowpass(hat, 3000, self.sr, order=1)

        # NO normalize — stays at natural quiet level
        return hat

    # --------------------------------------------------------------------- #
    # Hi-hat (open)
    # --------------------------------------------------------------------- #

    def hihat_open(self, duration: float = 0.28) -> np.ndarray:
        """Longer, ringy open hat."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        base_freqs = [3200, 4750, 6100, 7500]
        metal = np.zeros(n)
        for f in base_freqs:
            f_jitter = f * (1 + np.random.uniform(-0.03, 0.03))
            if f_jitter < self.sr / 2:
                metal += np.sin(2 * np.pi * f_jitter * t + np.random.uniform(0, 2 * np.pi))

        nz = noise_gaussian(duration, self.sr)[:n]
        nz = highpass(nz, 4500, self.sr, order=2)

        hat = (metal * 0.3 + nz * 0.7) * np.exp(-t * 6)

        return normalize(hat)

    # --------------------------------------------------------------------- #
    # Clap
    # --------------------------------------------------------------------- #

    def clap(self, duration: float = 0.22) -> np.ndarray:
        """Layered noise bursts — subtle accent, not a feature sound."""
        n = int(self.sr * duration)
        t = np.arange(n) / self.sr

        clap = np.zeros(n)
        for offset_ms in [0, 6, 12, 20, 28]:
            start = int(offset_ms * self.sr / 1000)
            burst_len = int(0.012 * self.sr)
            if start + burst_len > n:
                break
            burst = noise_gaussian(burst_len / self.sr, self.sr)
            burst *= np.exp(-np.arange(burst_len) / self.sr * 100)
            clap[start : start + burst_len] += burst * np.random.uniform(0.2, 0.4)

        # Short tail
        tail = noise_gaussian(duration, self.sr)[:n]
        sos = butter(
            2,
            [800 / (self.sr / 2), 3500 / (self.sr / 2)],
            btype="band",
            output="sos",
        )
        tail = sosfilt(sos, tail) * np.exp(-t * 15) * 0.25
        clap += tail

        # Normalize to moderate level — sits below kick and snare
        peak = np.max(np.abs(clap))
        if peak > 0:
            clap = clap / peak * 0.5
        return clap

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
