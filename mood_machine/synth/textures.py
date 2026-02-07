"""
Textural layers — vinyl crackle, tape hiss, ambient washes.

These add the dusty, lo-fi patina that defines the trip-hop aesthetic.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .core import SAMPLE_RATE, lowpass, highpass, noise_gaussian, normalize


class TextureGenerator:
    """Generate atmospheric texture layers."""

    def __init__(self, sr: int = SAMPLE_RATE) -> None:
        self.sr = sr

    # --------------------------------------------------------------------- #
    # Vinyl crackle
    # --------------------------------------------------------------------- #

    def vinyl_crackle(
        self,
        duration: float,
        density: float = 0.12,
    ) -> np.ndarray:
        """Simulate vinyl surface noise — pops, crackle, low rumble.

        *density*: overall intensity 0-1.
        """
        n = int(self.sr * duration)

        # --- constant surface noise ---
        surface = noise_gaussian(duration, self.sr)[:n]
        surface = lowpass(surface, 3500, self.sr, order=2)
        surface *= 0.03 * density

        # --- random pops (~15-30 per second) ---
        pop_rate = int(22 * density * duration)
        pop_positions = np.random.randint(0, n, pop_rate)
        pops = np.zeros(n)
        for pos in pop_positions:
            # Each pop is a short impulse with random amplitude
            amp = np.random.uniform(0.15, 0.6)
            pop_len = np.random.randint(int(0.0005 * self.sr), int(0.003 * self.sr))
            pop_end = min(pos + pop_len, n)
            actual_len = pop_end - pos
            pops[pos:pop_end] += amp * np.exp(-np.arange(actual_len) / self.sr * 800)

        pops = lowpass(pops, 5000, self.sr, order=2) * density

        # --- occasional louder clicks (~1-3 per second) ---
        click_rate = max(1, int(2 * density * duration))
        click_positions = np.random.randint(0, n, click_rate)
        clicks = np.zeros(n)
        for pos in click_positions:
            amp = np.random.uniform(0.3, 0.9)
            clicks[pos] = amp
        clicks = lowpass(clicks, 4000, self.sr, order=1) * density * 0.5

        # --- low rumble (turntable motor) ---
        t = np.arange(n) / self.sr
        rumble_freq = np.random.uniform(28, 38)
        rumble = np.sin(2 * np.pi * rumble_freq * t) * 0.01 * density

        crackle = surface + pops + clicks + rumble
        return crackle

    # --------------------------------------------------------------------- #
    # Tape hiss
    # --------------------------------------------------------------------- #

    def tape_hiss(
        self,
        duration: float,
        level: float = 0.04,
    ) -> np.ndarray:
        """High-frequency tape hiss."""
        n = int(self.sr * duration)
        hiss = noise_gaussian(duration, self.sr)[:n]

        # Shape: mostly above 4 kHz
        hiss = highpass(hiss, 4000, self.sr, order=3)
        # Roll off extreme highs
        hiss = lowpass(hiss, 14000, self.sr, order=2)

        # Gentle amplitude modulation for realism
        t = np.arange(n) / self.sr
        mod = 1.0 + 0.1 * np.sin(2 * np.pi * 0.3 * t)
        hiss *= mod

        return hiss * level

    # --------------------------------------------------------------------- #
    # Ambient wash
    # --------------------------------------------------------------------- #

    def ambient_wash(
        self,
        duration: float,
        level: float = 0.08,
    ) -> np.ndarray:
        """Slow-evolving filtered noise — like a distant city at night."""
        n = int(self.sr * duration)
        raw = noise_gaussian(duration, self.sr)[:n]

        # Very heavy low-pass for a muffled, distant feel
        washed = lowpass(raw, 600, self.sr, order=4)

        # Slow amplitude envelope — fade in over several seconds
        t = np.arange(n) / self.sr
        env = 1.0 - np.exp(-t / 3.0)
        # Gentle breathing modulation
        breath = 1.0 + 0.2 * np.sin(2 * np.pi * 0.08 * t)
        washed *= env * breath

        return normalize(washed, peak=level)

    # --------------------------------------------------------------------- #
    # Combined texture layer
    # --------------------------------------------------------------------- #

    def full_texture(
        self,
        duration: float,
        crackle_level: float = 0.12,
        hiss_level: float = 0.04,
        ambient_level: float = 0.08,
    ) -> np.ndarray:
        """Generate a combined texture layer with all components."""
        crackle = self.vinyl_crackle(duration, density=crackle_level)
        hiss = self.tape_hiss(duration, level=hiss_level)
        ambient = self.ambient_wash(duration, level=ambient_level)

        # All same length
        n = min(len(crackle), len(hiss), len(ambient))
        return crackle[:n] + hiss[:n] + ambient[:n]
