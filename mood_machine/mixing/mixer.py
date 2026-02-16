"""
Mixer — takes rendered stems and produces a final stereo master.

Applies per-stem levels, panning, effects, and master processing.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mood_machine.mixing import effects
from mood_machine.synth.core import (
    SAMPLE_RATE,
    db_to_gain,
    numpy_to_pydub,
    pan_stereo,
    stereo_mix,
)

# Default stereo panning for each stem (-1 = hard left, 0 = centre, 1 = hard right)
DEFAULT_PAN: dict[str, float] = {
    "kick": 0.0,
    "snare": 0.0,
    "hihat": 0.20,  # wider panning for stereo image
    "clap": -0.10,  # slight counter-pan to hi-hat
    "bass": 0.0,
    "pads": 0.0,  # will be stereo-widened separately
    "textures": 0.0,  # will be stereo-widened separately
    "vocals": 0.0,
}

# Haas effect delay (ms) per stem — tiny L/R delay creates stereo width from mono
# Only applied to stems where it's musically appropriate
_HAAS_DELAY_MS: dict[str, float] = {
    "hihat": 2.5,  # 2.5ms → subtle stereo spread
    "clap": 1.5,  # 1.5ms → slight width
    "snare": 1.0,  # 1.0ms → very subtle
}


class Mixer:
    """Mix stems to stereo, apply effects, and export."""

    def __init__(
        self,
        stems: dict[str, np.ndarray],
        levels: dict[str, float] | None = None,
        bpm: float = 78.0,
        vocal_reverb_wet: float = 0.40,
        vocal_delay_wet: float = 0.15,
        vocal_delay_beats: int = 3,
        stereo_widen_amount: float = 0.6,
        sr: int = SAMPLE_RATE,
    ) -> None:
        self.stems = stems
        self.levels = levels or {}
        self.bpm = bpm
        self.vocal_reverb_wet = vocal_reverb_wet
        self.vocal_delay_wet = vocal_delay_wet
        self.vocal_delay_beats = vocal_delay_beats
        self.stereo_widen_amount = stereo_widen_amount
        self.sr = sr

    # ------------------------------------------------------------------ #
    #  Main mix
    # ------------------------------------------------------------------ #

    def mix(self) -> np.ndarray:
        """Mix all stems to a stereo float64 array ``(N, 2)``."""
        # Determine common length
        max_len = max(len(s) for s in self.stems.values())

        mixed_stereo_parts: list[np.ndarray] = []

        for name, mono in self.stems.items():
            if np.max(np.abs(mono)) < 1e-10:
                continue  # skip silent stems

            audio = mono.copy()

            # -- Per-stem effects --
            audio = self._apply_stem_effects(name, audio)

            # -- Level --
            level_db = self.levels.get(name, 0.0)
            if level_db is None:
                level_db = 0.0
            audio *= db_to_gain(float(level_db))

            # -- Pad to common length --
            if len(audio) < max_len:
                audio = np.pad(audio, (0, max_len - len(audio)))
            else:
                audio = audio[:max_len]

            # -- Pan to stereo --
            pan_val = DEFAULT_PAN.get(name, 0.0)
            stereo = pan_stereo(audio, pan_val)

            # -- Haas effect for drums (tiny L/R delay → stereo image) --
            haas_ms = _HAAS_DELAY_MS.get(name, 0.0)
            if haas_ms > 0:
                delay_samples = int(haas_ms * 0.001 * self.sr)
                # Delay the right channel by a few samples
                stereo[:, 1] = np.roll(stereo[:, 1], delay_samples)
                stereo[:delay_samples, 1] = 0.0  # zero the wrapped portion

            # -- Stereo widen pads & textures --
            if name in ("pads", "textures"):
                stereo = effects.stereo_widen(stereo, amount=self.stereo_widen_amount)

            mixed_stereo_parts.append(stereo)

        if not mixed_stereo_parts:
            return np.zeros((max_len, 2))

        # -- Sum all stereo parts --
        master = stereo_mix(*mixed_stereo_parts)

        # -- Master processing --
        master = self._master_chain(master)

        return master

    # ------------------------------------------------------------------ #
    #  Per-stem effects
    # ------------------------------------------------------------------ #

    def _apply_stem_effects(self, name: str, audio: np.ndarray) -> np.ndarray:
        """Apply effects specific to each stem type."""

        if name == "vocals":
            # Reverb (intimate room — keep vocals present, not washed out)
            if self.vocal_reverb_wet > 0:
                audio = effects.reverb(
                    audio,
                    wet=self.vocal_reverb_wet,
                    room_size=0.35,
                    damping=0.7,
                    sr=self.sr,
                )
            # Delay (synced to BPM — subtle)
            if self.vocal_delay_wet > 0:
                delay_time = (60.0 / self.bpm) * (self.vocal_delay_beats / 2)
                audio = effects.delay(
                    audio,
                    delay_time=delay_time,
                    feedback=0.15,
                    wet=self.vocal_delay_wet,
                    sr=self.sr,
                )
            # Normalize vocals to sit well in the mix (0.85 target peak)
            peak = np.max(np.abs(audio))
            if peak > 1e-6:
                audio = audio / peak * 0.85

        elif name == "snare":
            # Short reverb on snare for that trip-hop crack
            audio = effects.reverb(audio, wet=0.20, room_size=0.5, damping=0.6, sr=self.sr)

        elif name in ("hihat", "clap"):
            # Tiny room reverb so hats/claps sit in the mix
            # rather than sounding dry and poking out
            audio = effects.reverb(audio, wet=0.15, room_size=0.2, damping=0.8, sr=self.sr)

        elif name == "kick":
            # Gentle compression to tighten kick
            audio = effects.compress(audio, threshold_db=-10, ratio=2.5)

        elif name == "pads":
            # Light reverb for space
            audio = effects.reverb(audio, wet=0.25, room_size=0.8, damping=0.4, sr=self.sr)

        return audio

    # ------------------------------------------------------------------ #
    #  Master chain
    # ------------------------------------------------------------------ #

    def _master_chain(self, stereo: np.ndarray) -> np.ndarray:
        """Apply master bus processing."""
        # Gentle bus compression
        stereo = effects.compress(stereo, threshold_db=-12, ratio=2.5, makeup_db=1.0)

        # Subtle saturation for warmth
        stereo = effects.soft_clip(stereo, drive=1.15)

        # Low-end tightening: slight high-pass at 30 Hz
        from mood_machine.synth.core import highpass

        for ch in range(2):
            stereo[:, ch] = highpass(stereo[:, ch], 30, self.sr, order=2)

        # EQ: slight high-shelf cut for "vintage" feel
        stereo = effects.high_shelf(stereo, gain_db=-1.5, freq=10000, sr=self.sr)

        # Master stereo widening — enhances the overall stereo field
        if self.stereo_widen_amount > 0:
            stereo = effects.stereo_widen(stereo, amount=self.stereo_widen_amount * 0.3)

        # Final normalise to -1 dBFS
        peak = np.max(np.abs(stereo))
        if peak > 0:
            target = db_to_gain(-1.0)
            stereo *= target / peak

        # Fade in (very short, avoid clicks)
        stereo = effects.fade_in(stereo, duration=0.05, sr=self.sr)

        return stereo

    # ------------------------------------------------------------------ #
    #  Export helpers
    # ------------------------------------------------------------------ #

    def export_wav(self, stereo: np.ndarray, path: str | Path) -> Path:
        """Export stereo master to WAV."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        seg = numpy_to_pydub(stereo, self.sr)
        seg.export(str(path), format="wav")
        return path

    def export_mp3(self, stereo: np.ndarray, path: str | Path, bitrate: str = "192k") -> Path:
        """Export stereo master to MP3 (requires ffmpeg)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        seg = numpy_to_pydub(stereo, self.sr)
        seg.export(str(path), format="mp3", bitrate=bitrate)
        return path

    def export_stems(self, stems: dict[str, np.ndarray], directory: str | Path) -> list[Path]:
        """Export individual stems as WAV files."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        paths = []
        for name, audio in stems.items():
            if np.max(np.abs(audio)) < 1e-10:
                continue
            p = directory / f"stem_{name}.wav"
            seg = numpy_to_pydub(audio, self.sr)
            seg.export(str(p), format="wav")
            paths.append(p)
        return paths
