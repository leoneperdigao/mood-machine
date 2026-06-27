"""
Configuration management for Mood Machine.

Loads YAML presets, provides sensible defaults, and merges CLI overrides.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_DIR = _PROJECT_ROOT / "config" / "moods"

# ---------------------------------------------------------------------------
# Defaults - used when a mood YAML omits a value
# ---------------------------------------------------------------------------

DEFAULTS: dict[str, Any] = {
    "mood": "melancholic",
    "lyrics_style": "abstract",  # "abstract" | "watts"
    "bpm": 78,
    "key": "Am",
    "time_signature": "4/4",
    "synth": {
        "pad_filter_cutoff": 1500,
        "pad_attack": 1.0,
        "pad_release": 2.0,
        "pad_detune_cents": 7,
        "bass_character": "warm",
        "drum_tone": "dark",
        # -- Humanisation (instrumental backing) --
        "bass_timing_offset_ms": 8.0,  # bass sits behind the beat
        "bass_detune_cents": 4.0,  # per-note tuning offset
        "bass_drift_cents": 5.0,  # slow intra-note pitch drift depth
        "bass_glide": False,  # portamento between notes
        "bass_filter_env_depth": 0.4,  # velocity-tracked cutoff movement
        "env_jitter": 0.15,  # per-note A/D/R micro-variation fraction
        "pad_lfo_method": "morph",  # "morph" | "static"
    },
    "drums": {
        "pattern_style": "sparse",
        "swing": 0.60,
        "velocity_variation": 0.20,
        "hihat_density": 0.5,
        # -- Humanisation --
        "accent_depth": 0.35,  # extra accent/ghost contrast for hi-hats
        "ghost_depth": 0.55,  # velocity floor for weak off-beats
        "timing_drift_ms": 6.0,  # correlated tempo-drift amplitude
        "micro_jitter_ms": 1.5,  # independent per-hit jitter
        "drop_prob": 0.05,  # chance of dropping a weak hit
        "ghost_add_prob": 0.04,  # chance of adding a ghost hit
        "fill_every": 8,  # phrase length in bars (for fills)
        "fill_prob": 0.5,  # chance of a fill at a phrase end
        "variant_pool": 3,  # pre-rendered one-shot variants per drum
        "bass_variation_prob": 0.10,  # chance of a bass pickup note
    },
    "vocals": {
        "tts_speed": "slow",
        "tts_voice": "en-GB-RyanNeural",  # edge-tts voice
        "tts_rate": "-8%",  # edge-tts speaking rate
        "reverb_wet": 0.40,
        "reverb_room": 0.35,  # vocal reverb room size (larger = hall)
        "delay_wet": 0.15,
        "delay_time_beats": 3,
    },
    "textures": {
        "vinyl_crackle_level": 0.12,
        "ambient_level": 0.08,
        "tape_hiss_level": 0.04,
    },
    "levels": {
        "kick": 0,
        "snare": -2,
        "hihat": -9,
        "bass": -3,
        "pads": -11,
        "vocals": 2,
        "textures": -20,
    },
    "arrangement": {
        "intro_bars": 8,
        "verse1_bars": 16,
        "break_bars": 4,
        "verse2_bars": 16,
        "bridge_bars": 8,
        "outro_bars": 8,
    },
    "progression": [
        {"root": "A", "type": "minor7", "bars": 2},
        {"root": "F", "type": "major7", "bars": 2},
        {"root": "D", "type": "minor7", "bars": 2},
        {"root": "E", "type": "dom7", "bars": 2},
    ],
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge *override* into a copy of *base*."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class MoodConfig:
    """Immutable-ish configuration container with dotted access helpers."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    # -- access helpers ------------------------------------------------------

    def get(self, dotted_key: str, default: Any = None) -> Any:
        """Retrieve a nested value using ``'section.key'`` notation."""
        parts = dotted_key.split(".")
        node: Any = self._data
        for p in parts:
            if isinstance(node, dict):
                node = node.get(p)
            else:
                return default
            if node is None:
                return default
        return node

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    @property
    def raw(self) -> dict[str, Any]:
        return self._data

    # -- convenience properties ---------------------------------------------

    @property
    def bpm(self) -> int:
        return int(self._data["bpm"])

    @property
    def key(self) -> str:
        return self._data["key"]

    @property
    def mood(self) -> str:
        return self._data["mood"]

    @property
    def seconds_per_bar(self) -> float:
        return 4 * 60.0 / self.bpm

    @property
    def seconds_per_beat(self) -> float:
        return 60.0 / self.bpm

    def __repr__(self) -> str:
        return f"MoodConfig(mood={self.mood!r}, bpm={self.bpm}, key={self.key!r})"


def load_mood(mood_name: str) -> dict[str, Any]:
    """Load a mood YAML from the config/moods directory."""
    path = _CONFIG_DIR / f"{mood_name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Mood preset not found: {path}")
    with open(path) as fh:
        return yaml.safe_load(fh)


def build_config(
    mood: str = "melancholic",
    bpm: int | None = None,
    length: int | None = None,
    seed: int | None = None,
    vocal_engine: str | None = None,
    vocal_text: str | None = None,
    output_dir: str | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> MoodConfig:
    """Build a :class:`MoodConfig` by layering defaults → mood YAML → CLI overrides."""

    # Start with defaults
    merged = copy.deepcopy(DEFAULTS)

    # Layer mood YAML
    try:
        mood_data = load_mood(mood)
        merged = _deep_merge(merged, mood_data)
    except FileNotFoundError:
        pass  # stick with defaults

    # CLI scalar overrides
    if bpm is not None:
        merged["bpm"] = bpm
    if length is not None:
        merged["track_length_seconds"] = length
    if seed is not None:
        merged["seed"] = seed
    if vocal_engine is not None:
        merged["vocal_engine"] = vocal_engine
    if vocal_text is not None:
        merged["vocal_text"] = vocal_text
    if output_dir is not None:
        merged["output_dir"] = output_dir
    else:
        merged.setdefault("output_dir", str(_PROJECT_ROOT / "output"))

    merged.setdefault("mood", mood)

    # Any freeform overrides
    if extra_overrides:
        merged = _deep_merge(merged, extra_overrides)

    # Derive track length if not explicitly set
    if "track_length_seconds" not in merged:
        arr = merged.get("arrangement", {})
        total_bars = sum(arr.get(k, 0) for k in arr if k.endswith("_bars"))
        if total_bars == 0:
            total_bars = 60  # fallback
        spb = 4 * 60.0 / merged["bpm"]
        merged["track_length_seconds"] = int(total_bars * spb)

    return MoodConfig(merged)
