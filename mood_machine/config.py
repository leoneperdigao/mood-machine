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
    },
    "drums": {
        "pattern_style": "sparse",
        "swing": 0.63,
        "velocity_variation": 0.22,
        "hihat_density": 0.5,
    },
    "vocals": {
        "tts_speed": "slow",
        "reverb_wet": 0.40,
        "delay_wet": 0.15,
        "delay_time_beats": 3,
    },
    "lyrics": {
        "engine": "llm",  # "llm" (Ollama, falls back to template) | "template"
        "llm_model": "llama3.1:8b",
        "llm_temperature": 1.0,
    },
    "textures": {
        "vinyl_crackle_level": 0.12,
        "ambient_level": 0.08,
        "tape_hiss_level": 0.04,
    },
    "levels": {
        "kick": 0,
        "snare": -4,
        "hihat": -6,
        "clap": -8,
        "bass": -1,
        "pads": -14,
        "vocals": 1,
        "textures": -22,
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
