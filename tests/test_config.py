"""Tests for mood_machine.config — YAML loading, defaults, MoodConfig."""

import pytest

from mood_machine.config import MoodConfig, build_config, load_mood


class TestMoodConfig:
    @pytest.fixture()
    def cfg(self):
        return MoodConfig(
            {"mood": "melancholic", "bpm": 75, "key": "Am", "levels": {"kick": 0, "vocals": 2}}
        )

    def test_properties(self, cfg):
        assert cfg.mood == "melancholic"
        assert cfg.bpm == 75
        assert cfg.key == "Am"

    def test_dotted_get(self, cfg):
        assert cfg.get("levels.kick") == 0
        assert cfg.get("levels.vocals") == 2

    def test_dotted_get_missing(self, cfg):
        assert cfg.get("levels.nonexistent", -99) == -99

    def test_contains(self, cfg):
        assert "mood" in cfg
        assert "nonexistent" not in cfg

    def test_raw(self, cfg):
        assert isinstance(cfg.raw, dict)


class TestLoadMood:
    @pytest.mark.parametrize("mood", ["melancholic", "paranoid", "ethereal"])
    def test_load_existing_moods(self, mood):
        data = load_mood(mood)
        assert data["mood"] == mood
        assert "bpm" in data

    def test_load_unknown_mood_raises(self):
        with pytest.raises(FileNotFoundError):
            load_mood("nonexistent_mood_xyz")


class TestBuildConfig:
    def test_defaults(self):
        cfg = build_config()
        assert isinstance(cfg, MoodConfig)
        assert cfg.bpm > 0
        assert cfg.mood in ("melancholic", "paranoid", "ethereal")

    def test_override_bpm(self):
        cfg = build_config(bpm=120)
        assert cfg.bpm == 120

    def test_override_mood(self):
        cfg = build_config(mood="paranoid")
        assert cfg.mood == "paranoid"
        assert cfg.bpm == 85  # from paranoid.yaml

    def test_seed_preserved(self):
        cfg = build_config(seed=42)
        assert cfg.get("seed") == 42

    def test_seconds_per_bar(self):
        cfg = build_config(bpm=120)
        # At 120 BPM, 4 beats = 2 seconds
        assert cfg.seconds_per_bar == pytest.approx(2.0)


def test_lyrics_style_default_and_override():
    cfg = build_config(mood="melancholic")
    assert cfg.get("lyrics_style", "abstract") == "abstract"

    cfg2 = build_config(mood="melancholic", extra_overrides={"lyrics_style": "watts"})
    assert cfg2.get("lyrics_style") == "watts"


def test_watts_mood_loads_and_bundles():
    cfg = build_config(mood="watts")
    assert cfg.get("lyrics_style") == "watts"
    assert cfg.get("voice") == "watts"
    assert cfg.get("vocals.tts_voice") == "en-GB-ThomasNeural"
