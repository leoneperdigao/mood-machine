"""Tests for the release packaging module."""

from __future__ import annotations

import json
import zipfile

from mood_machine.release import build_metadata, package_release, write_metadata

# ── Helpers ────────────────────────────────────────────────────────────────


def _fake_pipeline_result(tmp_path) -> dict:
    """Create a minimal pipeline result dict with real files on disk."""
    out = tmp_path / "output"
    out.mkdir()

    # Fake master WAV (just write some bytes)
    wav = out / "track.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 100)

    mp3 = out / "track.mp3"
    mp3.write_bytes(b"\xff\xfb" + b"\x00" * 100)

    inst = out / "track_instrumental.wav"
    inst.write_bytes(b"RIFF" + b"\x00" * 100)

    lyrics = out / "track_lyrics.txt"
    lyrics.write_text("Title: Test\n\nVerse 1\nLine one\n")

    stems_dir = out / "track_stems"
    stems_dir.mkdir()
    for name in ("kick", "bass", "pads"):
        (stems_dir / f"stem_{name}.wav").write_bytes(b"RIFF" + b"\x00" * 50)

    return {
        "title": "Test Track",
        "config": {
            "mood": "melancholic",
            "bpm": 78,
            "key": "Am",
            "vocal_engine": "silent",
            "seed": 42,
        },
        "duration_seconds": 180.5,
        "quality": {"passed": True, "pass": 9, "warn": 0, "fail": 0},
        "output_path": str(wav),
        "mp3_path": str(mp3),
        "instrumental_path": str(inst),
        "lyrics_path": str(lyrics),
        "stem_paths": [str(stems_dir / f"stem_{n}.wav") for n in ("kick", "bass", "pads")],
    }


# ── build_metadata ────────────────────────────────────────────────────────


class TestBuildMetadata:
    def test_has_required_keys(self):
        result = {
            "title": "Hello World",
            "config": {"mood": "paranoid", "bpm": 85, "key": "Am"},
            "duration_seconds": 120.0,
        }
        meta = build_metadata(result)
        assert meta["title"] == "Hello World"
        assert meta["mood"] == "paranoid"
        assert meta["bpm"] == 85
        assert meta["generator"] == "mood-machine"
        assert "created_at" in meta

    def test_schema_version(self):
        meta = build_metadata({"title": "X", "config": {}})
        assert meta["schema_version"] == 1

    def test_file_catalogue(self):
        result = {
            "title": "X",
            "config": {},
            "output_path": "/tmp/my_track.wav",
            "stem_paths": ["/tmp/stems/stem_kick.wav", "/tmp/stems/stem_bass.wav"],
        }
        meta = build_metadata(result)
        assert meta["files"]["output_path"] == "my_track.wav"
        assert len(meta["files"]["stem_paths"]) == 2


# ── write_metadata ────────────────────────────────────────────────────────


class TestWriteMetadata:
    def test_writes_valid_json(self, tmp_path):
        meta = {"title": "Test", "bpm": 90}
        path = write_metadata(meta, tmp_path / "meta.json")
        assert path.exists()
        loaded = json.loads(path.read_text())
        assert loaded["title"] == "Test"
        assert loaded["bpm"] == 90


# ── package_release ───────────────────────────────────────────────────────


class TestPackageRelease:
    def test_creates_zip(self, tmp_path):
        result = _fake_pipeline_result(tmp_path)
        out_dir = tmp_path / "release"
        bundle = package_release(result, output_dir=out_dir)

        assert bundle["zip_path"].exists()
        assert bundle["metadata_path"].exists()
        assert bundle["zip_path"].suffix == ".zip"

    def test_zip_contains_expected_files(self, tmp_path):
        result = _fake_pipeline_result(tmp_path)
        out_dir = tmp_path / "release"
        bundle = package_release(result, output_dir=out_dir)

        with zipfile.ZipFile(bundle["zip_path"]) as zf:
            names = zf.namelist()
            # Should contain the master, mp3, instrumental, lyrics, metadata, stems
            assert any("track.wav" in n for n in names)
            assert any("track.mp3" in n for n in names)
            assert any("lyrics" in n for n in names)
            assert any("metadata" in n for n in names)
            # Stems should be in a stems/ subdirectory
            assert any(n.startswith("stems/") for n in names)

    def test_metadata_json_valid(self, tmp_path):
        result = _fake_pipeline_result(tmp_path)
        out_dir = tmp_path / "release"
        bundle = package_release(result, output_dir=out_dir)

        meta = json.loads(bundle["metadata_path"].read_text())
        assert meta["title"] == "Test Track"
        assert meta["mood"] == "melancholic"
        assert meta["bpm"] == 78
        assert meta["quality"]["passed"] is True
