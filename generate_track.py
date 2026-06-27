#!/usr/bin/env python3
"""
Mood Machine — Generate trip-hop / downtempo tracks from the command line.

Examples
--------
    # Basic usage (defaults: melancholic, 78 BPM, ~3 min)
    python generate_track.py

    # Customise everything
    python generate_track.py --mood paranoid --bpm 85 --length 120 --seed 42

    # Instrumental only (no vocals)
    python generate_track.py --vocal-engine silent

    # Use your own text for the spoken-word vocals
    python generate_track.py --text "This is my own poem. Line two."

    # Specify output directory
    python generate_track.py --output ./my_tracks
"""

from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="generate_track.py",
        description="Mood Machine — trip-hop / downtempo music generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    p.add_argument(
        "--mood",
        "-m",
        default="melancholic",
        choices=["melancholic", "paranoid", "ethereal", "watts"],
        help="Mood preset (default: melancholic)",
    )
    p.add_argument(
        "--lyrics",
        default=None,
        choices=["abstract", "watts"],
        help="Lyric style (default: from mood config, usually abstract)",
    )
    p.add_argument(
        "--bpm",
        "-b",
        type=int,
        default=None,
        help="Tempo in BPM (default: from mood preset, typically 70-90)",
    )
    p.add_argument(
        "--length",
        "-l",
        type=int,
        default=None,
        help="Target track length in seconds (default: calculated from arrangement)",
    )
    p.add_argument(
        "--seed",
        "-s",
        type=int,
        default=None,
        help="Random seed for reproducible output",
    )
    p.add_argument(
        "--vocal-engine",
        "-v",
        default="edge-tts",
        choices=["edge-tts", "piper", "gtts", "pyttsx3", "silent"],
        help="TTS engine for vocals (default: edge-tts)",
    )
    p.add_argument(
        "--voice",
        default=None,
        choices=["headache", "spectral", "broken_radio", "clean", "watts"],
        help="Vocal processing preset (default: from mood config)",
    )
    p.add_argument(
        "--text",
        "-t",
        default=None,
        help="Custom text for vocals (overrides generated lyrics)",
    )
    p.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output directory (default: ./output)",
    )
    p.add_argument(
        "--release",
        "-r",
        action="store_true",
        default=False,
        help="Package a release-ready ZIP bundle with metadata",
    )

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    # Lazy imports so --help is instant
    from mood_machine.config import build_config
    from mood_machine.pipeline import MoodMachinePipeline

    extra = {}
    if args.release:
        extra["release"] = True
    if args.voice:
        extra["voice"] = args.voice
    if args.lyrics:
        extra["lyrics_style"] = args.lyrics

    config = build_config(
        mood=args.mood,
        bpm=args.bpm,
        length=args.length,
        seed=args.seed,
        vocal_engine=args.vocal_engine,
        vocal_text=args.text,
        output_dir=args.output,
        extra_overrides=extra if extra else None,
    )

    pipeline = MoodMachinePipeline(config)
    result = pipeline.generate()

    # Print summary
    print("\n── Generated Files ──")
    for key in (
        "output_path",
        "mp3_path",
        "instrumental_path",
        "lyrics_path",
        "release_zip",
        "release_metadata",
    ):
        if key in result:
            print(f"  {key}: {result[key]}")


if __name__ == "__main__":
    main()
