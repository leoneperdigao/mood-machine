"""
Command-line interface for Mood Machine.

Usage::

    mood-machine                          # default melancholic track
    mood-machine --mood paranoid --bpm 85
    mood-machine --vocal-engine bark --lyrics-engine llm
    mood-machine --seed 42 --output-dir ./my_tracks

    # Analysis / reverse-engineering
    mood-machine analyze reference.wav
    mood-machine analyze reference.wav --compare generated.wav
    mood-machine analyze reference.wav --compare generated.wav --suggest
"""

from __future__ import annotations

import argparse
import sys


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="mood-machine",
        description="Trip-hop / downtempo music generator & analysis toolkit",
    )

    sub = p.add_subparsers(dest="command")

    # ── generate (default) ─────────────────────────────────────────────────
    gen = sub.add_parser("generate", help="Generate a track (default if no command given)")
    _add_generate_args(gen)

    # Also add generate args to the root parser for backward compatibility
    # (so `mood-machine --mood melancholic` still works without the `generate` sub-command)
    _add_generate_args(p)

    # ── analyze ────────────────────────────────────────────────────────────
    ana = sub.add_parser(
        "analyze",
        help="Analyse a reference track and optionally compare against a generated track",
    )
    ana.add_argument("reference", help="Path to the reference audio file (WAV, MP3, FLAC)")
    ana.add_argument(
        "--compare",
        default=None,
        metavar="FILE",
        help="Path to a generated track to compare against the reference",
    )
    ana.add_argument(
        "--suggest",
        action="store_true",
        help="Suggest config parameter changes based on the comparison",
    )
    ana.add_argument(
        "--mood",
        default="melancholic",
        help="Current mood preset (used for parameter suggestions, default: melancholic)",
    )
    ana.add_argument(
        "--output-json",
        default=None,
        metavar="FILE",
        help="Save the analysis profile as JSON",
    )

    return p


def _add_generate_args(parser: argparse.ArgumentParser) -> None:
    """Add generation-related arguments to a parser."""
    parser.add_argument(
        "--mood",
        default="melancholic",
        help="Mood preset name (default: melancholic). Available: melancholic, paranoid, ethereal",
    )
    parser.add_argument(
        "--bpm",
        type=int,
        default=None,
        help="Tempo in BPM (overrides mood preset default)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--length",
        type=int,
        default=None,
        help="Track length in seconds (overrides arrangement-derived length)",
    )
    parser.add_argument(
        "--vocal-engine",
        default=None,
        help="TTS engine: bark, chatterbox, edge-tts, piper, gtts, pyttsx3, silent",
    )
    parser.add_argument(
        "--vocal-text",
        default=None,
        help="Custom vocal text (verses separated by blank lines)",
    )
    parser.add_argument(
        "--voice",
        default=None,
        help="Voice processing preset: headache, spectral, broken_radio, clean",
    )
    parser.add_argument(
        "--lyrics-engine",
        default=None,
        help="Lyric generator: template (default) or llm (requires Ollama)",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Ollama model for LLM lyrics (default: llama3.1:8b)",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory (default: ./output)",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="Package a release bundle (ZIP with metadata)",
    )


def _run_generate(args: argparse.Namespace) -> int:
    """Run the generate command."""
    from mood_machine.config import build_config
    from mood_machine.pipeline import MoodMachinePipeline

    extra: dict = {}
    if getattr(args, "voice", None):
        extra["voice"] = args.voice
    if getattr(args, "lyrics_engine", None):
        extra.setdefault("lyrics", {})["engine"] = args.lyrics_engine
    if getattr(args, "llm_model", None):
        extra.setdefault("lyrics", {})["llm_model"] = args.llm_model
    if getattr(args, "release", False):
        extra["release"] = True

    cfg = build_config(
        mood=getattr(args, "mood", "melancholic"),
        bpm=getattr(args, "bpm", None),
        length=getattr(args, "length", None),
        seed=getattr(args, "seed", None),
        vocal_engine=getattr(args, "vocal_engine", None),
        vocal_text=getattr(args, "vocal_text", None),
        output_dir=getattr(args, "output_dir", None),
        extra_overrides=extra if extra else None,
    )

    pipe = MoodMachinePipeline(cfg)

    try:
        result = pipe.generate()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        return 1

    return 0 if result.get("quality", {}).get("passed", True) else 1


def _run_analyze(args: argparse.Namespace) -> int:
    """Run the analyze command."""
    import json

    from mood_machine.analysis import (
        analyze_track,
        compare_profiles,
        print_analysis_report,
        print_comparison_report,
        print_suggestions,
        suggest_parameters,
    )

    # Analyse reference track
    print(f"\nAnalysing reference: {args.reference}")
    ref_profile = analyze_track(args.reference)
    print_analysis_report(ref_profile)

    # Save JSON if requested
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(ref_profile.to_dict(), f, indent=2)
        print(f"  Profile saved to {args.output_json}")

    # Compare if a generated track is provided
    if args.compare:
        print(f"Analysing generated: {args.compare}")
        gen_profile = analyze_track(args.compare)

        report = compare_profiles(ref_profile, gen_profile)
        print_comparison_report(report)

        # Suggest parameter changes if requested
        if args.suggest:
            from mood_machine.config import build_config

            config = build_config(mood=args.mood)
            suggestions = suggest_parameters(report, config)
            print_suggestions(suggestions)

    return 0


def main(argv: list[str] | None = None) -> None:
    """Entry point for the ``mood-machine`` command."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        rc = _run_analyze(args)
    else:
        # Default: generate (whether explicit "generate" or no subcommand)
        rc = _run_generate(args)

    sys.exit(rc)


if __name__ == "__main__":
    main()
