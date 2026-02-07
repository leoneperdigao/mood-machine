"""
Main pipeline — orchestrates the entire music generation flow.

    Config → Lyrics → Vocals → Arrangement → Mix → Export
"""

from __future__ import annotations

import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from mood_machine.config import MoodConfig
from mood_machine.lyrics.generator import LyricGenerator
from mood_machine.mixing.mixer import Mixer
from mood_machine.quality import run_quality_check
from mood_machine.release import package_release
from mood_machine.sequencer.arranger import Arranger
from mood_machine.synth.core import SAMPLE_RATE
from mood_machine.vocals.engine import get_vocal_engine


class MoodMachinePipeline:
    """End-to-end trip-hop track generator.

    Usage::

        from mood_machine.config import build_config
        from mood_machine.pipeline import MoodMachinePipeline

        cfg = build_config(mood="melancholic", bpm=78, length=180)
        pipe = MoodMachinePipeline(cfg)
        result = pipe.generate()
        print(result["output_path"])
    """

    def __init__(self, config: MoodConfig) -> None:
        self.config = config
        self.sr = SAMPLE_RATE

        # Seed RNG for reproducibility
        seed = config.get("seed", None)
        if seed is not None:
            np.random.seed(int(seed))
            random.seed(int(seed))

    # ================================================================== #
    #  Main entry point
    # ================================================================== #

    def generate(self) -> dict:
        """Run the full pipeline and return a result dict.

        Keys in result:
            ``title``, ``lyrics``, ``output_path``,
            ``instrumental_path`` (if generated),
            ``duration_seconds``, ``config``.
        """
        t0 = time.time()
        result: dict = {"config": self.config.raw}

        print(f"\n{'=' * 60}")
        print(f"  MOOD MACHINE  ·  mood={self.config.mood}  bpm={self.config.bpm}")
        print(f"{'=' * 60}\n")

        # ── 1. Generate lyrics ───────────────────────────────────────
        print("[1/5] Generating lyrics …")
        lyric_gen = LyricGenerator(mood=self.config.mood)
        title = lyric_gen.generate_title()
        result["title"] = title
        print(f"      Title: {title}")

        custom_text = self.config.get("vocal_text", None)
        if custom_text:
            # User supplied their own text — split on double-newline for verses
            verses = [v.strip() for v in custom_text.split("\n\n") if v.strip()]
            if len(verses) < 2:
                verses = [custom_text, custom_text]  # repeat if single block
        else:
            verses = lyric_gen.generate_lyrics(num_verses=2, lines_per_verse=6)

        result["lyrics"] = verses
        for i, v in enumerate(verses, 1):
            print(f"\n      ── Verse {i} ──")
            for line in v.split("\n"):
                print(f"      {line}")
        print()

        # ── 2. Synthesise vocals ─────────────────────────────────────
        engine_name = self.config.get("vocal_engine", "gtts")
        if engine_name is None:
            engine_name = "gtts"
        print(f"[2/5] Synthesising vocals (engine={engine_name}) …")

        vocal_engine = get_vocal_engine(engine_name)
        vocal_audio_list: list[np.ndarray] = []

        for i, verse_text in enumerate(verses, 1):
            print(f"      Processing verse {i} …")
            try:
                vox = vocal_engine.synthesise(verse_text)
                # Normalise vocal level
                mx = np.max(np.abs(vox))
                if mx > 0:
                    vox = vox / mx * 0.85
                vocal_audio_list.append(vox)
                dur = len(vox) / self.sr
                print(f"      → {dur:.1f}s of audio")
            except Exception as exc:
                print(f"      ⚠  Vocal synthesis failed for verse {i}: {exc}")
                vocal_audio_list.append(np.zeros(self.sr))  # 1s silence fallback

        # ── 3. Arrange ───────────────────────────────────────────────
        print("[3/5] Arranging track …")
        arranger = Arranger(
            bpm=self.config.bpm,
            config=self.config,
            sr=self.sr,
        )
        stems = arranger.arrange(
            vocal_audio=vocal_audio_list,
            progression_config=self.config.get("progression", None),
        )
        total_samples = max(len(s) for s in stems.values())
        duration_s = total_samples / self.sr
        print(f"      Total duration: {duration_s:.1f}s ({duration_s / 60:.1f} min)")
        result["duration_seconds"] = duration_s

        # ── 4. Mix ───────────────────────────────────────────────────
        print("[4/5] Mixing …")
        voc_cfg = self.config.get("vocals", {})
        if not isinstance(voc_cfg, dict):
            voc_cfg = {}

        mixer = Mixer(
            stems=stems,
            levels=self.config.get("levels", None),
            bpm=self.config.bpm,
            vocal_reverb_wet=voc_cfg.get("reverb_wet", 0.40),
            vocal_delay_wet=voc_cfg.get("delay_wet", 0.15),
            vocal_delay_beats=voc_cfg.get("delay_time_beats", 3),
            sr=self.sr,
        )
        master_stereo = mixer.mix()
        print(f"      Peak level: {20 * np.log10(np.max(np.abs(master_stereo)) + 1e-10):.1f} dBFS")

        # ── 4b. Instrumental (needed for quality check) ──────────────
        instrumental_stems = {k: v for k, v in stems.items() if k != "vocals"}
        inst_mixer = Mixer(
            stems=instrumental_stems,
            levels=self.config.get("levels", None),
            bpm=self.config.bpm,
            sr=self.sr,
        )
        inst_stereo = inst_mixer.mix()

        # ── 4c. Quality check ────────────────────────────────────────
        print("[4b/5] Quality check …")
        qc_report = run_quality_check(
            master=master_stereo,
            stems=stems,
            instrumental=inst_stereo,
            expected_duration=duration_s,
            sr=self.sr,
            print_report=True,
        )
        result["quality"] = {
            "passed": qc_report.passed,
            "pass": qc_report.n_pass,
            "warn": qc_report.n_warn,
            "fail": qc_report.n_fail,
        }

        # ── 5. Export ────────────────────────────────────────────────
        print("[5/5] Exporting …")
        output_dir = Path(self.config.get("output_dir", "output"))
        output_dir.mkdir(parents=True, exist_ok=True)

        # Filename from title + timestamp
        safe_title = "".join(c if c.isalnum() or c in " -_" else "" for c in title)
        safe_title = safe_title.strip().replace(" ", "_").lower()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{safe_title}_{ts}"

        # WAV export
        wav_path = mixer.export_wav(master_stereo, output_dir / f"{base_name}.wav")
        result["output_path"] = str(wav_path)
        print(f"      WAV: {wav_path}")

        # MP3 export (if ffmpeg available)
        try:
            mp3_path = mixer.export_mp3(master_stereo, output_dir / f"{base_name}.mp3")
            result["mp3_path"] = str(mp3_path)
            print(f"      MP3: {mp3_path}")
        except Exception:
            print("      MP3: skipped (ffmpeg not available)")

        # Instrumental version (already rendered for quality check)
        inst_path = mixer.export_wav(inst_stereo, output_dir / f"{base_name}_instrumental.wav")
        result["instrumental_path"] = str(inst_path)
        print(f"      Instrumental: {inst_path}")

        # Export stems
        stem_dir = output_dir / f"{base_name}_stems"
        stem_paths = mixer.export_stems(stems, stem_dir)
        result["stem_paths"] = [str(p) for p in stem_paths]
        print(f"      Stems: {stem_dir}/")

        # Save lyrics
        lyrics_path = output_dir / f"{base_name}_lyrics.txt"
        with open(lyrics_path, "w") as f:
            f.write(f"Title: {title}\n")
            f.write(f"Mood: {self.config.mood}\n")
            f.write(f"BPM: {self.config.bpm}\n")
            f.write(f"Key: {self.config.key}\n\n")
            for i, v in enumerate(verses, 1):
                f.write(f"── Verse {i} ──\n{v}\n\n")
        result["lyrics_path"] = str(lyrics_path)

        # ── 6. Release packaging (optional) ────────────────────────
        if self.config.get("release", False):
            print("[6/6] Packaging release bundle …")
            bundle = package_release(result, output_dir=output_dir)
            result["release_zip"] = str(bundle["zip_path"])
            result["release_metadata"] = str(bundle["metadata_path"])
            result["release_bundle_name"] = bundle["bundle_name"]

        elapsed = time.time() - t0
        print(f"\n{'=' * 60}")
        print(f'  ✓ Done in {elapsed:.1f}s — "{title}"')
        print(f"  ♫ {wav_path}")
        print(f"{'=' * 60}\n")

        return result
