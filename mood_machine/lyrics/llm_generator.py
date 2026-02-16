"""
LLM-powered confessional monologue generator.

Uses Ollama (local open-source models) to generate spoken-word lyrics in the
style of Headache / Vegyn -- British, conversational, rambling, confessional.

Falls back to the template-based generator if Ollama is not available.
"""

from __future__ import annotations

import random
from typing import Any

from mood_machine.lyrics.prompts import (
    SCENE_SEEDS,
    build_title_prompt,
    build_verse_prompt,
)

# Try importing ollama -- soft dependency
try:
    import ollama as _ollama

    _HAS_OLLAMA = True
except ImportError:
    _ollama = None  # type: ignore[assignment]
    _HAS_OLLAMA = False


class LLMLyricGenerator:
    """Generate spoken-word lyrics using a local LLM via Ollama.

    Falls back to the template generator if Ollama is unavailable or the
    model cannot be reached.

    Usage::

        gen = LLMLyricGenerator(mood="melancholic")
        title = gen.generate_title()
        verses = gen.generate_lyrics(num_verses=2, lines_per_verse=6)
    """

    def __init__(
        self,
        mood: str = "melancholic",
        model: str = "llama3.1:8b",
        temperature: float = 1.0,
        timeout: float = 120.0,
    ) -> None:
        self.mood = mood
        self.model = model
        self.temperature = temperature
        self.timeout = timeout
        self._available: bool | None = None

    # ── availability check ─────────────────────────────────────────────

    def is_available(self) -> bool:
        """Check if Ollama is reachable and the model exists."""
        if self._available is not None:
            return self._available

        if not _HAS_OLLAMA:
            self._available = False
            return False

        try:
            _ollama.list()
            self._available = True
        except Exception:
            self._available = False

        return self._available

    # ── LLM call ───────────────────────────────────────────────────────

    def _chat(self, system: str, user: str) -> str | None:
        """Send a chat request to Ollama. Returns None on failure."""
        if not self.is_available():
            return None

        try:
            response = _ollama.chat(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                options={
                    "temperature": self.temperature,
                    "top_p": 0.9,
                    "num_predict": 512,
                },
            )
            content = response["message"]["content"]
            return content.strip() if content else None
        except Exception as exc:
            print(f"[lyrics/llm] Ollama call failed: {exc}")
            return None

    # ── public API (matches LyricGenerator interface) ──────────────────

    def generate_title(self) -> str:
        """Generate a track title via LLM."""
        system, user = build_title_prompt(self.mood)
        result = self._chat(system, user)
        if result:
            # Clean up: strip quotes, limit length
            title = result.strip().strip("\"'").strip()
            # Take only the first line if the model rambled
            title = title.split("\n")[0].strip()
            if len(title) > 60:
                title = title[:60].rsplit(" ", 1)[0]
            return title.title() if title else self._fallback_title()
        return self._fallback_title()

    def generate_verse(self, num_lines: int | None = None) -> str:
        """Generate a single verse of confessional monologue."""
        lines = num_lines or 6
        scene = self._pick_scene()
        system, user = build_verse_prompt(
            mood=self.mood,
            verse_number=1,
            total_verses=1,
            lines=lines,
            scene_seed=scene,
        )
        result = self._chat(system, user)
        if result:
            return self._clean_verse(result, lines)
        return self._fallback_verse(lines)

    def generate_lyrics(
        self,
        num_verses: int = 2,
        lines_per_verse: int = 6,
    ) -> list[str]:
        """Generate multiple verses for a full track."""
        verses: list[str] = []
        scenes = self._pick_scenes(num_verses)

        for i in range(num_verses):
            system, user = build_verse_prompt(
                mood=self.mood,
                verse_number=i + 1,
                total_verses=num_verses,
                lines=lines_per_verse,
                scene_seed=scenes[i] if i < len(scenes) else None,
            )
            result = self._chat(system, user)
            if result:
                verses.append(self._clean_verse(result, lines_per_verse))
            else:
                verses.append(self._fallback_verse(lines_per_verse))

        return verses

    # ── helpers ─────────────────────────────────────────────────────────

    def _pick_scene(self) -> str:
        """Pick a random scene seed for the current mood."""
        mood_key = self.mood if self.mood in SCENE_SEEDS else "melancholic"
        return random.choice(SCENE_SEEDS[mood_key])

    def _pick_scenes(self, n: int) -> list[str]:
        """Pick n distinct scene seeds (with replacement if needed)."""
        mood_key = self.mood if self.mood in SCENE_SEEDS else "melancholic"
        seeds = SCENE_SEEDS[mood_key]
        if n <= len(seeds):
            return random.sample(seeds, n)
        return [random.choice(seeds) for _ in range(n)]

    @staticmethod
    def _clean_verse(raw: str, target_lines: int) -> str:
        """Clean up LLM output into a proper verse."""
        # Remove common LLM artifacts
        lines = raw.strip().split("\n")
        cleaned = []
        for line in lines:
            line = line.strip()
            # Skip empty lines, headers, annotations
            if not line:
                continue
            if line.startswith(("Verse", "Title:", "---", "**", "[", "#")):
                continue
            cleaned.append(line)

        if not cleaned:
            return raw.strip()

        return "\n".join(cleaned)

    def _fallback_title(self) -> str:
        """Template fallback for title generation."""
        from mood_machine.lyrics.generator import LyricGenerator

        return LyricGenerator(mood=self.mood).generate_title()

    def _fallback_verse(self, num_lines: int) -> str:
        """Template fallback for verse generation."""
        from mood_machine.lyrics.generator import LyricGenerator

        return LyricGenerator(mood=self.mood).generate_verse(num_lines=num_lines)


# ========================================================================= #
#  Factory
# ========================================================================= #


def get_lyric_generator(
    engine: str = "template",
    mood: str = "melancholic",
    **kwargs: Any,
):
    """Instantiate a lyric generator by engine name.

    Args:
        engine: ``"template"`` for the word-bank generator,
                ``"llm"`` for Ollama-powered confessional monologues.
        mood: The mood preset name.
        **kwargs: Forwarded to the generator constructor
                  (e.g. ``model``, ``temperature`` for LLM).

    Returns:
        A generator instance with ``generate_title()``, ``generate_verse()``,
        and ``generate_lyrics()`` methods.
    """
    if engine == "llm":
        gen = LLMLyricGenerator(mood=mood, **kwargs)
        if gen.is_available():
            return gen
        print("[lyrics] Ollama not available -- falling back to template generator")

    # Default: template-based generator
    from mood_machine.lyrics.generator import LyricGenerator

    return LyricGenerator(mood=mood)
