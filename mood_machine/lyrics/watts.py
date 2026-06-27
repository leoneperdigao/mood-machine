"""
Curated-pool spoken-word generator in the style of Alan Watts' talks.

All text here is ORIGINAL - written to evoke Watts' recurring themes and
conversational cadence, NOT transcribed from his (copyrighted) talks.  Lines are
grouped by theme and assembled into flowing passages with light, seeded variation
so output is deterministic per seed yet not identical run-to-run.

No API calls, no dependencies - combinatorial like the abstract generator.
"""

from __future__ import annotations

import random

# Original lines, grouped by Watts' recurring themes.
WATTS_LINES: dict[str, list[str]] = {
    "self_universe": [
        "You are not a drop in the ocean - you are the ocean, briefly shaped like a drop.",
        "You are the universe, taking a little while to look at itself through a pair of eyes.",
        "You didn't come into this world; you grew out of it, the way an apple grows on a tree.",
        "What you call 'you' is what the whole of everything is doing, right here, right now.",
        "The cosmos isn't out there. You are one of the ways it happens to be looking around.",
        "Behind your face is something with no face at all, and it is older than the stars.",
        "There never was a time when you were not, and there will be no time when you simply end.",
    ],
    "wave_ocean": [
        "A wave doesn't leave the sea to become a wave, and you never left the whole to be yourself.",
        "The water doesn't grasp at the wave, and the wave doesn't cling to the water.",
        "Every wave is the ocean waving; every one of us is existence, briefly standing up.",
        "You rise and you fall, and the sea is none the poorer and none the richer for it.",
        "To be a wave is to already be the ocean, all the way down.",
        "The ocean has no edge where it stops being the ocean and starts being you.",
    ],
    "play_not_work": [
        "The point of the music isn't the final note, and the point of the dance isn't the far wall.",
        "Life is not a problem to be solved. It is a game to be played, and you are already playing.",
        "The universe is not going anywhere in a hurry. It is dancing, and so, secretly, are you.",
        "Your life is not a journey to a destination. It is a song, and a song is meant to be sung.",
        "The whole thing is a kind of cosmic play, and seriousness is just forgetting you came to dance.",
        "Nobody arrives. The flower is in no rush to its end; it simply blooms and is the blooming.",
    ],
    "paradox": [
        "When you try to grasp the present it slips away, and when you let go it is suddenly all there is.",
        "The more you try to be yourself, the harder it gets. Stop trying, and there you already are.",
        "To clutch your life is the surest way to lose it; to open your hand is to hold it completely.",
        "You cannot push the river, and yet the river is carrying you the whole time.",
        "Trying to force yourself calm is like trying to flatten water with your hands.",
        "What you resist, you carry with you. What you allow, you walk straight through.",
    ],
    "impermanence": [
        "Trying to hold the present is like trying to keep water in a clenched fist.",
        "Nothing is more itself than this moment, and this moment is already quietly leaving.",
        "You are not a thing that stays. You are a happening, and happenings are made of change.",
        "The clouds never apologize for moving on, and neither should the morning.",
        "Everything that begins is already on its way to becoming something else.",
        "To be alive is to be a verb, pretending for a little while to be a noun.",
    ],
    "the_now": [
        "There is no other time than now, and there never was, and there never will be.",
        "Tomorrow and yesterday are rumors. The only place anything happens is here.",
        "You have never once lived a second that was not this one.",
        "The present moment is not a doorway to somewhere else. It is the whole house.",
        "Stop waiting for your life to begin. It has been going on this entire time.",
        "Eternity is not a long time; eternity is the depth of this exact moment.",
    ],
}

CONNECTIVES: list[str] = ["And so,", "You see,", "And remember,", "In other words,"]

WATTS_TITLES: list[str] = [
    "The Wave and the Water",
    "You Are It",
    "The Eternal Now",
    "Nothing to Hold",
    "The Cosmic Dance",
    "Out of the World, Not Into It",
    "The Sound of the Sea",
    "Already There",
    "The Play of Things",
    "This Exact Moment",
    "The Clenched Fist",
    "A Verb, Briefly a Noun",
]


class WattsLyricGenerator:
    """Assemble flowing Watts-style passages from a curated pool.

    Mirrors ``LyricGenerator``'s interface so the pipeline can swap generators.
    The *mood* argument is accepted for interface compatibility and ignored -
    the content is philosophical, not mood-specific.
    """

    def __init__(self, mood: str = "watts") -> None:
        self.mood = mood

    def generate_verse(self, num_lines: int | None = None) -> str:
        n = num_lines if num_lines else random.randint(4, 7)
        themes = random.sample(list(WATTS_LINES), k=min(3, len(WATTS_LINES)))
        pool: list[str] = []
        for theme in themes:
            pool.extend(WATTS_LINES[theme])
        random.shuffle(pool)
        chosen = pool[:n]
        # If the pool is smaller than requested, top up by reshuffling.
        while len(chosen) < n:
            random.shuffle(pool)
            chosen.append(pool[0])

        lines: list[str] = []
        for idx, line in enumerate(chosen):
            if idx > 0 and random.random() < 0.22:
                line = f"{random.choice(CONNECTIVES)} {line[0].lower()}{line[1:]}"
            lines.append(line)
        return "\n".join(lines)

    def generate_lyrics(self, num_verses: int = 2, lines_per_verse: int = 6) -> list[str]:
        return [self.generate_verse(num_lines=lines_per_verse) for _ in range(num_verses)]

    def generate_title(self) -> str:
        return random.choice(WATTS_TITLES)
