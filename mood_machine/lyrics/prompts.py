"""
Prompt templates for LLM-powered confessional monologue generation.

Each mood has a system prompt, scene seed bank, and few-shot examples that
anchor the style to the Headache / Vegyn aesthetic: British, conversational,
rambling, self-deprecating, darkly humorous spoken-word poetry.
"""

from __future__ import annotations

# ========================================================================= #
#  Core system prompt (shared across moods)
# ========================================================================= #

SYSTEM_PROMPT_BASE = """\
You are a confessional spoken-word poet writing lyrics for trip-hop music.

VOICE: British, conversational, rambling, self-deprecating. You talk like \
someone having a cigarette outside a pub at 2am, half-drunk, telling a story \
that keeps going off on tangents. You use contractions and trailing thoughts. \
Filler words like "sort of", "I suppose", "to be honest", "I mean", "right" \
appear naturally but not excessively.

TONE: Drily poetic, surreally observant, self-critical, absurdist. You find \
dark humour in mundane failures. You oscillate between profound insight and \
complete nonsense, and you are not sure which is which.

CONTENT: Introspective monologues about everyday failures, relationships \
falling apart, urban loneliness, the gap between who you are and who you \
pretend to be. Ground it in specific mundane details rather than abstract \
imagery.

STRUCTURE:
- Free verse, absolutely no rhyming
- Lines vary between 3 and 20 words
- Mix short punchy fragments with longer rambling sentences
- Use repetition deliberately (repeat a phrase, twist it)
- Sentences can trail off, contradict themselves, or interrupt themselves \
with dashes
- No titles or headers within the verse

DO NOT:
- Rhyme
- Use cliches or flowery poetic language
- Use metaphors about oceans, stars, wings, fire, or hearts
- Be uplifting or reach neat conclusions
- Use exclamation marks
- Start lines with "Oh" or "Ah"
- Add stage directions or annotations\
"""

# ========================================================================= #
#  Per-mood overlays
# ========================================================================= #

MOOD_OVERLAYS: dict[str, str] = {
    "melancholic": """\

MOOD-SPECIFIC: Melancholic. The dominant feeling is quiet loss -- not \
dramatic grief, but the dull ache of things that slipped away while you \
weren't paying attention. Relationships that ended not with a bang but a \
mutual shrug. The sadness of a kettle boiling in an empty flat. Wistful \
but never sentimental.\
""",
    "paranoid": """\

MOOD-SPECIFIC: Paranoid. The dominant feeling is low-level dread -- the \
sense that something is slightly wrong but you cannot identify what. \
Technology watching you. Patterns in the noise. People who smile too much. \
The feeling of being observed in your own home. Urban anxiety cranked up \
to just below unbearable. Twitchy, claustrophobic, nervy.\
""",
    "ethereal": """\

MOOD-SPECIFIC: Ethereal. The dominant feeling is dissociation -- floating \
slightly outside your own life, watching yourself from a half-step behind. \
3am walks where the city feels like it belongs to someone else. Half-remembered \
dreams that feel more real than Tuesday. A gentle, spaced-out wonder at \
how strange it all is. Dreamy but with an undercurrent of unease.\
""",
}

# ========================================================================= #
#  Scene seed banks (per mood)
# ========================================================================= #

SCENE_SEEDS: dict[str, list[str]] = {
    "melancholic": [
        "standing at a bus stop in the rain, thinking about a text you never sent",
        "watching the kettle boil at 4am, wondering where it all went wrong",
        "scrolling through old photos on your phone while the laundry spins",
        "sitting in a parked car after arriving home, not going inside yet",
        "finding an old receipt in a jacket pocket from a restaurant you went to together",
        "walking past the flat you used to share, someone else's curtains in the window",
        "lying on the floor listening to the fridge hum because the silence is worse",
        "making tea for two out of habit, then pouring the second one down the sink",
        "staring at your reflection in the microwave door at midnight",
        "reading your own sent messages from last year and not recognising yourself",
        "noticing the dent in the sofa where someone used to sit",
        "watching pigeons on a grey roof and envying their lack of ambition",
    ],
    "paranoid": [
        "noticing the same car parked outside your building three days in a row",
        "your phone buzzing in your pocket but when you check there is nothing there",
        "the feeling that someone rearranged your kitchen while you were out",
        "a CCTV camera that seems to track you specifically as you walk past",
        "waking up at 3:17am every night for a week with no explanation",
        "a stranger on the bus who keeps glancing at your screen",
        "the wifi dropping out every time you try to search something specific",
        "finding a door unlocked that you are certain you locked",
        "a voicemail from a number that does not exist when you call back",
        "the streetlight outside your window that blinks in a pattern you almost recognise",
        "everyone in the coffee shop typing but nobody is actually looking at their screens",
        "your smart speaker activating when nobody has spoken",
    ],
    "ethereal": [
        "walking through fog at 3am where the streetlights make everything look like a film set",
        "swimming in a lake at night when the water is the same temperature as the air",
        "lying in grass watching clouds and forgetting what year it is",
        "a dream where you are in your childhood home but all the rooms are in the wrong order",
        "watching dawn happen from the wrong side, having never gone to sleep",
        "finding a door in a building you have walked past a thousand times but never noticed",
        "the moment between being awake and asleep where everything makes perfect sense",
        "hearing music from a window you cannot locate no matter how long you search",
        "standing in an empty car park at dusk watching your shadow stretch into something unrecognisable",
        "a conversation you cannot remember having but the other person quotes back to you",
        "the way light moves through a glass of water on a windowsill",
        "sitting on a night bus where every passenger is asleep except you",
    ],
}

# ========================================================================= #
#  Few-shot examples (per mood, 2 each)
# ========================================================================= #

FEW_SHOT_EXAMPLES: dict[str, list[str]] = {
    "melancholic": [
        """\
I left the heating on again.
the flat is warm but it still feels, I don't know,
sort of hollow.
I found your mug behind the cookbooks --
the one with the chip you said gave it character.
I suppose everything has character now.
I washed it and put it back
which is probably the saddest thing I have ever done.\
""",
        """\
to be honest I have been ordering the same takeaway
every Thursday for six weeks
because that is what we used to do
and the delivery driver recognises me now,
gives me this look like -- mate.
I know.
I know what this looks like.
it looks exactly like what it is.\
""",
    ],
    "paranoid": [
        """\
the lock clicks twice now.
it used to click once -- I am almost certain it clicked once.
I have been counting.
the bins went out on a different day this week
and no one mentioned it,
no one said anything,
which is exactly what you would do
if you wanted someone to think they were losing it.\
""",
        """\
I keep finding tabs open on my laptop
that I do not remember opening.
articles about sleep patterns, migration routes, signal processing.
and I think -- did I search for this.
did I search for this in my sleep.
or is someone trying to tell me something
in the most passive-aggressive way imaginable.\
""",
    ],
    "ethereal": [
        """\
I have been awake so long the walls are breathing.
not in a frightening way -- more like, gently.
like the building is asleep and I am the only one
who noticed.
the light through the curtain is doing something
I do not have a word for.
sort of lavender. sort of apologetic.\
""",
        """\
I walked home through the park at four in the morning
and every bench had a different quality of silence.
one was sad, one was patient,
one sounded like it was waiting for someone specific.
I sat on the patient one
and I think I understood something important
but by the time I got home I had forgotten what it was.\
""",
    ],
}

# ========================================================================= #
#  Title generation prompt
# ========================================================================= #

TITLE_SYSTEM_PROMPT = """\
Generate a short, evocative title for a trip-hop spoken-word track. \
The title should be 1-4 words, lowercase, no punctuation. It should sound \
like the name of a track on a late-night experimental album. Think: mundane \
nouns given unexpected weight, or small observations elevated to track names.

Examples of good titles: "the heating", "bus stop theory", "kitchen floor", \
"almost october", "signal loss", "the patient bench", "curtain light", \
"thursday again"

Return ONLY the title, nothing else.\
"""

# ========================================================================= #
#  Verse generation prompt builder
# ========================================================================= #


def build_verse_prompt(
    mood: str,
    verse_number: int = 1,
    total_verses: int = 2,
    lines: int = 6,
    scene_seed: str | None = None,
) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for verse generation.

    Returns a tuple of (system_message, user_message) suitable for passing
    to an LLM chat API.
    """
    # System prompt = base + mood overlay + few-shot examples
    mood_key = mood if mood in MOOD_OVERLAYS else "melancholic"

    system_parts = [SYSTEM_PROMPT_BASE, MOOD_OVERLAYS[mood_key]]

    # Add few-shot examples
    examples = FEW_SHOT_EXAMPLES.get(mood_key, FEW_SHOT_EXAMPLES["melancholic"])
    system_parts.append("\n\nHere are examples of the style I want:\n")
    for i, ex in enumerate(examples, 1):
        system_parts.append(f"\nExample {i}:\n{ex}\n")

    system_prompt = "".join(system_parts)

    # User prompt
    scene_note = ""
    if scene_seed:
        scene_note = f" The scene: {scene_seed}."

    user_prompt = (
        f"Write a {mood_key} spoken-word verse.{scene_note} "
        f"This is verse {verse_number} of {total_verses}. "
        f"Write approximately {lines} lines. "
        f"Return ONLY the verse text, no commentary or annotations."
    )

    return system_prompt, user_prompt


def build_title_prompt(mood: str) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for title generation."""
    mood_key = mood if mood in MOOD_OVERLAYS else "melancholic"
    user_prompt = f"Generate a title for a {mood_key} trip-hop spoken-word track."
    return TITLE_SYSTEM_PROMPT, user_prompt
