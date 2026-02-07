"""
Template-based spoken-word poetry generator.

Produces introspective, slightly pretentious, abstract poetry matching the
trip-hop / *Headache*-era spoken-word aesthetic.  No API calls required —
everything is combinatorial from curated word banks and sentence templates.
"""

from __future__ import annotations

import random

# ========================================================================= #
#  Word banks — organised by mood
# ========================================================================= #

WORD_BANKS: dict[str, dict[str, list[str]]] = {
    # ------------------------------------------------------------------ #
    # MELANCHOLIC
    # ------------------------------------------------------------------ #
    "melancholic": {
        "nouns": [
            "shadow",
            "rain",
            "mirror",
            "silence",
            "concrete",
            "static",
            "frequency",
            "ghost",
            "memory",
            "signal",
            "smoke",
            "glass",
            "corridor",
            "echo",
            "wire",
            "terminal",
            "circuit",
            "dust",
            "void",
            "satellite",
            "transmission",
            "skin",
            "gravity",
            "orbit",
            "fracture",
            "pulse",
            "residue",
            "threshold",
            "algorithm",
            "phantom",
            "wavelength",
            "debris",
            "horizon",
            "voltage",
            "ceremony",
            "architecture",
            "membrane",
            "specimen",
            "apparatus",
            "syntax",
            "cathedral",
            "laboratory",
            "geometry",
            "infrastructure",
            "lighthouse",
            "reservoir",
            "blueprint",
            "fossil",
            "antenna",
            "monologue",
            "capsule",
            "perimeter",
            "photograph",
            "telescope",
            "interval",
            "sediment",
            "vapor",
        ],
        "adjectives": [
            "hollow",
            "distant",
            "fractured",
            "dissolving",
            "muted",
            "forgotten",
            "synthetic",
            "cold",
            "endless",
            "peripheral",
            "translucent",
            "abandoned",
            "recursive",
            "fading",
            "luminous",
            "mechanical",
            "submerged",
            "inverted",
            "crystalline",
            "residual",
            "spectral",
            "liminal",
            "arterial",
            "geometric",
            "fluorescent",
            "algorithmic",
            "molecular",
            "gravitational",
            "nocturnal",
            "iridescent",
            "eroded",
            "calcified",
            "atrophied",
            "refracted",
            "oxidised",
            "symmetrical",
            "monochrome",
            "desolate",
            "magnetic",
        ],
        "verbs": [
            "drift",
            "dissolve",
            "fade",
            "fragment",
            "transmit",
            "decay",
            "echo",
            "unravel",
            "collapse",
            "flicker",
            "oscillate",
            "refract",
            "erode",
            "calibrate",
            "suspend",
            "evaporate",
            "reconstruct",
            "modulate",
            "displace",
            "orbit",
            "descend",
            "crystallise",
            "fracture",
            "resonate",
            "decompose",
            "converge",
            "disperse",
            "illuminate",
            "submerge",
            "corrode",
        ],
        "adverbs": [
            "slowly",
            "endlessly",
            "quietly",
            "mechanically",
            "perpetually",
            "softly",
            "distantly",
            "recursively",
            "inevitably",
            "silently",
            "gently",
            "relentlessly",
            "imperceptibly",
            "methodically",
        ],
        "prep_phrases": [
            "through the static",
            "beneath the surface",
            "beyond the threshold",
            "within the silence",
            "across the void",
            "along the frequency",
            "between transmissions",
            "against the current",
            "inside the algorithm",
            "outside the framework",
            "underneath the noise",
            "above the signal",
            "through the architecture",
            "beside the reservoir",
            "within the circuitry",
            "along the perimeter",
            "beneath the membrane",
            "beyond the wavelength",
            "against the geometry",
            "through the sediment",
        ],
    },
    # ------------------------------------------------------------------ #
    # PARANOID
    # ------------------------------------------------------------------ #
    "paranoid": {
        "nouns": [
            "camera",
            "screen",
            "grid",
            "network",
            "lock",
            "chain",
            "surveillance",
            "feedback",
            "glitch",
            "static",
            "error",
            "code",
            "shadow",
            "mask",
            "wall",
            "barrier",
            "siren",
            "frequency",
            "pattern",
            "loop",
            "system",
            "protocol",
            "boundary",
            "interface",
            "node",
            "data",
            "firewall",
            "corridor",
            "bunker",
            "radar",
            "trigger",
            "mechanism",
            "parasite",
            "anomaly",
            "distortion",
            "override",
            "signal",
            "compound",
            "perimeter",
            "checkpoint",
            "extraction",
            "operative",
            "procedure",
            "calibration",
            "deviation",
        ],
        "adjectives": [
            "encrypted",
            "hostile",
            "fractured",
            "relentless",
            "compressed",
            "distorted",
            "angular",
            "invasive",
            "sterile",
            "automated",
            "binary",
            "corrupted",
            "terminal",
            "systematic",
            "volatile",
            "recursive",
            "predatory",
            "synthetic",
            "industrial",
            "opaque",
            "calibrated",
            "obsolete",
            "redundant",
            "tactical",
            "clinical",
        ],
        "verbs": [
            "scan",
            "monitor",
            "intercept",
            "decode",
            "erase",
            "overwrite",
            "surveil",
            "compress",
            "inject",
            "extract",
            "isolate",
            "terminate",
            "replicate",
            "corrupt",
            "encrypt",
            "infiltrate",
            "override",
            "recalibrate",
            "collapse",
            "trigger",
            "dismantle",
            "neutralise",
            "contain",
            "breach",
            "fragment",
        ],
        "adverbs": [
            "systematically",
            "relentlessly",
            "precisely",
            "coldly",
            "automatically",
            "silently",
            "recursively",
            "endlessly",
            "clinically",
            "mechanically",
            "inevitably",
            "methodically",
        ],
        "prep_phrases": [
            "through the firewall",
            "behind the interface",
            "inside the network",
            "beyond the perimeter",
            "within the system",
            "across the grid",
            "beneath the protocol",
            "against the pattern",
            "through the distortion",
            "inside the loop",
            "beyond the boundary",
            "behind the screen",
            "within the compound",
            "along the corridor",
            "beneath the surveillance",
            "through the static",
        ],
    },
    # ------------------------------------------------------------------ #
    # ETHEREAL
    # ------------------------------------------------------------------ #
    "ethereal": {
        "nouns": [
            "light",
            "water",
            "cloud",
            "constellation",
            "breath",
            "tide",
            "aurora",
            "prism",
            "dew",
            "pollen",
            "feather",
            "mist",
            "horizon",
            "moonlight",
            "silk",
            "petal",
            "current",
            "shimmer",
            "halo",
            "vapor",
            "crystal",
            "nebula",
            "filament",
            "gossamer",
            "iridescence",
            "ether",
            "resonance",
            "harmonic",
            "tessellation",
            "phosphorescence",
            "mirage",
            "diffusion",
            "luminescence",
            "refraction",
            "suspension",
            "equilibrium",
            "reverie",
            "lacuna",
        ],
        "adjectives": [
            "luminous",
            "translucent",
            "weightless",
            "shimmering",
            "ephemeral",
            "crystalline",
            "iridescent",
            "diaphanous",
            "gossamer",
            "spectral",
            "celestial",
            "opalescent",
            "prismatic",
            "suspended",
            "mercurial",
            "phosphorescent",
            "delicate",
            "infinite",
            "ethereal",
            "incandescent",
            "diffused",
            "serene",
            "tremulous",
            "vaporous",
            "radiant",
        ],
        "verbs": [
            "shimmer",
            "float",
            "drift",
            "dissolve",
            "illuminate",
            "unfold",
            "cascade",
            "whisper",
            "refract",
            "bloom",
            "evanesce",
            "undulate",
            "suspend",
            "radiate",
            "emanate",
            "diffuse",
            "transcend",
            "oscillate",
            "levitate",
            "suffuse",
            "permeate",
            "effloresce",
            "scintillate",
            "coalesce",
        ],
        "adverbs": [
            "gently",
            "softly",
            "infinitely",
            "slowly",
            "effortlessly",
            "weightlessly",
            "imperceptibly",
            "eternally",
            "luminously",
            "serenely",
            "delicately",
        ],
        "prep_phrases": [
            "through the light",
            "across the water",
            "within the constellation",
            "beneath the aurora",
            "above the horizon",
            "between the harmonics",
            "along the filament",
            "through the prism",
            "inside the shimmer",
            "beyond the mist",
            "within the luminescence",
            "across the ether",
            "beneath the surface",
            "along the current",
            "through the diffusion",
            "above the resonance",
        ],
    },
}

# ========================================================================= #
#  Sentence templates
# ========================================================================= #

#  Placeholders:
#    {n}   = noun
#    {a}   = adjective
#    {v}   = verb (base form — caller adds 's' for 3rd-person)
#    {adv} = adverb
#    {pp}  = prepositional phrase

SENTENCE_TEMPLATES: list[str] = [
    "the {a} {n} {v3s} {pp}",
    "I {v} into the {a} {n}",
    "{adv}, the {n} {v3s}",
    "we are {a} {n_pl} in a {a} {n}",
    "there is no {n} here, only {n}",
    "{n} after {n} after {n}",
    "I was the {n} you {v_past}",
    "the {n} of {a} {n_pl}",
    "somewhere {pp}, {n} {v3s}",
    "this is the {n} of the {a} {n}",
    "every {n} is a {a} {n}",
    "I carry the {n} of {a} {n_pl}",
    "the {a} {n} {v3s} and {v3s}",
    "nothing {v3s} like {a} {n}",
    "between {n} and {n}, I {v}",
    "you said the {n} would {v}",
    "all I know is {a} {n}",
    "the {n} {v3s} when the {n} {v3s}",
    "I am not the {n}, I am the {a} {n}",
    "this {n} is {a}, this {n} is {a}",
    "tell me about the {a} {n} {pp}",
    "once, I could {v} the {n}",
    "the {n} remembers what the {n} forgets",
    "we built a {n} from {a} {n_pl}",
    "the last {n} {v3s} {adv}",
    "{adv}, everything {v3s}",
    "I {v} because the {n} {v3s}",
    "there are {a} {n_pl} {pp}",
    "watch the {n} {v} {pp}",
    "if you {v} the {n}, the {n} {v3s} back",
]

# Short fragments for rhythmic variation
FRAGMENT_TEMPLATES: list[str] = [
    "{a} {n}",
    "{n} and {n}",
    "always {a}",
    "never {v_ing}",
    "the {n}",
    "{adv}",
    "{a}, {a}, {a}",
    "only {n}",
    "still {v_ing}",
    "like {a} {n}",
    "{n} {pp}",
    "no {n}",
    "the {a} kind",
    "just {n}",
]

# Verse structure blueprints — each entry is a sequence of line types.
# 'S' = statement, 'F' = fragment, 'R1' = repeat line 1, etc., 'B' = blank/pause
VERSE_STRUCTURES: list[list[str]] = [
    ["S", "S", "F", "S", "R1", "S"],
    ["S", "F", "S", "S", "F", "R3"],
    ["S", "S", "S", "F", "S", "F"],
    ["F", "S", "S", "S", "R2", "F"],
    ["S", "S", "F", "F", "S", "S"],
    ["S", "F", "S", "R1", "S", "F"],
    ["F", "S", "S", "S", "S", "F"],
    ["S", "S", "S", "F", "R2", "S"],
]


# ========================================================================= #
#  Generator
# ========================================================================= #


class LyricGenerator:
    """Produce spoken-word poetry from word banks and templates.

    Usage::

        gen = LyricGenerator(mood="melancholic")
        verse1 = gen.generate_verse()
        verse2 = gen.generate_verse()
    """

    def __init__(self, mood: str = "melancholic") -> None:
        self.mood = mood
        bank_key = mood if mood in WORD_BANKS else "melancholic"
        self.bank = WORD_BANKS[bank_key]

    # -- word sampling ---------------------------------------------------- #

    def _pick(self, category: str) -> str:
        return random.choice(self.bank[category])

    # -- verb conjugation ------------------------------------------------- #

    @staticmethod
    def _conjugate_3s(verb: str) -> str:
        """Third-person singular: drift → drifts, dissolve → dissolves."""
        if verb.endswith(("s", "sh", "ch", "x", "z")):
            return verb + "es"
        if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
            return verb[:-1] + "ies"
        return verb + "s"

    @staticmethod
    def _conjugate_past(verb: str) -> str:
        """Simple past: drift → drifted, dissolve → dissolved."""
        if verb.endswith("e"):
            return verb + "d"
        if verb.endswith("y") and len(verb) > 1 and verb[-2] not in "aeiou":
            return verb[:-1] + "ied"
        if (
            len(verb) >= 3
            and verb[-1] not in "aeiouwxy"
            and verb[-2] in "aeiou"
            and verb[-3] not in "aeiou"
        ):
            return verb + verb[-1] + "ed"  # e.g. stop → stopped
        return verb + "ed"

    @staticmethod
    def _conjugate_ing(verb: str) -> str:
        """Present participle: drift → drifting, dissolve → dissolving."""
        if verb.endswith("ie"):
            return verb[:-2] + "ying"
        if verb.endswith("e") and not verb.endswith("ee"):
            return verb[:-1] + "ing"
        if (
            len(verb) >= 3
            and verb[-1] not in "aeiouwxy"
            and verb[-2] in "aeiou"
            and verb[-3] not in "aeiou"
        ):
            return verb + verb[-1] + "ing"
        return verb + "ing"

    @staticmethod
    def _pluralise(noun: str) -> str:
        """Naïve English pluralisation."""
        if noun.endswith(("s", "sh", "ch", "x", "z")):
            return noun + "es"
        if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
            return noun[:-1] + "ies"
        return noun + "s"

    def _fill(self, template: str) -> str:
        """Fill a template string with random words."""
        # Avoid re-using the same word in one line
        used: set[str] = set()

        def _sample(cat: str) -> str:
            for _ in range(20):
                w = self._pick(cat)
                if w not in used:
                    used.add(w)
                    return w
            return self._pick(cat)

        result = template

        # Order matters: replace multi-char placeholders before single-char ones
        while "{n_pl}" in result:
            result = result.replace("{n_pl}", self._pluralise(_sample("nouns")), 1)
        while "{v3s}" in result:
            result = result.replace("{v3s}", self._conjugate_3s(_sample("verbs")), 1)
        while "{v_past}" in result:
            result = result.replace("{v_past}", self._conjugate_past(_sample("verbs")), 1)
        while "{v_ing}" in result:
            result = result.replace("{v_ing}", self._conjugate_ing(_sample("verbs")), 1)
        while "{n}" in result:
            result = result.replace("{n}", _sample("nouns"), 1)
        while "{a}" in result:
            result = result.replace("{a}", _sample("adjectives"), 1)
        while "{v}" in result:
            result = result.replace("{v}", _sample("verbs"), 1)
        while "{adv}" in result:
            result = result.replace("{adv}", _sample("adverbs"), 1)
        while "{pp}" in result:
            result = result.replace("{pp}", _sample("prep_phrases"), 1)
        return result

    # -- line generators -------------------------------------------------- #

    def _statement(self) -> str:
        return self._fill(random.choice(SENTENCE_TEMPLATES))

    def _fragment(self) -> str:
        return self._fill(random.choice(FRAGMENT_TEMPLATES))

    # -- verse ------------------------------------------------------------ #

    def generate_verse(self, num_lines: int | None = None) -> str:
        """Generate one verse of poetry.

        Returns a multiline string.
        """
        structure = random.choice(VERSE_STRUCTURES)
        if num_lines and num_lines != len(structure):
            # Trim or extend
            if num_lines < len(structure):
                structure = structure[:num_lines]
            else:
                structure = structure + random.choices(["S", "F"], k=num_lines - len(structure))

        lines: list[str] = []
        for code in structure:
            if code == "S":
                lines.append(self._statement())
            elif code == "F":
                lines.append(self._fragment())
            elif code.startswith("R"):
                idx = int(code[1:]) - 1
                if 0 <= idx < len(lines):
                    lines.append(lines[idx])
                else:
                    lines.append(self._statement())
            elif code == "B":
                lines.append("")
            else:
                lines.append(self._statement())

        return "\n".join(lines)

    def generate_lyrics(self, num_verses: int = 2, lines_per_verse: int = 6) -> list[str]:
        """Generate multiple verses for a full track.

        Returns a list of verse strings.
        """
        return [self.generate_verse(num_lines=lines_per_verse) for _ in range(num_verses)]

    def generate_title(self) -> str:
        """Generate a track title."""
        patterns = [
            lambda: f"{self._pick('adjectives')} {self._pick('nouns')}",
            lambda: f"the {self._pick('nouns')}",
            lambda: f"{self._pick('nouns')} / {self._pick('nouns')}",
            lambda: f"{self._pick('adjectives')} {self._pick('adjectives')}",
            lambda: self._pick("nouns"),
        ]
        return random.choice(patterns)().title()
