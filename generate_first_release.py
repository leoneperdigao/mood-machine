#!/usr/bin/env python3
"""One-off script to generate the first release track."""

from mood_machine.config import build_config
from mood_machine.pipeline import MoodMachinePipeline

LYRICS = """They told us it would get better. They said that shit with a straight face, standing under fluorescent lights, smiling like they meant it. But the truth is nobody meant a damn thing. We just kept nodding, kept swallowing the pills they dressed up as promises. And the morning kept coming whether we asked for it or not. That is the trick, isn't it? The world doesn't stop just because you figured out the joke. It keeps spinning, keeps grinding, keeps feeding you the same bullshit breakfast with a different name.

I used to believe in something. I can't even remember what it was now. Some half-baked idea about meaning, about connection, about finding your frequency in all this noise. What a load of crap. The signal was never there. It was just static all along, and we were too desperate to admit we were listening to nothing. We built cathedrals out of dead air and called it hope. We held on to people who were already gone and called it love. And now here we are, standing in the wreckage, wondering why it all feels so goddamn familiar.

The clocks don't work anymore. Not because they're broken, but because time stopped giving a shit about us the same way we stopped giving a shit about each other. Every conversation is a funeral. Every goodbye is a rehearsal for the one that actually sticks. And somewhere between the first drink and the last cigarette, you realise that nobody is coming to save you. Nobody was ever coming. That whole rescue fantasy was just another lie we told ourselves to make it through the night. And the night, the night just keeps getting longer.

So here we are at the beginning of the end. Or maybe the end of the beginning. It doesn't matter anymore. The tape is running out, the room is getting cold, and the only honest thing left is this: we were here, we tried, and it wasn't enough. It was never going to be enough. And that is not tragedy. That is just the truth, sitting there in the corner, smoking, waiting for you to finally look it in the eye."""

config = build_config(
    mood="ethereal",
    bpm=73,
    seed=2026,
    vocal_engine="edge-tts",
    vocal_text=LYRICS,
    extra_overrides={"release": True, "voice": "headache"},
)

pipeline = MoodMachinePipeline(config)
result = pipeline.generate()

print("\n-- Result --")
for key in ("output_path", "mp3_path", "release_zip", "release_metadata", "lyrics_path"):
    if key in result:
        print(f"  {key}: {result[key]}")
