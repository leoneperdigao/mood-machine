"""
Core audio synthesis primitives.

Everything operates on **mono float64 numpy arrays** in the range [-1, 1]
at a fixed sample rate (default 44 100 Hz).  Higher-level modules in this
package build on these primitives.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SAMPLE_RATE: int = 44_100

# MIDI / pitch helpers
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_ENHARMONIC = {"Db": "C#", "Eb": "D#", "Fb": "E", "Gb": "F#", "Ab": "G#",
               "Bb": "A#", "Cb": "B"}

# ---------------------------------------------------------------------------
# Pitch
# ---------------------------------------------------------------------------


def note_to_midi(name: str) -> int:
    """Convert a note name like ``'A3'``, ``'C#4'``, ``'Bb2'`` to a MIDI number.

    Convention: C4 = 60, A4 = 69.
    """
    # Separate note part and octave
    if len(name) >= 3 and name[1] in "#b":
        note_part = name[:2]
        octave = int(name[2:])
    else:
        note_part = name[0]
        octave = int(name[1:])

    note_part = _ENHARMONIC.get(note_part, note_part)
    semitone = _NOTE_NAMES.index(note_part)
    return (octave + 1) * 12 + semitone


def midi_to_freq(midi_note: int | float) -> float:
    """Convert a MIDI note number to frequency (Hz).  A4 = 69 → 440 Hz."""
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def note_freq(name: str) -> float:
    """Shortcut: note name → frequency."""
    return midi_to_freq(note_to_midi(name))


# ---------------------------------------------------------------------------
# Oscillators
# ---------------------------------------------------------------------------


def sine(freq: float, duration: float, sr: int = SAMPLE_RATE,
         phase: float = 0.0) -> np.ndarray:
    """Pure sine wave."""
    t = np.arange(int(sr * duration)) / sr
    return np.sin(2 * np.pi * freq * t + phase)


def saw(freq: float, duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited-ish sawtooth (additive, 20 harmonics)."""
    t = np.arange(int(sr * duration)) / sr
    out = np.zeros_like(t)
    for k in range(1, 21):
        if k * freq > sr / 2:
            break
        out += ((-1) ** (k + 1)) / k * np.sin(2 * np.pi * k * freq * t)
    out *= 2 / np.pi
    return out


def triangle(freq: float, duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited triangle (additive, odd harmonics)."""
    t = np.arange(int(sr * duration)) / sr
    out = np.zeros_like(t)
    for k in range(0, 10):
        n = 2 * k + 1
        if n * freq > sr / 2:
            break
        out += ((-1) ** k) / (n * n) * np.sin(2 * np.pi * n * freq * t)
    out *= 8 / (np.pi ** 2)
    return out


def square(freq: float, duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited square (additive, odd harmonics)."""
    t = np.arange(int(sr * duration)) / sr
    out = np.zeros_like(t)
    for k in range(0, 15):
        n = 2 * k + 1
        if n * freq > sr / 2:
            break
        out += (1.0 / n) * np.sin(2 * np.pi * n * freq * t)
    out *= 4 / np.pi
    return out


def noise(duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """White noise in [-1, 1]."""
    return np.random.uniform(-1.0, 1.0, int(sr * duration))


def noise_gaussian(duration: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Gaussian white noise (not clipped)."""
    return np.random.randn(int(sr * duration))


# ---------------------------------------------------------------------------
# Envelopes
# ---------------------------------------------------------------------------


def adsr(length: int, attack: float, decay: float, sustain: float,
         release: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Generate an ADSR envelope of *length* samples.

    *attack*, *decay*, *release* are in **seconds**; *sustain* is a level [0, 1].
    """
    a_samples = int(attack * sr)
    d_samples = int(decay * sr)
    r_samples = int(release * sr)
    s_samples = max(0, length - a_samples - d_samples - r_samples)

    a = np.linspace(0.0, 1.0, a_samples, endpoint=False)
    d = np.linspace(1.0, sustain, d_samples, endpoint=False)
    s = np.full(s_samples, sustain)
    r = np.linspace(sustain, 0.0, r_samples, endpoint=True)

    env = np.concatenate([a, d, s, r])
    # Adjust to exact length
    if len(env) < length:
        env = np.pad(env, (0, length - len(env)))
    return env[:length]


def exp_decay(length: int, rate: float = 10.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Exponential decay from 1 → ~0."""
    t = np.arange(length) / sr
    return np.exp(-t * rate)


def linear_fade(length: int, fade_in: bool = True) -> np.ndarray:
    """Linear ramp 0→1 (fade_in) or 1→0."""
    ramp = np.linspace(0.0, 1.0, length)
    return ramp if fade_in else ramp[::-1]


# ---------------------------------------------------------------------------
# Filters (scipy wrappers)
# ---------------------------------------------------------------------------


def lowpass(audio: np.ndarray, cutoff: float, sr: int = SAMPLE_RATE,
            order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    cutoff = min(cutoff, nyq - 1)
    sos = butter(order, cutoff / nyq, btype="low", output="sos")
    return sosfilt(sos, audio)


def highpass(audio: np.ndarray, cutoff: float, sr: int = SAMPLE_RATE,
             order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    cutoff = max(cutoff, 1.0)
    sos = butter(order, cutoff / nyq, btype="high", output="sos")
    return sosfilt(sos, audio)


def bandpass(audio: np.ndarray, low: float, high: float,
             sr: int = SAMPLE_RATE, order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    sos = butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sosfilt(sos, audio)


# ---------------------------------------------------------------------------
# Audio utilities
# ---------------------------------------------------------------------------


def normalize(audio: np.ndarray, peak: float = 1.0) -> np.ndarray:
    """Peak-normalise to ±*peak*."""
    mx = np.max(np.abs(audio))
    if mx < 1e-10:
        return audio
    return audio * (peak / mx)


def db_to_gain(db: float) -> float:
    return 10.0 ** (db / 20.0)


def mix_arrays(*arrays: np.ndarray) -> np.ndarray:
    """Sum arrays of potentially different lengths (zero-padded)."""
    max_len = max(len(a) for a in arrays)
    out = np.zeros(max_len, dtype=np.float64)
    for a in arrays:
        out[: len(a)] += a
    return out


def pad_to_length(audio: np.ndarray, length: int) -> np.ndarray:
    """Zero-pad or truncate *audio* to exactly *length* samples."""
    if len(audio) >= length:
        return audio[:length]
    return np.pad(audio, (0, length - len(audio)))


def place_audio(target: np.ndarray, source: np.ndarray,
                offset: int) -> None:
    """Add *source* into *target* starting at sample *offset* (in-place)."""
    end = min(offset + len(source), len(target))
    src_len = end - offset
    if src_len > 0:
        target[offset: end] += source[:src_len]


def pan_stereo(mono: np.ndarray, pan: float = 0.0) -> np.ndarray:
    """Convert mono to stereo with equal-power panning.

    *pan*: -1.0 = hard left, 0.0 = centre, 1.0 = hard right.
    Returns shape ``(N, 2)``.
    """
    angle = (pan + 1.0) / 2.0 * (np.pi / 2.0)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.column_stack([left, right])


def stereo_mix(*stereo_arrays: np.ndarray) -> np.ndarray:
    """Sum stereo (N, 2) arrays of different lengths."""
    max_len = max(a.shape[0] for a in stereo_arrays)
    out = np.zeros((max_len, 2), dtype=np.float64)
    for a in stereo_arrays:
        out[: a.shape[0]] += a
    return out


def numpy_to_pydub(audio: np.ndarray, sr: int = SAMPLE_RATE):
    """Convert a numpy array (mono or stereo) to a pydub ``AudioSegment``."""
    from pydub import AudioSegment

    if audio.ndim == 1:
        channels = 1
        data = audio
    else:
        channels = audio.shape[1]
        data = audio.flatten(order="C")  # interleave L R L R …

    # Clip and convert to int16
    data = np.clip(data, -1.0, 1.0)
    pcm = (data * 32767).astype(np.int16)

    return AudioSegment(
        pcm.tobytes(),
        frame_rate=sr,
        sample_width=2,
        channels=channels,
    )


def pydub_to_numpy(segment) -> np.ndarray:
    """Convert a pydub ``AudioSegment`` to a float64 numpy array."""
    samples = np.array(segment.get_array_of_samples(), dtype=np.float64)
    samples /= 32768.0
    if segment.channels == 2:
        samples = samples.reshape(-1, 2)
    return samples
