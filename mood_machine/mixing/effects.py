"""
Audio effects — reverb, delay, compression, EQ, fades, stereo widening.

All functions operate on numpy arrays.  When ``pedalboard`` is available it is
used for higher-quality processing; otherwise pure-scipy fallbacks are provided.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from mood_machine.synth.core import SAMPLE_RATE

# ---------------------------------------------------------------------------
# Try to import pedalboard for premium effects
# ---------------------------------------------------------------------------

try:
    import pedalboard as _pb

    _HAS_PEDALBOARD = True
except ImportError:
    _HAS_PEDALBOARD = False


# ========================================================================= #
#  Reverb
# ========================================================================= #


def reverb(
    audio: np.ndarray,
    wet: float = 0.35,
    room_size: float = 0.75,
    damping: float = 0.5,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply reverb.  Uses ``pedalboard`` when available, else convolution."""
    if _HAS_PEDALBOARD:
        return _pb_reverb(audio, wet, room_size, damping, sr)
    return _scipy_reverb(audio, wet, room_size, damping, sr)


def _pb_reverb(audio, wet, room_size, damping, sr):
    board = _pb.Pedalboard(
        [
            _pb.Reverb(
                room_size=room_size,
                damping=damping,
                wet_level=wet,
                dry_level=1.0 - wet,
            )
        ]
    )
    # pedalboard needs float32, shape (channels, samples)
    if audio.ndim == 1:
        buf = audio.astype(np.float32)[np.newaxis, :]
    else:
        buf = audio.astype(np.float32).T
    out = board(buf, sr)
    if audio.ndim == 1:
        return out[0].astype(np.float64)
    return out.T.astype(np.float64)


def _scipy_reverb(audio, wet, room_size, damping, sr):
    """Convolution reverb with synthetic impulse response."""
    ir_dur = room_size * 2.5
    ir_len = int(sr * ir_dur)
    t = np.linspace(0, ir_dur, ir_len)

    decay = np.exp(-t * (3.0 / max(room_size, 0.1)))
    ir = np.random.randn(ir_len) * decay

    # Damping → low-pass late reflections
    if damping > 0:
        cutoff = 1500 + (1 - damping) * 10000
        sos = butter(2, cutoff / (sr / 2), btype="low", output="sos")
        ir = sosfilt(sos, ir)

    # Early reflections
    for delay_ms in [11, 23, 37, 53]:
        idx = int(delay_ms * sr / 1000)
        if idx < ir_len:
            ir[idx] += 0.4 * np.exp(-delay_ms / 80)

    ir /= np.max(np.abs(ir)) + 1e-10

    if audio.ndim == 1:
        wet_sig = fftconvolve(audio, ir, mode="full")[: len(audio)]
        mx = np.max(np.abs(wet_sig)) + 1e-10
        wet_sig *= np.max(np.abs(audio)) / mx
        return audio * (1 - wet) + wet_sig * wet
    else:
        out = np.zeros_like(audio)
        for ch in range(audio.shape[1]):
            wet_sig = fftconvolve(audio[:, ch], ir, mode="full")[: len(audio)]
            mx = np.max(np.abs(wet_sig)) + 1e-10
            wet_sig *= np.max(np.abs(audio[:, ch])) / mx
            out[:, ch] = audio[:, ch] * (1 - wet) + wet_sig * wet
        return out


# ========================================================================= #
#  Delay / Echo
# ========================================================================= #


def delay(
    audio: np.ndarray,
    delay_time: float = 0.375,
    feedback: float = 0.35,
    wet: float = 0.25,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Simple feedback delay (mono or stereo)."""
    delay_samples = int(delay_time * sr)
    if audio.ndim == 1:
        return _delay_mono(audio, delay_samples, feedback, wet)
    out = np.copy(audio)
    for ch in range(audio.shape[1]):
        out[:, ch] = _delay_mono(audio[:, ch], delay_samples, feedback, wet)
    return out


def _delay_mono(audio, delay_samples, feedback, wet):
    out = np.copy(audio)
    for tap in range(1, 8):
        gain = (feedback**tap) * wet
        if gain < 0.01:
            break
        offset = delay_samples * tap
        if offset >= len(out):
            break
        end = min(offset + len(audio), len(out))
        out[offset:end] += audio[: end - offset] * gain
    return out


# ========================================================================= #
#  Compression
# ========================================================================= #


def compress(
    audio: np.ndarray,
    threshold_db: float = -18.0,
    ratio: float = 4.0,
    makeup_db: float = 0.0,
    attack_ms: float = 10.0,
    release_ms: float = 100.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Soft-knee compressor with attack/release envelope.

    Attack/release let transients through so the voice keeps punch.
    """
    if audio.ndim == 2:
        out = np.copy(audio)
        for ch in range(audio.shape[1]):
            out[:, ch] = _compress_mono(
                audio[:, ch], threshold_db, ratio, makeup_db, attack_ms, release_ms, sr
            )
        return out
    return _compress_mono(audio, threshold_db, ratio, makeup_db, attack_ms, release_ms, sr)


def _compress_mono(
    audio, threshold_db, ratio, makeup_db, attack_ms=10.0, release_ms=100.0, sr=SAMPLE_RATE
):
    eps = 1e-10
    abs_a = np.abs(audio) + eps
    db = 20 * np.log10(abs_a)

    # Target gain reduction
    target_gr = np.zeros_like(db)
    above = db > threshold_db
    target_gr[above] = (db[above] - threshold_db) * (1.0 - 1.0 / ratio)

    # Smoothed gain reduction with attack/release envelope
    attack_coeff = np.exp(-1.0 / max(attack_ms * sr / 1000, 1))
    release_coeff = np.exp(-1.0 / max(release_ms * sr / 1000, 1))

    smoothed_gr = np.zeros_like(target_gr)
    current = 0.0
    for i in range(len(target_gr)):
        if target_gr[i] > current:
            current = attack_coeff * current + (1 - attack_coeff) * target_gr[i]
        else:
            current = release_coeff * current + (1 - release_coeff) * target_gr[i]
        smoothed_gr[i] = current

    gain = 10 ** (-smoothed_gr / 20)
    out = audio * gain

    # Makeup gain
    if makeup_db != 0:
        out *= 10 ** (makeup_db / 20)

    return out


# ========================================================================= #
#  EQ (simple shelving / parametric)
# ========================================================================= #


def low_shelf(
    audio: np.ndarray,
    gain_db: float,
    freq: float = 200.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Approximate low shelf by blending low-passed content."""
    low = _lowpass(audio, freq, sr)
    g = 10 ** (gain_db / 20) - 1.0
    return audio + low * g


def high_shelf(
    audio: np.ndarray,
    gain_db: float,
    freq: float = 8000.0,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Approximate high shelf."""
    nyq = sr / 2.0
    freq = min(freq, nyq - 1)
    sos = butter(2, freq / nyq, btype="high", output="sos")
    high = (
        sosfilt(sos, audio)
        if audio.ndim == 1
        else np.column_stack([sosfilt(sos, audio[:, ch]) for ch in range(audio.shape[1])])
    )
    g = 10 ** (gain_db / 20) - 1.0
    return audio + high * g


def _lowpass(audio, cutoff, sr, order=2):
    nyq = sr / 2.0
    cutoff = min(cutoff, nyq - 1)
    sos = butter(order, cutoff / nyq, btype="low", output="sos")
    if audio.ndim == 1:
        return sosfilt(sos, audio)
    return np.column_stack([sosfilt(sos, audio[:, ch]) for ch in range(audio.shape[1])])


# ========================================================================= #
#  Fades
# ========================================================================= #


def fade_in(audio: np.ndarray, duration: float = 1.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply a linear fade-in."""
    n = min(int(duration * sr), len(audio) if audio.ndim == 1 else audio.shape[0])
    ramp = np.linspace(0.0, 1.0, n)
    out = np.copy(audio)
    if out.ndim == 1:
        out[:n] *= ramp
    else:
        out[:n] *= ramp[:, np.newaxis]
    return out


def fade_out(audio: np.ndarray, duration: float = 2.0, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Apply a linear fade-out."""
    length = len(audio) if audio.ndim == 1 else audio.shape[0]
    n = min(int(duration * sr), length)
    ramp = np.linspace(1.0, 0.0, n)
    out = np.copy(audio)
    if out.ndim == 1:
        out[-n:] *= ramp
    else:
        out[-n:] *= ramp[:, np.newaxis]
    return out


# ========================================================================= #
#  Stereo widening
# ========================================================================= #


def stereo_widen(audio: np.ndarray, amount: float = 0.4) -> np.ndarray:
    """Widen a stereo signal.  *amount* 0 = mono, 1 = full width."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        return audio
    mid = (audio[:, 0] + audio[:, 1]) / 2
    side = (audio[:, 0] - audio[:, 1]) / 2
    side *= 1.0 + amount
    left = mid + side
    right = mid - side
    return np.column_stack([left, right])


# ========================================================================= #
#  Soft-clip / saturation
# ========================================================================= #


def soft_clip(audio: np.ndarray, drive: float = 1.5) -> np.ndarray:
    """Gentle tape-style saturation via tanh."""
    return np.tanh(audio * drive) / np.tanh(drive)
