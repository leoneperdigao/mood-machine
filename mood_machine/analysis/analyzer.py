"""
Core audio feature extraction — produce a :class:`TrackProfile` from any audio file.

Extracts tempo, frequency balance, spectral shape, dynamics, stereo width,
rhythm density, and timbral characteristics.  All heavy lifting is done by
``librosa`` (spectral / beat features) and ``scipy`` (bandpass filtering).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from mood_machine.synth.core import SAMPLE_RATE

# ========================================================================= #
#  Data model
# ========================================================================= #


@dataclass
class TrackProfile:
    """Complete sonic fingerprint of a track."""

    # Identity
    filepath: str = ""
    duration_seconds: float = 0.0
    sample_rate: int = SAMPLE_RATE

    # Tempo & Rhythm
    bpm: float = 0.0
    bpm_confidence: float = 0.0
    onset_rate: float = 0.0  # onsets per second
    onset_strength_mean: float = 0.0
    onset_strength_std: float = 0.0
    beat_regularity: float = 0.0  # 0-1, how consistent inter-beat intervals are

    # Frequency Balance — RMS energy (dBFS) per band
    energy_sub: float = -100.0  # 20-80 Hz
    energy_low: float = -100.0  # 80-250 Hz
    energy_low_mid: float = -100.0  # 250-500 Hz
    energy_mid: float = -100.0  # 500-2000 Hz
    energy_high_mid: float = -100.0  # 2000-6000 Hz
    energy_high: float = -100.0  # 6000-16000 Hz

    # Spectral Shape
    spectral_centroid_mean: float = 0.0  # Hz — brightness
    spectral_centroid_std: float = 0.0
    spectral_rolloff_mean: float = 0.0  # Hz — where 85% energy sits
    spectral_bandwidth_mean: float = 0.0  # Hz — frequency spread
    spectral_flatness_mean: float = 0.0  # 0-1, tonal vs noisy

    # Dynamics
    rms_mean_db: float = -100.0  # dBFS
    rms_std_db: float = 0.0
    peak_db: float = -100.0  # dBFS
    crest_factor_db: float = 0.0  # peak-to-RMS in dB
    dynamic_range_db: float = 0.0  # 90th - 10th percentile of frame RMS

    # Stereo Field
    stereo_width_mean: float = 0.0  # 0-1 (mid/side ratio)
    stereo_width_std: float = 0.0
    lr_balance_db: float = 0.0  # left-right imbalance

    # Rhythm Detail
    drum_density: float = 0.0  # estimated events per bar
    transient_sharpness: float = 0.0  # percussiveness of onsets

    # Timbre (average MFCCs)
    mfcc_means: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialise to a plain dict."""
        return asdict(self)


# ========================================================================= #
#  Audio loading
# ========================================================================= #


def load_audio(
    path: str | Path,
    sr: int = SAMPLE_RATE,
    mono: bool = False,
) -> tuple[np.ndarray, int]:
    """Load an audio file (WAV, MP3, FLAC, etc.) as a float64 numpy array.

    Returns ``(audio, sample_rate)``.
    - *audio* is float64 in ``[-1, 1]``, shape ``(N,)`` for mono or ``(N, 2)`` for stereo.
    - If *mono* is True, stereo is downmixed to mono.

    Uses pydub for file format handling (supports anything ffmpeg supports).
    """
    from pydub import AudioSegment

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    ext = path.suffix.lower().lstrip(".")
    if ext == "wav":
        seg = AudioSegment.from_wav(str(path))
    elif ext == "mp3":
        seg = AudioSegment.from_mp3(str(path))
    elif ext == "flac":
        seg = AudioSegment.from_file(str(path), format="flac")
    else:
        seg = AudioSegment.from_file(str(path))

    # Resample if needed
    if seg.frame_rate != sr:
        seg = seg.set_frame_rate(sr)

    samples = np.array(seg.get_array_of_samples(), dtype=np.float64)
    # Normalise to [-1, 1]
    max_val = 2 ** (seg.sample_width * 8 - 1)
    samples /= max_val

    if seg.channels == 2:
        samples = samples.reshape(-1, 2)
        if mono:
            samples = samples.mean(axis=1)
    elif seg.channels > 2:
        samples = samples.reshape(-1, seg.channels)
        if mono:
            samples = samples.mean(axis=1)

    return samples, sr


# ========================================================================= #
#  Internal helpers
# ========================================================================= #


def _db(val: float) -> float:
    """Linear amplitude to dBFS."""
    return 20.0 * np.log10(val + 1e-10)


def _rms(audio: np.ndarray) -> float:
    """Root-mean-square of a 1-D signal."""
    return float(np.sqrt(np.mean(audio**2)))


def _bandpass(
    audio: np.ndarray, low: float, high: float, sr: int = SAMPLE_RATE, order: int = 3
) -> np.ndarray:
    """Butterworth bandpass filter."""
    nyq = sr / 2.0
    low_n = max(low / nyq, 1e-5)
    high_n = min(high / nyq, 0.9999)
    if low_n >= high_n:
        return np.zeros_like(audio)
    sos = butter(order, [low_n, high_n], btype="band", output="sos")
    return sosfilt(sos, audio)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    """Ensure audio is mono."""
    if audio.ndim == 2:
        return audio.mean(axis=1)
    return audio


# ========================================================================= #
#  Feature extraction
# ========================================================================= #


def _extract_tempo(mono: np.ndarray, sr: int) -> dict:
    """Extract BPM, beat regularity, onset rate, and onset strength."""
    import librosa

    # BPM detection — hint at trip-hop range
    tempo, beat_frames = librosa.beat.beat_track(y=mono, sr=sr, start_bpm=80)
    bpm = float(np.atleast_1d(tempo)[0])

    # If BPM is unreasonably high, halve it (common with sparse beats)
    if bpm > 140:
        bpm /= 2.0

    # Beat regularity: how consistent are inter-beat intervals?
    beat_times = librosa.frames_to_time(beat_frames, sr=sr)
    if len(beat_times) > 2:
        ibis = np.diff(beat_times)  # inter-beat intervals
        regularity = 1.0 - float(np.std(ibis) / (np.mean(ibis) + 1e-10))
        regularity = max(0.0, min(1.0, regularity))
    else:
        regularity = 0.0

    # BPM confidence: use beat strength
    if len(beat_frames) > 0:
        onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
        beat_strengths = onset_env[beat_frames[beat_frames < len(onset_env)]]
        confidence = float(np.mean(beat_strengths) / (np.max(onset_env) + 1e-10))
    else:
        confidence = 0.0

    # Onset rate and strength
    onset_frames = librosa.onset.onset_detect(y=mono, sr=sr)
    duration = len(mono) / sr
    onset_rate = len(onset_frames) / duration if duration > 0 else 0.0

    onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
    onset_mean = float(np.mean(onset_env))
    onset_std = float(np.std(onset_env))

    return {
        "bpm": bpm,
        "bpm_confidence": confidence,
        "beat_regularity": regularity,
        "onset_rate": onset_rate,
        "onset_strength_mean": onset_mean,
        "onset_strength_std": onset_std,
    }


def _extract_frequency_balance(mono: np.ndarray, sr: int) -> dict:
    """Extract energy in 6 frequency bands."""
    bands = {
        "energy_sub": (20, 80),
        "energy_low": (80, 250),
        "energy_low_mid": (250, 500),
        "energy_mid": (500, 2000),
        "energy_high_mid": (2000, 6000),
        "energy_high": (6000, min(16000, sr // 2 - 1)),
    }

    result = {}
    for name, (lo, hi) in bands.items():
        if lo >= sr // 2:
            result[name] = -100.0
            continue
        hi = min(hi, sr // 2 - 1)
        filtered = _bandpass(mono, lo, hi, sr)
        rms = _rms(filtered)
        result[name] = _db(rms)

    return result


def _extract_spectral_features(mono: np.ndarray, sr: int) -> dict:
    """Extract spectral centroid, rolloff, bandwidth, and flatness."""
    import librosa

    centroid = librosa.feature.spectral_centroid(y=mono, sr=sr)[0]
    rolloff = librosa.feature.spectral_rolloff(y=mono, sr=sr)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=mono, sr=sr)[0]
    flatness = librosa.feature.spectral_flatness(y=mono)[0]

    return {
        "spectral_centroid_mean": float(np.mean(centroid)),
        "spectral_centroid_std": float(np.std(centroid)),
        "spectral_rolloff_mean": float(np.mean(rolloff)),
        "spectral_bandwidth_mean": float(np.mean(bandwidth)),
        "spectral_flatness_mean": float(np.mean(flatness)),
    }


def _extract_dynamics(mono: np.ndarray, sr: int) -> dict:
    """Extract RMS, peak, crest factor, and dynamic range."""
    import librosa

    # Frame-level RMS
    rms_frames = librosa.feature.rms(y=mono, frame_length=2048, hop_length=512)[0]

    # Filter out near-silent frames for more meaningful stats
    active_threshold = np.max(rms_frames) * 0.01
    active_rms = rms_frames[rms_frames > active_threshold]
    if len(active_rms) == 0:
        active_rms = rms_frames

    rms_db_values = 20.0 * np.log10(active_rms + 1e-10)
    rms_mean = float(np.mean(active_rms))
    rms_mean_db = _db(rms_mean)
    rms_std_db = float(np.std(rms_db_values))

    peak = float(np.max(np.abs(mono)))
    peak_db = _db(peak)

    crest = peak_db - rms_mean_db

    # Dynamic range: difference between loud and quiet passages
    p90 = float(np.percentile(rms_db_values, 90))
    p10 = float(np.percentile(rms_db_values, 10))
    dynamic_range = p90 - p10

    return {
        "rms_mean_db": rms_mean_db,
        "rms_std_db": rms_std_db,
        "peak_db": peak_db,
        "crest_factor_db": crest,
        "dynamic_range_db": dynamic_range,
    }


def _extract_stereo(audio: np.ndarray, sr: int) -> dict:
    """Extract stereo width and L/R balance."""
    if audio.ndim != 2 or audio.shape[1] != 2:
        return {
            "stereo_width_mean": 0.0,
            "stereo_width_std": 0.0,
            "lr_balance_db": 0.0,
        }

    left = audio[:, 0]
    right = audio[:, 1]

    # Mid-side decomposition
    mid = (left + right) / 2.0
    side = (left - right) / 2.0

    mid_rms = _rms(mid)
    side_rms = _rms(side)

    # Stereo width: ratio of side to total energy
    total_rms = mid_rms + side_rms
    if total_rms < 1e-10:
        width = 0.0
    else:
        width = side_rms / total_rms

    # Frame-based width for std calculation
    frame_size = 2048
    n_frames = len(mid) // frame_size
    widths = []
    for i in range(n_frames):
        m = mid[i * frame_size : (i + 1) * frame_size]
        s = side[i * frame_size : (i + 1) * frame_size]
        m_rms = _rms(m)
        s_rms = _rms(s)
        t = m_rms + s_rms
        widths.append(s_rms / t if t > 1e-10 else 0.0)

    width_std = float(np.std(widths)) if widths else 0.0

    # L/R balance
    lr_bal = _db(_rms(left)) - _db(_rms(right)) if _rms(right) > 1e-10 else 0.0

    return {
        "stereo_width_mean": width,
        "stereo_width_std": width_std,
        "lr_balance_db": lr_bal,
    }


def _extract_rhythm_detail(mono: np.ndarray, sr: int, bpm: float) -> dict:
    """Extract drum density and transient sharpness."""
    import librosa

    onset_env = librosa.onset.onset_strength(y=mono, sr=sr)
    onset_frames = librosa.onset.onset_detect(y=mono, sr=sr, onset_envelope=onset_env)

    duration = len(mono) / sr
    if bpm > 0 and duration > 0:
        bars = duration / (4 * 60.0 / bpm)
        drum_density = len(onset_frames) / bars if bars > 0 else 0.0
    else:
        drum_density = 0.0

    # Transient sharpness: ratio of peak onset strength to mean
    if len(onset_env) > 0 and np.mean(onset_env) > 1e-10:
        sharpness = float(np.max(onset_env) / np.mean(onset_env))
    else:
        sharpness = 0.0

    return {
        "drum_density": drum_density,
        "transient_sharpness": sharpness,
    }


def _extract_mfcc(mono: np.ndarray, sr: int) -> dict:
    """Extract mean MFCC coefficients for timbral characterisation."""
    import librosa

    mfccs = librosa.feature.mfcc(y=mono, sr=sr, n_mfcc=13)
    mfcc_means = [float(m) for m in np.mean(mfccs, axis=1)]

    return {"mfcc_means": mfcc_means}


# ========================================================================= #
#  Public API
# ========================================================================= #


def analyze_track(path: str | Path, sr: int = SAMPLE_RATE) -> TrackProfile:
    """Run the full analysis pipeline on an audio file.

    Returns a :class:`TrackProfile` with all metrics populated.
    """
    audio, sr = load_audio(path, sr=sr)
    mono = _to_mono(audio)

    duration = len(mono) / sr

    # Run all extractors
    tempo = _extract_tempo(mono, sr)
    freq = _extract_frequency_balance(mono, sr)
    spectral = _extract_spectral_features(mono, sr)
    dynamics = _extract_dynamics(mono, sr)
    stereo = _extract_stereo(audio, sr)
    rhythm = _extract_rhythm_detail(mono, sr, tempo["bpm"])
    mfcc = _extract_mfcc(mono, sr)

    return TrackProfile(
        filepath=str(path),
        duration_seconds=duration,
        sample_rate=sr,
        **tempo,
        **freq,
        **spectral,
        **dynamics,
        **stereo,
        **rhythm,
        **mfcc,
    )


def analyze_batch(paths: list[str | Path], sr: int = SAMPLE_RATE) -> list[TrackProfile]:
    """Analyse multiple tracks and return their profiles.

    Useful for building an average reference profile from several tracks.
    """
    return [analyze_track(p, sr=sr) for p in paths]
