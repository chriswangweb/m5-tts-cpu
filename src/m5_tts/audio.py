"""Audio input, output, and prosody helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import lameenc
import numpy as np
import soundfile as sf
import soxr

_RATE_RE = re.compile(r"^([+-])(\d+)%$")
_PITCH_RE = re.compile(r"^([+-])(\d+)Hz$")
_WRITE_FORMATS = {
    ".mp3": ("MP3", "MPEG_LAYER_III"),
    ".wav": ("WAV", "PCM_16"),
    ".flac": ("FLAC", "PCM_16"),
}


def parse_rate(value: str) -> float:
    """Return a speed multiplier from an edge-tts rate string."""
    match = _RATE_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"Invalid rate '{value}'. Expected a value such as +10%.")
    percent = int(match.group(2)) * (1 if match.group(1) == "+" else -1)
    if percent <= -100 or percent > 300:
        raise ValueError("rate must be greater than -100% and at most +300%")
    return 1.0 + percent / 100.0


def parse_volume(value: str) -> float:
    """Return a linear gain from an edge-tts volume string."""
    match = _RATE_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"Invalid volume '{value}'. Expected a value such as +10%.")
    percent = int(match.group(2)) * (1 if match.group(1) == "+" else -1)
    if percent < -100 or percent > 400:
        raise ValueError("volume must be between -100% and +400%")
    return 1.0 + percent / 100.0


def parse_pitch(value: str) -> float:
    """Return a relative pitch offset in Hz from an edge-tts pitch string."""
    match = _PITCH_RE.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError(f"Invalid pitch '{value}'. Expected a value such as +20Hz.")
    return int(match.group(2)) * (1 if match.group(1) == "+" else -1)


def read_reference(
    path: str | Path, sample_rate: int = 24000
) -> tuple[np.ndarray, int, float]:
    """Read, mono-convert, resample, normalize, and trim a reference recording."""
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Reference audio does not exist: {path}")
    try:
        audio, source_rate = sf.read(path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot read reference audio: {path}") from error
    duration = len(audio) / source_rate if source_rate else 0.0
    if not 0.5 <= duration <= 30:
        raise ValueError("Reference audio must be between 0.5 and 30 seconds")
    if not audio.size or not np.isfinite(audio).all():
        raise ValueError("Reference audio is empty or contains invalid samples")

    mono = audio.mean(axis=1, dtype=np.float32)
    peak = float(np.max(np.abs(mono)))
    if peak < 1e-6:
        raise ValueError("Reference audio is silent")
    if source_rate != sample_rate:
        mono = soxr.resample(mono, source_rate, sample_rate, quality="HQ").astype(
            np.float32, copy=False
        )
    mono = mono / (float(np.max(np.abs(mono))) + 1e-8)
    threshold = 0.02 if len(mono) > 10 * sample_rate else 0.015
    speech = np.flatnonzero(np.abs(mono) > threshold)
    if not len(speech):
        raise ValueError(
            "Reference audio contains no speech above the silence threshold"
        )
    cuts = np.flatnonzero(np.diff(speech) > int(0.15 * sample_rate))
    starts = np.r_[speech[0], speech[cuts + 1]]
    final_end = (
        speech[-1] + 1
        if len(mono) - speech[-1] - 1 >= int(0.15 * sample_rate)
        else len(mono)
    )
    ends = np.r_[speech[cuts] + 1, final_end]
    padding = 1200
    trimmed = np.concatenate(
        [
            mono[max(0, start - padding) : min(len(mono), end + padding)]
            for start, end in zip(starts, ends)
        ]
    )
    return np.ascontiguousarray(trimmed, dtype=np.float32), sample_rate, duration


def _hann(length: int) -> np.ndarray:
    return np.hanning(length + 2)[1:-1].astype(np.float32)


def time_stretch(
    audio: np.ndarray, rate: float, frame_length: int = 2048
) -> np.ndarray:
    """Approximate pitch-preserving time scaling with bounded WSOLA search."""
    audio = np.asarray(audio, dtype=np.float32)
    if rate == 1.0 or len(audio) < frame_length * 2:
        return audio.copy()
    hop = frame_length // 4
    overlap = frame_length - hop
    output_length = max(frame_length, round(len(audio) / rate))
    output = np.zeros(output_length + frame_length, dtype=np.float32)
    weights = np.zeros_like(output)
    window = _hann(frame_length)
    source_start = 0
    target_start = 0
    search_radius = 160

    while target_start < output_length:
        nominal = round(target_start * rate)
        low = max(0, nominal - search_radius)
        high = min(max(0, len(audio) - frame_length), nominal + search_radius)
        chosen = min(max(nominal, 0), max(0, len(audio) - frame_length))
        if target_start and high > low:
            previous = audio[
                source_start + hop : min(len(audio), source_start + hop + overlap)
            ]
            best_score = -math.inf
            if len(previous):
                for candidate in range(low, high + 1, 2):
                    current = audio[candidate : candidate + len(previous)]
                    if len(current) != len(previous):
                        continue
                    score = float(np.dot(previous, current))
                    if score > best_score:
                        best_score = score
                        chosen = candidate

        segment = audio[chosen : chosen + frame_length]
        if len(segment) < frame_length:
            segment = np.pad(segment, (0, frame_length - len(segment)))
        output[target_start : target_start + frame_length] += segment * window
        weights[target_start : target_start + frame_length] += window
        source_start = chosen
        target_start += hop

    output = output[:output_length]
    weights = weights[:output_length]
    nonzero = weights > 1e-6
    output[nonzero] /= weights[nonzero]
    return np.ascontiguousarray(output, dtype=np.float32)


def shift_pitch(audio: np.ndarray, sample_rate: int, offset_hz: float) -> np.ndarray:
    """Approximate an absolute Hz pitch offset around a 200 Hz reference pitch."""
    if not offset_hz:
        return np.asarray(audio, dtype=np.float32).copy()
    # shortcut: a fixed 200 Hz reference, upgrade if the model exposes a real F0 control.
    ratio = max(0.5, min(2.0, (200.0 + offset_hz) / 200.0))
    shifted_rate = max(1, round(sample_rate * ratio))
    shifted = soxr.resample(audio, sample_rate, shifted_rate, quality="HQ")
    return time_stretch(shifted.astype(np.float32, copy=False), 1.0 / ratio)


def apply_prosody(
    audio: np.ndarray,
    sample_rate: int,
    *,
    rate: float = 1.0,
    volume: float = 1.0,
    pitch_hz: float = 0.0,
) -> np.ndarray:
    """Apply rate, pitch, and volume in a stable order."""
    result = np.asarray(audio, dtype=np.float32)
    if rate != 1.0:
        result = time_stretch(result, rate)
    if pitch_hz:
        result = shift_pitch(result, sample_rate, pitch_hz)
    if volume != 1.0:
        result = result * volume
    if not np.isfinite(result).all():
        raise ValueError("Prosody processing produced invalid audio")
    return np.clip(np.ascontiguousarray(result, dtype=np.float32), -1.0, 1.0)


def output_path(path: str | bytes | Path) -> Path:
    if isinstance(path, bytes):
        path = path.decode()
    result = Path(path).expanduser()
    if not result.suffix:
        result = result.with_suffix(".mp3")
    if result.suffix.lower() not in _WRITE_FORMATS:
        raise ValueError("Output extension must be .mp3, .wav, or .flac")
    return result


def write_audio(path: str | bytes | Path, audio: np.ndarray, sample_rate: int) -> Path:
    """Write final audio without requiring ffmpeg."""
    target = output_path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fmt, subtype = _WRITE_FORMATS[target.suffix.lower()]
    sf.write(
        target,
        np.asarray(audio, dtype=np.float32),
        sample_rate,
        format=fmt,
        subtype=subtype,
    )
    return target


def mp3_chunks(audio_chunks: Iterable[np.ndarray], sample_rate: int) -> Iterator[bytes]:
    """Encode float32 PCM chunks into one streamable MP3."""
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(48)
    encoder.set_in_sample_rate(sample_rate)
    encoder.set_channels(1)
    encoder.set_quality(2)
    for chunk in audio_chunks:
        pcm = np.clip(np.asarray(chunk, dtype=np.float32), -1.0, 1.0)
        encoded = encoder.encode((pcm * 32767.0).astype(np.int16).tobytes())
        if encoded:
            yield encoded
    final = encoder.flush()
    if final:
        yield final
