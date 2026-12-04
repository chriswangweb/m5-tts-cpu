from pathlib import Path

import numpy as np
import soundfile as sf

from m5_tts.audio import (
    apply_prosody,
    mp3_chunks,
    parse_pitch,
    parse_rate,
    parse_volume,
    time_stretch,
    write_audio,
)


def sine(seconds=1.0, frequency=440.0, sample_rate=24000):
    time = np.arange(int(seconds * sample_rate), dtype=np.float32) / sample_rate
    return (0.2 * np.sin(2 * np.pi * frequency * time)).astype(np.float32)


def dominant_frequency(audio, sample_rate=24000):
    spectrum = np.abs(np.fft.rfft(audio))
    return np.argmax(spectrum) * sample_rate / len(audio)


def test_edge_parameter_parsing():
    assert parse_rate("+10%") == 1.1
    assert parse_rate("-25%") == 0.75
    assert parse_volume("-50%") == 0.5
    assert parse_pitch("+20Hz") == 20
    assert parse_pitch("-5Hz") == -5


def test_time_stretch_changes_duration_and_preserves_tone():
    audio = sine(1.0)
    stretched = time_stretch(audio, 1.2)
    assert abs(len(stretched) - 20000) <= 64
    assert abs(dominant_frequency(stretched) - 440) < 15


def test_prosody_output_is_finite_and_clipped():
    result = apply_prosody(
        sine(0.5),
        24000,
        rate=1.05,
        volume=1.5,
        pitch_hz=10,
    )
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    assert np.max(np.abs(result)) <= 1.0


def test_mp3_and_wav_output(tmp_path: Path):
    audio = sine(0.25)
    chunks = b"".join(
        mp3_chunks(
            (audio[index : index + 1200] for index in range(0, len(audio), 1200)), 24000
        )
    )
    assert chunks.startswith(b"\xff")
    mp3 = tmp_path / "test.mp3"
    mp3.write_bytes(chunks)
    assert sf.info(mp3).samplerate == 24000

    wav = write_audio(tmp_path / "test.wav", audio, 24000)
    info = sf.info(wav)
    assert info.samplerate == 24000
    assert info.channels == 1
