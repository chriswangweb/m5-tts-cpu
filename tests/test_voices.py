import hashlib
import warnings
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from m5_tts.exceptions import VoiceError, VoiceFormatError, VoiceNotFoundError
from m5_tts.voices import (
    create_voice,
    delete_voice,
    get_voice,
    list_voice_profiles,
    rename_voice,
)


class FakeEncoder:
    sample_rate = 24000
    codec_identity = "codec-test"

    def encode_reference(self, audio):
        assert np.isfinite(audio).all()
        return np.tile(np.arange(16, dtype=np.int64), (6, 1))


@pytest.fixture
def voice_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("M5_TTS_HOME", str(home))
    monkeypatch.setattr(
        "m5_tts.voices.get_reference_encoder", lambda **kwargs: FakeEncoder()
    )
    return home


def make_reference(path: Path):
    sample_rate = 24000
    time = np.arange(sample_rate, dtype=np.float32) / sample_rate
    audio = 0.2 * np.sin(2 * np.pi * 220 * time)
    sf.write(path, audio, sample_rate)


def test_voice_lifecycle(voice_home, tmp_path):
    reference = tmp_path / "reference.wav"
    make_reference(reference)
    profile = create_voice("我的声音", reference, "测试参考文字")
    assert profile.frames == 6
    assert get_voice("我的声音").reference_text == "测试参考文字"
    assert [item.name for item in list_voice_profiles()] == ["我的声音"]

    renamed = rename_voice("我的声音", "新名字")
    assert renamed.name == "新名字"
    with pytest.raises(VoiceNotFoundError):
        get_voice("我的声音")
    assert get_voice("新名字").name == "新名字"

    with pytest.raises(VoiceError):
        create_voice("新名字", reference, "另一个文字")
    create_voice("新名字", reference, "另一个文字", overwrite=True)
    assert get_voice("新名字").reference_text == "另一个文字"

    delete_voice("新名字")
    with pytest.raises(VoiceNotFoundError):
        get_voice("新名字")


def test_corrupt_profile_is_reported(voice_home):
    folder = voice_home / "voices"
    folder.mkdir(parents=True)
    digest = hashlib.sha256(b"broken").hexdigest()[:20]
    corrupt = folder / f"{digest}.m5voice"
    corrupt.write_bytes(b"not a zip")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert list_voice_profiles() == []
    assert caught
    with pytest.raises(VoiceFormatError):
        get_voice("broken")


def test_voice_artifact_does_not_store_reference_audio(voice_home, tmp_path):
    reference = tmp_path / "reference.wav"
    make_reference(reference)
    create_voice("private", reference, "测试")
    artifacts = list((voice_home / "voices").glob("*.m5voice"))
    assert len(artifacts) == 1
    assert reference.read_bytes() not in artifacts[0].read_bytes()
