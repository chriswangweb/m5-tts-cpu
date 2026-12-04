import asyncio

import numpy as np
import pytest
import soundfile as sf

from m5_tts.exceptions import UnsupportedOptionError, VoiceFormatError
from m5_tts.voices import VoiceProfile


class FakeEngine:
    sample_rate = 24000
    codec_identity = "codec-test"

    def __init__(self):
        self.stats = {}

    def infer(self, text, prompt, prompt_text, **kwargs):
        self.stats = {"frames": 10, "audio_s": 0.5, "status": "complete", "text": text}
        return np.linspace(-0.1, 0.1, 12000, dtype=np.float32)

    def generate(self, text, prompt, prompt_text, **kwargs):
        self.stats = {"frames": 10, "audio_s": 0.5, "status": "complete"}
        yield np.linspace(-0.1, 0.1, 12000, dtype=np.float32)


@pytest.fixture
def fake_runtime(monkeypatch):
    profile = VoiceProfile(
        name="test",
        reference_text="参考文字",
        language="Chinese",
        model="ASLP-lab/M5-TTS-50M-ONNX",
        revision="6a009494173b36257c1dc8611625956de08b27f3",
        codec_identity="codec-test",
        sample_rate=24000,
        created_at="2026-01-01T00:00:00+00:00",
        codes=np.tile(np.arange(16, dtype=np.int64), (6, 1)),
    )
    engine = FakeEngine()
    monkeypatch.setattr("m5_tts.communicate.get_voice", lambda name: profile)
    monkeypatch.setattr("m5_tts.communicate.get_engine", lambda **kwargs: engine)
    monkeypatch.setattr(
        "m5_tts.communicate.normalize_text", lambda text, **kwargs: text
    )
    return profile, engine


def test_sync_and_async_save(tmp_path, fake_runtime):
    from m5_tts import Communicate

    wav = tmp_path / "speech.wav"
    communicate = Communicate("你好。", "test")
    communicate.save_sync(wav)
    assert sf.info(wav).samplerate == 24000
    assert communicate.stats["status"] == "complete"

    mp3 = tmp_path / "speech.mp3"
    asyncio.run(Communicate("你好。", "test").save(mp3))
    assert sf.info(mp3).samplerate == 24000


def test_stream_yields_mp3_bytes(fake_runtime):
    from m5_tts import Communicate

    chunks = [
        message["data"]
        for message in Communicate("你好。", "test").stream_sync()
        if message["type"] == "audio"
    ]
    assert chunks
    assert b"".join(chunks).startswith(b"\xff")


def test_async_stream(fake_runtime):
    from m5_tts import Communicate

    async def collect():
        return [
            message["data"]
            async for message in Communicate("你好。", "test").stream()
            if message["type"] == "audio"
        ]

    chunks = asyncio.run(collect())
    assert chunks


def test_metadata_is_rejected(fake_runtime, tmp_path):
    from m5_tts import Communicate

    with pytest.raises(UnsupportedOptionError):
        Communicate("你好。", "test").save_sync(
            tmp_path / "speech.wav", "captions.json"
        )


def test_voice_model_mismatch(fake_runtime):
    from m5_tts import Communicate

    with pytest.raises(VoiceFormatError):
        Communicate("你好。", "test", revision="other").save_sync("unused.wav")
