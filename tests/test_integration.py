"""Optional real-model test. Set M5_RUN_INTEGRATION=1 and reference paths."""

import os
from pathlib import Path

import pytest
import soundfile as sf

from m5_tts import Communicate, create_voice, get_voice

pytestmark = pytest.mark.skipif(
    os.environ.get("M5_RUN_INTEGRATION") != "1",
    reason="set M5_RUN_INTEGRATION=1 to download and run the real model",
)


def test_real_voice_and_synthesis(tmp_path):
    reference = Path(
        os.environ.get(
            "M5_REFERENCE_AUDIO",
            "/tmp/M5-TTS-upstream/assets/aslp_default_voice.wav",
        )
    )
    transcript = os.environ.get(
        "M5_REFERENCE_TEXT",
        "猪携带该疾病，然后通过蚊子传染给人类。",
    )
    if not reference.is_file():
        pytest.skip("reference audio is not available")
    os.environ["M5_TTS_HOME"] = str(tmp_path / "home")
    cache_dir = tmp_path / "models"
    create_voice(
        "integration",
        reference,
        transcript,
        cache_dir=cache_dir,
        model_source="modelscope",
    )
    assert get_voice("integration").frames > 0
    output = tmp_path / "integration.wav"
    Communicate(
        "你好。",
        "integration",
        max_frames=30,
        cache_dir=cache_dir,
        model_source="modelscope",
    ).save_sync(output)
    info = sf.info(output)
    assert info.samplerate == 24000
    assert info.frames > 0
