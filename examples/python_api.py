"""Create a voice and synthesize speech with the Python API."""

from pathlib import Path

import m5_tts

REFERENCE_AUDIO = Path("reference.wav")
REFERENCE_TEXT = "参考录音里说的准确内容"
VOICE_NAME = "我的声音"


def main() -> None:
    if not REFERENCE_AUDIO.is_file():
        raise SystemExit(f"Reference audio not found: {REFERENCE_AUDIO}")

    m5_tts.create_voice(
        VOICE_NAME,
        REFERENCE_AUDIO,
        REFERENCE_TEXT,
    )
    m5_tts.Communicate(
        "你好，欢迎使用本地语音合成。",
        VOICE_NAME,
        rate="+0%",
    ).save_sync("output.mp3")


if __name__ == "__main__":
    main()
