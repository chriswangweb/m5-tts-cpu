"""CPU-only M5-TTS with an edge-tts style interface."""

from .communicate import Communicate
from .exceptions import (
    M5TTSError,
    ModelDownloadError,
    ModelError,
    UnsupportedOptionError,
    VoiceError,
    VoiceFormatError,
    VoiceNotFoundError,
)
from .normalization import normalization_available
from .voices import (
    LANGUAGES,
    VoiceProfile,
    create_voice,
    create_voice_async,
    delete_voice,
    get_voice,
    list_voice_profiles,
    list_voices,
    list_voices_sync,
    rename_voice,
    voices_dir,
)

__version__ = "0.1.0"

__all__ = [
    "LANGUAGES",
    "Communicate",
    "M5TTSError",
    "ModelDownloadError",
    "ModelError",
    "UnsupportedOptionError",
    "VoiceError",
    "VoiceFormatError",
    "VoiceNotFoundError",
    "VoiceProfile",
    "create_voice",
    "create_voice_async",
    "delete_voice",
    "get_voice",
    "list_voice_profiles",
    "list_voices",
    "list_voices_sync",
    "normalization_available",
    "rename_voice",
    "voices_dir",
]
