"""Package-specific errors."""


class M5TTSError(Exception):
    """Base error for m5-tts-cpu."""


class VoiceError(M5TTSError):
    """Voice profile error."""


class VoiceNotFoundError(VoiceError):
    """Requested voice does not exist."""


class VoiceFormatError(VoiceError):
    """Voice profile is corrupt or incompatible."""


class ModelError(M5TTSError):
    """Model loading or verification error."""


class ModelDownloadError(ModelError):
    """Model download failed."""


class UnsupportedOptionError(M5TTSError):
    """Requested edge-tts feature is unavailable."""
