"""Portable local voice profiles backed by reference codec codes."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import tempfile
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np

from .audio import read_reference
from .engine import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    get_reference_encoder,
)
from .exceptions import VoiceError, VoiceFormatError, VoiceNotFoundError

LANGUAGES = ("Chinese", "English", "German", "French", "Japanese", "Korean")
VOICE_FORMAT = 1


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    reference_text: str
    language: str
    model: str
    revision: str
    codec_identity: str
    sample_rate: int
    created_at: str
    codes: np.ndarray = field(repr=False, compare=False)

    @property
    def frames(self) -> int:
        return int(self.codes.shape[0])

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "reference_text": self.reference_text,
            "language": self.language,
            "model": self.model,
            "revision": self.revision,
            "codec_identity": self.codec_identity,
            "sample_rate": self.sample_rate,
            "created_at": self.created_at,
            "frames": self.frames,
        }


def data_home() -> Path:
    override = os.environ.get("M5_TTS_HOME")
    if override:
        return Path(override).expanduser().resolve()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "m5-tts"
    if os.name == "nt":
        return Path(os.environ.get("APPDATA", Path.home())) / "m5-tts"
    return (
        Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        / "m5-tts"
    )


def voices_dir(root: str | Path | None = None) -> Path:
    return Path(root).expanduser().resolve() if root else data_home() / "voices"


def _validate_name(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError("Voice name must be a string")
    name = name.strip()
    if not 1 <= len(name) <= 64:
        raise ValueError("Voice name must be between 1 and 64 characters")
    if any(character in "\r\n\0" for character in name):
        raise ValueError("Voice name contains an invalid character")
    return name


def _voice_path(name: str, root: str | Path | None = None) -> Path:
    digest = hashlib.sha256(_validate_name(name).encode("utf-8")).hexdigest()[:20]
    return voices_dir(root) / f"{digest}.m5voice"


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _write_profile(
    profile: VoiceProfile, root: str | Path | None = None, *, overwrite: bool
) -> Path:
    folder = voices_dir(root)
    folder.mkdir(parents=True, exist_ok=True)
    target = _voice_path(profile.name, root)
    if target.exists() and not overwrite:
        raise VoiceError(f"Voice already exists: {profile.name}")
    code_buffer = BytesIO()
    np.save(code_buffer, np.asarray(profile.codes, dtype=np.int64), allow_pickle=False)
    codes = code_buffer.getvalue()
    metadata = profile.as_dict()
    metadata["format_version"] = VOICE_FORMAT
    metadata["codes_sha256"] = hashlib.sha256(codes).hexdigest()
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=folder, prefix=".voice-", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("profile.json", _json_bytes(metadata))
            archive.writestr("codes.npy", codes)
        os.replace(temporary, target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def _read_profile(path: Path) -> VoiceProfile:
    if path.stat().st_size > 16 * 1024 * 1024:
        raise VoiceFormatError(f"Voice profile is unexpectedly large: {path.name}")
    try:
        with ZipFile(path) as archive:
            metadata = json.loads(archive.read("profile.json"))
            code_bytes = archive.read("codes.npy")
    except (OSError, KeyError, BadZipFile, json.JSONDecodeError) as error:
        raise VoiceFormatError(f"Cannot read voice profile: {path.name}") from error
    required = {
        "name",
        "reference_text",
        "language",
        "model",
        "revision",
        "codec_identity",
        "sample_rate",
        "created_at",
        "codes_sha256",
        "format_version",
    }
    if not isinstance(metadata, dict) or not required.issubset(metadata):
        raise VoiceFormatError(f"Voice profile metadata is incomplete: {path.name}")
    if metadata["format_version"] != VOICE_FORMAT:
        raise VoiceFormatError(
            f"Unsupported voice profile version: {metadata['format_version']}"
        )
    if hashlib.sha256(code_bytes).hexdigest() != metadata["codes_sha256"]:
        raise VoiceFormatError(f"Voice profile checksum mismatch: {path.name}")
    try:
        codes = np.load(BytesIO(code_bytes), allow_pickle=False)
    except (OSError, ValueError) as error:
        raise VoiceFormatError(
            f"Voice profile codes cannot be loaded: {path.name}"
        ) from error
    if (
        codes.ndim != 2
        or codes.shape[1] != 16
        or not len(codes)
        or not np.issubdtype(codes.dtype, np.integer)
        or np.any(codes < 0)
        or np.any(codes > 2047)
    ):
        raise VoiceFormatError(
            f"Voice profile contains invalid codec codes: {path.name}"
        )
    return VoiceProfile(
        name=str(metadata["name"]),
        reference_text=str(metadata["reference_text"]),
        language=str(metadata["language"]),
        model=str(metadata["model"]),
        revision=str(metadata["revision"]),
        codec_identity=str(metadata["codec_identity"]),
        sample_rate=int(metadata["sample_rate"]),
        created_at=str(metadata["created_at"]),
        codes=codes.astype(np.int64, copy=False),
    )


def create_voice(
    name: str,
    reference_audio: str | Path,
    reference_text: str,
    *,
    language: str = "Chinese",
    model: str | Path = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    threads: int = 4,
    model_source: str = "auto",
    overwrite: bool = False,
    root: str | Path | None = None,
) -> VoiceProfile:
    """Encode a reference recording into a reusable local voice profile."""
    name = _validate_name(name)
    if not isinstance(reference_text, str) or not reference_text.strip():
        raise ValueError("Exact reference transcript is required")
    reference_text = reference_text.strip()
    if len(reference_text) > 500:
        raise ValueError("Reference transcript must be at most 500 characters")
    if language not in LANGUAGES:
        raise ValueError(f"Unsupported language: {language}")
    if _voice_path(name, root).exists() and not overwrite:
        raise VoiceError(f"Voice already exists: {name}")
    encoder = get_reference_encoder(
        model=model,
        revision=revision,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        threads=threads,
        source=model_source,
    )
    audio, sample_rate, _ = read_reference(reference_audio, encoder.sample_rate)
    codes = encoder.encode_reference(audio)
    profile = VoiceProfile(
        name=name,
        reference_text=reference_text,
        language=language,
        model=str(model),
        revision=revision,
        codec_identity=encoder.codec_identity,
        sample_rate=sample_rate,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        codes=codes,
    )
    _write_profile(profile, root, overwrite=overwrite)
    return profile


async def create_voice_async(*args: object, **kwargs: object) -> VoiceProfile:
    return await asyncio.to_thread(create_voice, *args, **kwargs)


def get_voice(name: str, *, root: str | Path | None = None) -> VoiceProfile:
    path = _voice_path(name, root)
    if not path.is_file():
        raise VoiceNotFoundError(f"Voice not found: {_validate_name(name)}")
    return _read_profile(path)


def list_voice_profiles(*, root: str | Path | None = None) -> list[VoiceProfile]:
    folder = voices_dir(root)
    if not folder.is_dir():
        return []
    profiles: list[VoiceProfile] = []
    for path in folder.glob("*.m5voice"):
        try:
            profiles.append(_read_profile(path))
        except VoiceFormatError as error:
            warnings.warn(str(error), RuntimeWarning)
    return sorted(profiles, key=lambda item: item.name.casefold())


async def list_voices(
    proxy: str | None = None, *, root: str | Path | None = None
) -> list[dict[str, object]]:
    del proxy
    return [profile.as_dict() for profile in list_voice_profiles(root=root)]


def list_voices_sync(*, root: str | Path | None = None) -> list[dict[str, object]]:
    return [profile.as_dict() for profile in list_voice_profiles(root=root)]


def delete_voice(name: str, *, root: str | Path | None = None) -> None:
    path = _voice_path(name, root)
    if not path.is_file():
        raise VoiceNotFoundError(f"Voice not found: {_validate_name(name)}")
    path.unlink()


def rename_voice(
    old_name: str, new_name: str, *, root: str | Path | None = None
) -> VoiceProfile:
    profile = get_voice(old_name, root=root)
    new_name = _validate_name(new_name)
    if new_name == profile.name:
        return profile
    new_path = _voice_path(new_name, root)
    if new_path.exists():
        raise VoiceError(f"Voice already exists: {new_name}")
    renamed = VoiceProfile(
        name=new_name,
        reference_text=profile.reference_text,
        language=profile.language,
        model=profile.model,
        revision=profile.revision,
        codec_identity=profile.codec_identity,
        sample_rate=profile.sample_rate,
        created_at=profile.created_at,
        codes=profile.codes,
    )
    _write_profile(renamed, root, overwrite=False)
    _voice_path(old_name, root).unlink()
    return renamed
