"""Optional target-text normalization with WeTextProcessing."""

from __future__ import annotations

import os
import re
import threading
from functools import lru_cache
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

_LOCK = threading.RLock()
_LANGUAGE_PACKAGES = {
    "zh": "chinese",
    "en": "english",
    "ja": "japanese",
    "ko": "korean",
    "de": "german",
    "fr": "french",
}
_LANGUAGES = {
    alias: code
    for code, package in _LANGUAGE_PACKAGES.items()
    for alias in (code, package)
}
_CONTROL_TOKEN = re.compile(r"<\|[^>\n]*\|>")


def normalization_available() -> bool:
    try:
        return find_spec("tn") is not None and find_spec("pynini") is not None
    except (ImportError, ValueError):
        return False


def _cache_path() -> str:
    value = os.environ.get("M5_TN_CACHE")
    if value:
        return str(Path(value).expanduser().resolve())
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return str((base / "m5-tts" / "wetext").resolve())


@lru_cache(maxsize=8)
def _normalizer(language: str, cache_dir: str):
    if language == "zh":
        from tn.chinese.normalizer import Normalizer

        return Normalizer(
            cache_dir=cache_dir,
            remove_interjections=False,
            remove_erhua=False,
            traditional_to_simple=False,
            remove_puncts=False,
            full_to_half=False,
        )
    if language == "ja":
        from tn.japanese.normalizer import Normalizer

        return Normalizer(
            cache_dir=cache_dir,
            transliterate=False,
            remove_interjections=False,
            remove_puncts=False,
            full_to_half=False,
            tag_oov=False,
        )
    module = import_module(f"tn.{_LANGUAGE_PACKAGES[language]}.normalizer")
    return module.Normalizer(cache_dir=cache_dir)


def normalize_text(text: str, *, lang: str, mode: str = "auto") -> str:
    """Normalize supported-language text when explicitly enabled or available."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Normalization requires nonempty text")
    if mode not in ("auto", "off", "on"):
        raise ValueError("normalize must be auto, off, or on")
    if _CONTROL_TOKEN.search(text):
        raise ValueError("Do not place model control tokens in target text")
    language = _LANGUAGES.get(lang.strip().lower() if isinstance(lang, str) else "")
    if mode == "off" or language is None:
        return text
    if not normalization_available():
        if mode == "on":
            raise ImportError(
                "Full text normalization requires m5-tts-cpu[tn], "
                "WeTextProcessing==1.3.0, and pynini==2.1.7"
            )
        return text
    with _LOCK:
        result = _normalizer(language, _cache_path()).normalize(text)
    if not isinstance(result, str) or not result.strip():
        raise ValueError("Text normalization returned empty text")
    return result
