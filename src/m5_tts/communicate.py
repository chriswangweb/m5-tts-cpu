"""edge-tts style synthesis interface for local M5-TTS."""

from __future__ import annotations

import asyncio
import os
import threading
from collections.abc import AsyncGenerator, Generator
from pathlib import Path
from typing import Any

import numpy as np

from .audio import (
    apply_prosody,
    mp3_chunks,
    output_path,
    parse_pitch,
    parse_rate,
    parse_volume,
    write_audio,
)
from .engine import DEFAULT_MODEL, DEFAULT_REVISION, M5OnnxEngine, get_engine
from .exceptions import UnsupportedOptionError, VoiceFormatError
from .normalization import normalize_text
from .voices import LANGUAGES, get_voice

_SYNTH_LOCK = threading.Lock()
_STREAM_DONE = object()


def _set_proxy(proxy: str | None) -> None:
    if not proxy:
        return
    if not isinstance(proxy, str):
        raise TypeError("proxy must be a string")
    os.environ["HTTP_PROXY"] = proxy
    os.environ["HTTPS_PROXY"] = proxy
    os.environ["ALL_PROXY"] = proxy
    os.environ["http_proxy"] = proxy
    os.environ["https_proxy"] = proxy
    os.environ["all_proxy"] = proxy


class Communicate:
    """Generate speech with a local voice using an edge-tts style API."""

    def __init__(
        self,
        text: str,
        voice: str = "default",
        *,
        rate: str = "+0%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        boundary: str = "SentenceBoundary",
        connector: object | None = None,
        proxy: str | None = None,
        connect_timeout: int = 10,
        receive_timeout: int = 60,
        max_retries: int = 2,
        retry_delay: float = 1.0,
        lang: str = "Chinese",
        seed: int = 1234,
        threads: int = 4,
        model: str | Path = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        verify: bool = True,
        model_source: str = "auto",
        normalize: str = "auto",
        max_frames: int = 500,
    ):
        del (
            boundary,
            connector,
            connect_timeout,
            receive_timeout,
            max_retries,
            retry_delay,
        )
        if not isinstance(text, str):
            raise TypeError("text must be str")
        text = text.strip()
        if not text:
            raise ValueError("text must be nonempty")
        if len(text) > 250:
            raise ValueError("text must be at most 250 characters")
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError("voice must name a local voice profile")
        if language := str(lang).strip():
            if language not in LANGUAGES:
                raise ValueError(f"Unsupported language: {language}")
        else:
            raise ValueError("lang must be nonempty")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError("threads must be a positive integer")
        if (
            isinstance(max_frames, bool)
            or not isinstance(max_frames, int)
            or max_frames < 1
        ):
            raise ValueError("max_frames must be a positive integer")

        self.text = text
        self.voice = voice.strip()
        self.rate = rate
        self.volume = volume
        self.pitch = pitch
        self.rate_factor = parse_rate(rate)
        self.volume_factor = parse_volume(volume)
        self.pitch_hz = parse_pitch(pitch)
        self.lang = lang
        self.seed = seed
        self.threads = threads
        self.model = str(model)
        self.revision = revision
        self.cache_dir = cache_dir
        self.local_files_only = local_files_only
        self.verify = verify
        self.model_source = model_source
        self.normalize = normalize
        self.max_frames = max_frames
        self.proxy = proxy
        self._stream_was_called = False
        self.stats: dict[str, Any] = {}

    def _prepare(self) -> tuple[str, Any, M5OnnxEngine]:
        _set_proxy(self.proxy)
        voice = get_voice(self.voice)
        if voice.model != self.model or voice.revision != self.revision:
            raise VoiceFormatError(
                "This voice was created for another model revision. Recreate the voice."
            )
        engine = get_engine(
            model=self.model,
            revision=self.revision,
            cache_dir=self.cache_dir,
            local_files_only=self.local_files_only,
            verify=self.verify,
            threads=self.threads,
            source=self.model_source,
        )
        if voice.codec_identity != engine.codec_identity:
            raise VoiceFormatError(
                "Voice codec identity does not match the loaded model"
            )
        normalized = normalize_text(self.text, lang=self.lang, mode=self.normalize)
        return normalized, voice, engine

    def _pcm_chunks(self) -> Generator[np.ndarray, None, None]:
        with _SYNTH_LOCK:
            text, voice, engine = self._prepare()
            yield from engine.generate(
                text,
                voice.codes,
                voice.reference_text,
                lang=self.lang,
                seed=self.seed,
                max_frames=self.max_frames,
                stream=True,
            )
            self.stats = dict(engine.stats)

    def _apply_prosody(self, audio: np.ndarray) -> np.ndarray:
        return apply_prosody(
            audio,
            sample_rate=24000,
            rate=self.rate_factor,
            volume=self.volume_factor,
            pitch_hz=self.pitch_hz,
        )

    def save_sync(
        self,
        audio_fname: str | bytes | Path,
        metadata_fname: str | bytes | Path | None = None,
    ) -> None:
        if metadata_fname is not None:
            raise UnsupportedOptionError(
                "M5-TTS does not provide edge-tts subtitle or word-boundary metadata."
            )
        target = output_path(audio_fname)
        with _SYNTH_LOCK:
            text, voice, engine = self._prepare()
            audio = engine.infer(
                text,
                voice.codes,
                voice.reference_text,
                lang=self.lang,
                seed=self.seed,
                max_frames=self.max_frames,
                stream=False,
            )
            audio = self._apply_prosody(audio)
            write_audio(target, audio, engine.sample_rate)
            self.stats = dict(engine.stats)

    async def save(
        self,
        audio_fname: str | bytes | Path,
        metadata_fname: str | bytes | Path | None = None,
    ) -> None:
        await asyncio.to_thread(self.save_sync, audio_fname, metadata_fname)

    def stream_sync(self) -> Generator[dict[str, bytes | str], None, None]:
        if self._stream_was_called:
            raise RuntimeError("stream can only be called once")
        self._stream_was_called = True
        simple_prosody = (
            self.rate_factor == 1.0
            and self.volume_factor == 1.0
            and self.pitch_hz == 0.0
        )
        if simple_prosody:
            chunks = self._pcm_chunks()
            for data in mp3_chunks(chunks, 24000):
                yield {"type": "audio", "data": data}
            return
        with _SYNTH_LOCK:
            text, voice, engine = self._prepare()
            audio = engine.infer(
                text,
                voice.codes,
                voice.reference_text,
                lang=self.lang,
                seed=self.seed,
                max_frames=self.max_frames,
                stream=False,
            )
            audio = self._apply_prosody(audio)
            self.stats = dict(engine.stats)
        for data in mp3_chunks(
            (audio[index : index + 2400] for index in range(0, len(audio), 2400)), 24000
        ):
            yield {"type": "audio", "data": data}

    async def stream(self) -> AsyncGenerator[dict[str, bytes | str], None]:
        if self._stream_was_called:
            raise RuntimeError("stream can only be called once")
        self._stream_was_called = True
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[object] = asyncio.Queue()
        cancelled = threading.Event()

        def worker() -> None:
            try:
                simple_prosody = (
                    self.rate_factor == 1.0
                    and self.volume_factor == 1.0
                    and self.pitch_hz == 0.0
                )
                if simple_prosody:
                    for data in mp3_chunks(self._pcm_chunks(), 24000):
                        if cancelled.is_set():
                            break
                        loop.call_soon_threadsafe(
                            queue.put_nowait, {"type": "audio", "data": data}
                        )
                else:
                    with _SYNTH_LOCK:
                        text, voice, engine = self._prepare()
                        audio = engine.infer(
                            text,
                            voice.codes,
                            voice.reference_text,
                            lang=self.lang,
                            seed=self.seed,
                            max_frames=self.max_frames,
                            stream=False,
                        )
                        audio = self._apply_prosody(audio)
                        self.stats = dict(engine.stats)
                    for data in mp3_chunks(
                        (
                            audio[index : index + 2400]
                            for index in range(0, len(audio), 2400)
                        ),
                        24000,
                    ):
                        if cancelled.is_set():
                            break
                        loop.call_soon_threadsafe(
                            queue.put_nowait, {"type": "audio", "data": data}
                        )
            except BaseException as error:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, error)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _STREAM_DONE)

        threading.Thread(target=worker, daemon=True, name="m5-tts-stream").start()
        try:
            while True:
                item = await queue.get()
                if item is _STREAM_DONE:
                    break
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            cancelled.set()
