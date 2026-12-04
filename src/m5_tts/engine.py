"""CPU-only ONNX runtime adapted from the upstream M5-TTS inference path."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import warnings
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

from .exceptions import ModelDownloadError, ModelError

DEFAULT_MODEL = "ASLP-lab/M5-TTS-50M-ONNX"
DEFAULT_REVISION = "6a009494173b36257c1dc8611625956de08b27f3"
MODELSCOPE_ENDPOINT = "https://modelscope.cn/api/v1/models"
ENCODER_FILES = (
    "manifest.json",
    "codec_encoder.onnx",
    "codec_identity.json",
    "checksums.json",
)
SYNTH_FILES = (
    "manifest.json",
    "tokenizer.json",
    "text_embeddings.npy",
    "audio_embeddings.npy",
    "backbone.onnx",
    "depth_frame.onnx",
    "codec_encoder.onnx",
    "codec_decoder_cached.onnx",
    "codec_cached.json",
    "codec_identity.json",
    "checksums.json",
)
CONTROL_TOKENS = (
    "<|caption_begin|>",
    "<|caption_end|>",
    "<|lang_begin|>",
    "<|lang_end|>",
    "<|accent_begin|>",
    "<|accent_end|>",
    "<|speaker_start|>",
    "<|speaker_end|>",
)

_MODEL_LOCKS: dict[tuple[str, str], threading.Lock] = {}
_MODEL_LOCKS_GUARD = threading.Lock()
_ENGINE_CACHE: dict[tuple[Any, ...], M5OnnxEngine] = {}
_ENCODER_CACHE: dict[tuple[Any, ...], ReferenceEncoder] = {}
_RUNTIME_LOCK = threading.RLock()


def model_lock(model: str, revision: str) -> threading.Lock:
    key = (model, revision)
    with _MODEL_LOCKS_GUARD:
        return _MODEL_LOCKS.setdefault(key, threading.Lock())


def resolve_model(
    model: str | Path = DEFAULT_MODEL,
    *,
    revision: str = DEFAULT_REVISION,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    files: Iterable[str] = SYNTH_FILES,
    source: str = "auto",
) -> Path:
    """Resolve a local model directory or download only the required files."""
    required = tuple(files)
    path = Path(model).expanduser()
    if path.is_dir():
        root = path.resolve()
    elif path.exists() or path.is_absolute() or str(model).startswith((".", "~")):
        raise FileNotFoundError(f"Expected a local ONNX model directory: {model}")
    else:
        source = source or os.environ.get("M5_TTS_MODEL_SOURCE", "auto")
        if source not in ("auto", "modelscope", "huggingface"):
            raise ValueError("model source must be auto, modelscope, or huggingface")
        with model_lock(str(model), revision):
            if source == "auto":
                sources = (
                    ("modelscope", "huggingface")
                    if str(model) == DEFAULT_MODEL
                    else ("huggingface", "modelscope")
                )
            else:
                sources = (source,)
            errors: list[BaseException] = []
            root = None
            for provider in sources:
                try:
                    if provider == "modelscope":
                        root = _download_modelscope(
                            str(model),
                            revision=revision,
                            cache_dir=cache_dir,
                            local_files_only=local_files_only,
                            required=required,
                        )
                    else:
                        root = Path(
                            snapshot_download(
                                repo_id=str(model),
                                revision=revision,
                                cache_dir=str(cache_dir) if cache_dir else None,
                                local_files_only=local_files_only,
                                allow_patterns=list(required),
                            )
                        )
                    break
                except Exception as error:  # noqa: BLE001
                    errors.append(error)
            if root is None:
                raise ModelDownloadError(
                    "Could not download the M5-TTS ONNX model. Check the network, "
                    "proxy, --cache-dir, --local-files-only, and --model-source settings."
                ) from errors[-1]
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise ModelError(
            f"Incomplete model directory {root}: missing {', '.join(missing)}"
        )
    return root


def _download_modelscope(
    model: str,
    *,
    revision: str,
    cache_dir: str | Path | None,
    local_files_only: bool,
    required: tuple[str, ...],
) -> Path:
    safe_model = model.replace("/", "--")
    if cache_dir:
        root = Path(cache_dir).expanduser() / "modelscope" / safe_model / revision
    else:
        root = (
            Path.home()
            / ".cache"
            / "m5-tts"
            / "models"
            / "modelscope"
            / safe_model
            / revision
        )
    root.mkdir(parents=True, exist_ok=True)
    if local_files_only:
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"ModelScope cache is incomplete locally: {', '.join(missing)}"
            )
        return root
    for index, name in enumerate(required, start=1):
        target = root / name
        if target.is_file():
            continue
        query = urlencode({"Revision": "master", "FilePath": name})
        source = f"{MODELSCOPE_ENDPOINT}/{model}/repo?{query}"
        _download_resumable(source, target)
        if sys.stderr.isatty():
            print(f"Downloaded {index}/{len(required)}: {name}", file=sys.stderr)
    return root


def _download_resumable(source: str, target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    offset = partial.stat().st_size if partial.is_file() else 0
    headers = {"User-Agent": "m5-tts-cpu/0.1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = Request(source, headers=headers)
    try:
        with urlopen(request, timeout=90) as response:
            mode = "ab" if offset and getattr(response, "status", 200) == 206 else "wb"
            with partial.open(mode) as output:
                for chunk in iter(lambda: response.read(8 << 20), b""):
                    output.write(chunk)
        if partial.stat().st_size == 0:
            raise ModelDownloadError(f"Downloaded an empty model file: {target.name}")
        os.replace(partial, target)
    except (OSError, URLError) as error:
        raise ModelDownloadError(
            f"ModelScope download failed for {target.name}"
        ) from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model_files(root: Path, files: Iterable[str]) -> None:
    checks_path = root / "checksums.json"
    checks = json.loads(checks_path.read_text(encoding="utf-8"))
    for name in files:
        spec = checks.get(name)
        if not isinstance(spec, dict):
            raise ModelError(f"Missing checksum metadata for {name}")
        path = root / name
        if path.stat().st_size != spec.get("bytes"):
            raise ModelError(f"Model file size mismatch: {name}")
        if _sha256(path) != spec.get("sha256"):
            raise ModelError(f"Model file SHA256 mismatch: {name}")


def codec_identity(root: Path) -> str:
    data = json.loads((root / "codec_identity.json").read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _cpu_options(threads: int) -> ort.SessionOptions:
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("threads must be a positive integer")
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return options


def _session(path: Path, threads: int) -> ort.InferenceSession:
    try:
        session = ort.InferenceSession(
            str(path),
            sess_options=_cpu_options(threads),
            providers=["CPUExecutionProvider"],
        )
    except Exception as error:
        raise ModelError(f"Could not load ONNX graph: {path.name}") from error
    providers = session.get_providers()
    if not providers or providers[0] != "CPUExecutionProvider":
        raise ModelError(f"{path.name} did not initialize with the CPU provider")
    return session


class ReferenceEncoder:
    """Load only the reference audio codec encoder used during voice creation."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        revision: str = DEFAULT_REVISION,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        verify: bool = True,
        threads: int = 4,
        source: str = "auto",
    ):
        self.model = str(model)
        self.revision = revision
        self.root = resolve_model(
            model,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            files=ENCODER_FILES,
            source=source,
        )
        if verify:
            verify_model_files(
                self.root,
                ("manifest.json", "codec_encoder.onnx", "codec_identity.json"),
            )
        self.meta = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        self.sample_rate = int(self.meta["sample_rate"])
        self.codec_identity = codec_identity(self.root)
        self.threads = threads
        self.session = _session(self.root / "codec_encoder.onnx", threads)

    def encode_reference(self, audio: np.ndarray) -> np.ndarray:
        codes = self.session.run(None, {"audio": np.asarray(audio, np.float32)[None]})[
            0
        ]
        hop = int(self.meta["hop_length"])
        codes = codes[0, :, : int(np.ceil(len(audio) / hop))].T.copy()
        if (
            codes.ndim != 2
            or codes.shape[1] != 16
            or not len(codes)
            or np.any(codes < 0)
            or np.any(codes > 2047)
        ):
            raise ModelError("The reference codec returned invalid codes")
        return codes.astype(np.int64)


def get_reference_encoder(
    *,
    model: str | Path = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    verify: bool = True,
    threads: int = 4,
    source: str = "auto",
) -> ReferenceEncoder:
    key = (
        str(model),
        revision,
        str(cache_dir or ""),
        local_files_only,
        verify,
        threads,
        source,
    )
    with _RUNTIME_LOCK:
        encoder = _ENCODER_CACHE.get(key)
        if encoder is None:
            encoder = ReferenceEncoder(
                model,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                verify=verify,
                threads=threads,
                source=source,
            )
            _ENCODER_CACHE[key] = encoder
        return encoder


def conditioned_text(text: str, lang: str | None) -> str:
    if any(token in text for token in CONTROL_TOKENS):
        raise ValueError("Reserved conditioning token in text")
    if lang is None:
        value = ""
    elif not isinstance(lang, str):
        raise TypeError("Language must be a string or None")
    else:
        value = lang.strip()
    if any(token in value for token in CONTROL_TOKENS):
        raise ValueError("Reserved conditioning token in language")
    if value.lower() in ("none", "null"):
        value = ""
    return (
        "<|caption_begin|><|caption_end|><|accent_begin|><|accent_end|>"
        "<|speaker_start|>None<|speaker_end|>"
        f"<|lang_begin|>{value}<|lang_end|>{text}"
    )


class M5OnnxEngine:
    """Single-request CPU voice cloning engine."""

    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        *,
        revision: str = DEFAULT_REVISION,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        verify: bool = True,
        threads: int = 4,
        source: str = "auto",
    ):
        self.model = str(model)
        self.revision = revision
        self.threads = threads
        self.root = resolve_model(
            model,
            revision=revision,
            cache_dir=cache_dir,
            local_files_only=local_files_only,
            files=SYNTH_FILES,
            source=source,
        )
        if verify:
            verify_model_files(self.root, SYNTH_FILES[:-1])
        self.meta = json.loads(
            (self.root / "manifest.json").read_text(encoding="utf-8")
        )
        expected = {
            "format_version": 1,
            "codebooks": 16,
            "audio_vocab": 2051,
            "sample_rate": 24000,
            "hop_length": 1920,
            "topk": 10,
            "temperature": 0.9,
            "min_frames": 6,
        }
        if any(self.meta.get(key) != value for key, value in expected.items()):
            raise ModelError("Unsupported ONNX model format")
        self.sample_rate = int(self.meta["sample_rate"])
        self.codec_identity = codec_identity(self.root)
        self.sessions = {
            name: _session(self.root / filename, threads)
            for name, filename in (
                ("backbone", "backbone.onnx"),
                ("depth_frame", "depth_frame.onnx"),
                ("codec_decoder", "codec_decoder_cached.onnx"),
            )
        }
        self.codec_meta = json.loads(
            (self.root / "codec_cached.json").read_text(encoding="utf-8")
        )
        self.text_embeddings = np.load(
            self.root / "text_embeddings.npy", mmap_mode="r", allow_pickle=False
        )
        self.audio_embeddings = np.load(
            self.root / "audio_embeddings.npy", mmap_mode="r", allow_pickle=False
        )
        if (
            self.text_embeddings.dtype != np.float32
            or self.audio_embeddings.dtype != np.float32
            or self.text_embeddings.shape[1] != self.meta["hidden_size"]
            or self.audio_embeddings.shape != (16 * 2051, self.meta["hidden_size"])
        ):
            raise ModelError("Invalid embedding shape or precision")
        self.tokenizer = Tokenizer.from_file(str(self.root / "tokenizer.json"))
        if self.tokenizer.get_vocab_size() != self.text_embeddings.shape[0]:
            raise ModelError("Tokenizer and text embedding vocabularies differ")
        self.offsets = np.arange(16) * 2051
        self.stats: dict[str, Any] = {}

    def _reset_codec(self) -> None:
        meta = self.codec_meta
        self.codec_offset = 0
        self.codec_past = np.zeros(
            (meta["layers"], 2, 1, meta["kv_heads"], 0, meta["head_dim"]), np.float32
        )
        self.codec_states = [
            np.zeros(spec["shape"], np.float32) for spec in meta["states"]
        ]

    def _decode(self, codes: np.ndarray) -> np.ndarray:
        feed_codes = np.ascontiguousarray(codes.T[None], dtype=np.int64)
        feed = dict(
            zip(
                self.codec_meta["inputs"],
                [
                    feed_codes,
                    np.array([self.codec_offset], np.int64),
                    self.codec_past,
                    *self.codec_states,
                ],
            )
        )
        pcm, self.codec_past, *self.codec_states = self.sessions["codec_decoder"].run(
            None, feed
        )
        self.codec_offset += feed_codes.shape[-1]
        return pcm.reshape(-1)

    def generate(
        self,
        text: str,
        prompt: np.ndarray,
        prompt_text: str,
        *,
        lang: str = "Chinese",
        seed: int = 1234,
        max_frames: int = 500,
        stream: bool = False,
        first_frames: int = 4,
        chunk_frames: int = 4,
        left_context: int = 8,
    ) -> Iterator[np.ndarray]:
        """Yield 24 kHz float32 PCM from cached reference codec codes."""
        prompt = np.asarray(prompt)
        if (
            prompt.ndim != 2
            or prompt.shape[1] != 16
            or not len(prompt)
            or not np.issubdtype(prompt.dtype, np.integer)
            or np.any(prompt < 0)
            or np.any(prompt > 2047)
        ):
            raise ValueError("Voice profile contains invalid codec codes")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Target text is required")
        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ValueError("Voice profile has no reference transcript")
        if max_frames < 1 or first_frames < 1 or chunk_frames < 1 or left_context < 0:
            raise ValueError("Invalid generation or chunk limits")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")

        sentence = conditioned_text(prompt_text.strip() + text.strip(), lang)
        prompt = prompt.astype(np.int64, copy=False)
        ids = np.asarray(self.tokenizer.encode(sentence).ids, dtype=np.int64)
        prefix = self.audio_embeddings[prompt + 1 + self.offsets].sum(axis=1)
        hidden = np.concatenate((self.text_embeddings[ids], prefix), axis=0)[None]
        if hidden.shape[1] + max_frames > self.meta["max_sequence"]:
            raise ValueError("Reference plus text exceeds the model context length")

        past = np.empty(
            (
                self.meta["layers"],
                2,
                1,
                self.meta["kv_heads"],
                0,
                self.meta["head_dim"],
            ),
            np.float32,
        )
        positions = np.arange(hidden.shape[1], dtype=np.int64)[None]
        self._reset_codec()
        codec_start = max(0, len(prompt) - left_context) if stream else 0
        rng = np.random.default_rng(seed)
        generated: list[np.ndarray] = []
        generated_buffer = np.empty((max_frames, 16), np.int64)
        decoded = 0
        emitted = 0
        pending = np.empty(0, np.float32)
        eos = False
        started = time.perf_counter()
        self.stats = {
            "status": "running",
            "provider": "CPUExecutionProvider",
            "precision": "fp32",
            "device": "cpu",
            "model": self.model,
            "revision": self.revision,
            "threads": self.threads,
            "streaming": stream,
            "seed": seed,
        }

        def decode_new() -> np.ndarray:
            nonlocal decoded
            new_start = len(prompt) + decoded
            cache_start = codec_start + self.codec_offset
            total_end = len(prompt) + len(generated)
            new_prompt = prompt[cache_start : min(total_end, len(prompt))]
            first_generated = max(cache_start, len(prompt)) - len(prompt)
            new_generated = generated_buffer[first_generated : len(generated)]
            new_codes = np.concatenate((new_prompt, new_generated), axis=0)
            pcm = np.concatenate(
                [
                    self._decode(new_codes[index : index + 32])
                    for index in range(0, len(new_codes), 32)
                ]
            )
            decoded = len(generated)
            return pcm[(new_start - cache_start) * self.meta["hop_length"] :]

        for index in range(max_frames):
            last, past = self.sessions["backbone"].run(
                None, {"hidden": hidden, "positions": positions, "past": past}
            )
            noise = rng.exponential(size=(16, 1, self.meta["audio_vocab"])).astype(
                np.float32
            )
            noise = np.maximum(noise, np.finfo(np.float32).tiny)
            codes, hidden = self.sessions["depth_frame"].run(
                None,
                {
                    "hidden": last,
                    "noise": noise,
                    "allow_eos": np.array([index > self.meta["min_frames"]]),
                },
            )
            if np.all(codes == 0):
                eos = True
                break
            generated.append(np.clip(codes[0] - 1, 0, 2047))
            generated_buffer[index] = generated[-1]
            positions = positions[:, -1:] + 1
            if stream and len(generated) - decoded >= (
                first_frames if decoded == 0 else chunk_frames
            ):
                pending = np.concatenate((pending, decode_new()))
                if len(pending) > 2400:
                    pcm, pending = pending[:-2400], pending[-2400:]
                    if not np.isfinite(pcm).all():
                        raise ModelError("Codec returned invalid PCM")
                    emitted += len(pcm)
                    yield pcm

        if len(generated) > decoded:
            pending = np.concatenate((pending, decode_new()))
        if len(pending) > 2400:
            pcm = pending[:-2400]
            if not np.isfinite(pcm).all():
                raise ModelError("Codec returned invalid PCM")
            emitted += len(pcm)
            yield pcm

        if not emitted:
            raise ModelError("No audio generated; check the voice profile and text")
        if not eos:
            warnings.warn(
                "Generation reached max_frames without EOS; audio may be incomplete",
                RuntimeWarning,
            )
        elapsed = time.perf_counter() - started
        self.stats.update(
            status="complete" if eos else "truncated",
            frames=len(generated),
            eos=eos,
            truncated=not eos,
            audio_s=emitted / self.sample_rate,
            elapsed_s=elapsed,
            rtf=elapsed / (emitted / self.sample_rate) if emitted else None,
            checkpoint_sha256=self.meta.get("checkpoint_sha256"),
        )

    def infer(
        self,
        text: str,
        prompt: np.ndarray,
        prompt_text: str,
        **kwargs: Any,
    ) -> np.ndarray:
        return np.concatenate(list(self.generate(text, prompt, prompt_text, **kwargs)))


def get_engine(
    *,
    model: str | Path = DEFAULT_MODEL,
    revision: str = DEFAULT_REVISION,
    cache_dir: str | Path | None = None,
    local_files_only: bool = False,
    verify: bool = True,
    threads: int = 4,
    source: str = "auto",
) -> M5OnnxEngine:
    key = (
        str(model),
        revision,
        str(cache_dir or ""),
        local_files_only,
        verify,
        threads,
        source,
    )
    with _RUNTIME_LOCK:
        engine = _ENGINE_CACHE.get(key)
        if engine is None:
            engine = M5OnnxEngine(
                model,
                revision=revision,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                verify=verify,
                threads=threads,
                source=source,
            )
            _ENGINE_CACHE[key] = engine
        return engine
