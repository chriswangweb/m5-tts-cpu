# Practice notes

This document records the main engineering decisions and failures encountered
while turning the upstream M5-TTS repository into a local CPU package.

## Initial constraints

- Use the model for inference only.
- Run on CPU.
- Avoid the upstream CUDA, FlashAttention, training, GRPO, Android, and export
  toolchains.
- Keep `edge-tts` style calls.
- Require an explicit reference voice creation step.
- Include a local web interface when practical.

## Why ONNX

The upstream ONNX entry point does not import PyTorch. It can run the language
model and codec with ONNX Runtime, which removes the largest installation and
platform compatibility problems.

The CPU package locks the cached codec decoder and skips the separate
non-cached decoder file used by export and structural tests.

## Voice creation

The first design reused the reference WAV on every synthesis request. Encoding
the same recording repeatedly adds startup cost and unnecessarily retains
private audio.

The local profile format keeps only:

- codec codes
- exact transcript
- model and codec identity
- metadata and checksum

Synthesis can then start from the cached codes.

## edge-tts compatibility

The main compatibility target is:

- `Communicate(text, voice)`
- `save`
- `save_sync`
- `stream`
- `stream_sync`
- common CLI flags such as `--text`, `--voice`, `--rate`, and `--write-media`

Word-boundary metadata cannot be produced reliably by this model, so subtitle
arguments fail explicitly.

## Python 3.14

The development machine has Python 3.12 and Python 3.14. ONNX Runtime 1.23.2
has no macOS Intel wheel for Python 3.14. The package therefore supports Python
3.10 through 3.13 and rejects 3.14 during installation.

## Model download

The official files were initially downloaded from Hugging Face. The local proxy
stalled with the Xet downloader, then also stalled with direct single-file
downloads.

The same files were available on ModelScope with matching SHA256 hashes.
ModelScope download completed quickly, so the package now tries ModelScope for
the default model and falls back to Hugging Face.

## Gradio and SOCKS proxies

Gradio imports HTTP clients during startup. A system-level SOCKS proxy caused an
error because `socksio` was missing. Adding `socksio` as a runtime dependency
made the web interface start correctly.

## Validation

- Unit tests cover audio parsing, prosody, output formats, voice storage,
  compatibility wrappers, and CLI parsing.
- The real ONNX model created a voice from the upstream example recording.
- Chinese synthesis produced valid 24 kHz mono audio.
- MP3 streaming and asynchronous WAV saving were exercised with the real model.
- The final wheel installed into a fresh Python 3.12 environment.
- The Gradio server started and returned the expected interface configuration.

## Measured behavior

On the current macOS Intel machine:

- 2.62 seconds of audio took about 5.25 seconds to generate.
- Approximate real-time factor: 2.0.
- First creation of a voice downloaded about 190 MB.
- Full model cache was about 1.40 GB.

These numbers are hardware-specific.

