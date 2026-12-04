# Third-party notices

This project adapts the CPU ONNX inference approach and relevant runtime
behavior from:

- M5-TTS: https://github.com/ASLP-lab/M5-TTS
- M5-TTS-50M-ONNX: https://huggingface.co/ASLP-lab/M5-TTS-50M-ONNX
- Qwen3-TTS 12 Hz codec: https://github.com/QwenLM/Qwen3-TTS

## M5-TTS

The M5-TTS ONNX model card declares Apache-2.0 licensing. The model weights are
not distributed in this repository.

At the time this project was prepared, the M5-TTS GitHub repository did not
include a root license file. The inference code in this repository was adapted
from that project and the upstream source licensing should be confirmed before
redistribution or commercial use.

The original packaging, command-line interface, local voice profile format,
web interface, tests, and documentation in this repository are offered under
the Apache License 2.0.

## Qwen3-TTS codec

The included upstream M5-TTS codec notice identifies the Qwen3-TTS 12 Hz codec
as Apache-2.0:

https://github.com/ASLP-lab/M5-TTS/blob/main/m5/codec_qwen12hz/NOTICE

The codec weights are downloaded separately from the official model repository
and retain the licenses declared by their publisher.

## Python dependencies

Runtime dependencies retain their own licenses. See the package metadata in
`pyproject.toml` and each dependency distribution for details.

