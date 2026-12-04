# Architecture

## Runtime layers

```text
CLI / Python API / Gradio UI
            |
            v
       Communicate
  input validation and output format
            |
            v
       Voice profile
  transcript, codec codes, model identity
            |
            v
     ONNX CPU runtime
 backbone, depth frame, cached codec decoder
            |
            v
  PCM post-processing and encoding
```

## Voice creation

The voice creation path loads only `codec_encoder.onnx`. It performs mono
conversion, 24 kHz resampling, peak normalization, silence trimming, and codec
encoding.

The resulting profile contains:

- exact reference transcript
- codec codes
- model identifier and revision
- codec identity
- sample rate
- creation time
- integrity checksum

Raw reference audio is not stored in the profile.

## Synthesis

The synthesis path loads:

- text and audio embeddings
- tokenizer
- temporal backbone
- local depth model
- cached codec decoder

The voice codec codes are inserted ahead of the normalized target text. The
generated PCM is post-processed for optional rate, volume, and pitch changes,
then written as MP3, WAV, or FLAC.

## Model downloads

The default model revision is pinned.

1. Try the ModelScope mirror.
2. Fall back to Hugging Face when needed.
3. Download only files required for the current stage.
4. Verify every required file against the official checksum manifest.
5. Reuse the local cache on later runs.

Voice creation downloads only the reference encoder. Synthesis adds the
remaining model files.

## Concurrency

ONNX sessions are cached by model, revision, thread count, and cache directory.
Synthesis is serialized because each engine instance contains mutable decoder
state. The web UI also limits synthesis callbacks to one active request.

