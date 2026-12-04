# CLI examples

## Create a voice

```bash
m5-tts --create-voice 我的声音 \
  --reference-audio reference.wav \
  --reference-text "参考录音里说的准确内容"
```

## List voices

```bash
m5-tts --list-voices
```

## Synthesize MP3

```bash
m5-tts --text "你好，欢迎使用。" \
  --voice 我的声音 \
  --write-media output.mp3
```

## Synthesize WAV with prosody

```bash
m5-tts --text "这是调整语速后的示例。" \
  --voice 我的声音 \
  --rate=+10% \
  --volume=+0% \
  --pitch=+0Hz \
  --write-media output.wav
```

## Start the web interface

```bash
m5-tts-ui
```

