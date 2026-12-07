# m5-tts-cpu

面向本地使用的 CPU 版 M5-TTS 推理项目，提供接近 `edge-tts` 的 Python API 和命令行接口，并附带中文网页界面。

项目只保留推理能力，不需要 PyTorch、CUDA、FlashAttention 或系统 ffmpeg。

## 功能

- CPU 运行 M5-TTS 50M ONNX 模型。
- 使用参考音频和准确转写创建可复用的本地音色。
- 提供 `Communicate` 类、同步与异步保存、同步与异步 MP3 流式输出。
- 命令行参数兼容 `edge-tts` 的常用形式。
- 默认安装包含中文网页界面。
- 支持 MP3、WAV、FLAC 输出。
- 支持语速、音量、音调后处理。
- 默认从 ModelScope 下载官方模型，失败时回退 Hugging Face。
- 使用 SHA256 校验模型文件。

## 环境

- Python 3.10 至 3.13，推荐 Python 3.12。
- macOS Intel、Windows x86_64 或 Linux x86_64。
- macOS Intel 当前没有 Python 3.14 可用的 ONNX Runtime 轮子。

## 安装

从源码安装：

```bash
git clone git@github.com:chriswangweb/m5-tts-cpu.git
cd m5tts-cpu
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

安装 GitHub Releases 中的 wheel：

```bash
python3.12 -m pip install m5_tts_cpu-0.1.0-py3-none-any.whl
```

首次创建音色会下载约 190 MB 的参考音频编码器。首次合成会继续补齐到约 1.40 GB，后续可离线运行。

## 创建音色

```bash
m5-tts --create-voice 我的声音 \
  --reference-audio reference.wav \
  --reference-text "参考录音里说的准确内容"
```

创建音色只提取并缓存参考音频的 codec 表示，不训练模型，也不保存原始录音。音色存放在用户数据目录下的 `.m5voice` 文件中。

```bash
m5-tts --list-voices
```

## 命令行合成

```bash
m5-tts \
  --text "你好，欢迎使用本地语音合成。" \
  --voice 我的声音 \
  --write-media output.mp3
```

调整语速、音量和音调：

```bash
m5-tts \
  --text "这是调整语速后的示例。" \
  --voice 我的声音 \
  --rate=+10% \
  --volume=+0% \
  --pitch=+0Hz \
  --write-media output.wav
```

未指定媒体路径时，MP3 字节写入标准输出。

常用参数：

```text
--lang Chinese|English|German|French|Japanese|Korean
--seed 1234
--threads 4
--max-frames 500
--normalize auto|off|on
--model ASLP-lab/M5-TTS-50M-ONNX
--model-source auto|modelscope|huggingface
--revision <commit>
--cache-dir <directory>
--local-files-only
--proxy <url>
```

## Python API

```python
import m5_tts

m5_tts.create_voice(
    "我的声音",
    "reference.wav",
    "参考录音里说的准确内容",
)

m5_tts.Communicate(
    "你好，欢迎使用本地语音合成。",
    "我的声音",
).save_sync("hello.mp3")
```

异步保存与流式输出：

```python
import asyncio
import m5_tts


async def main():
    communicate = m5_tts.Communicate("你好。", "我的声音", rate="+10%")
    await communicate.save("hello.wav")

    async for chunk in m5_tts.Communicate("你好。", "我的声音").stream():
        if chunk["type"] == "audio":
            print(len(chunk["data"]), "bytes")


asyncio.run(main())
```

`stream()` 和 `stream_sync()` 输出可连续写入 MP3 文件的字节块。M5-TTS 不提供可靠的词边界时间戳，字幕参数会明确报错。

## 可选：完整文本规范化

基础安装不包含 WeTextProcessing 和 pynini，目标文本会直接送入模型。文本中包含日期、金额、百分比、单位或长数字时，可以安装完整文本规范化，让模型获得更自然的口语读法。

例如：

```text
今天是2026年12月7日
→ 今天是二零二六年十二月七日

价格上涨12.5%
→ 价格上涨百分之十二点五

金额3000元
→ 金额三千元
```

安装完整规范化依赖：

```bash
source .venv/bin/activate
python -m pip install ".[tn]"
```

macOS Intel 的 Python 3.12 没有 `pynini` 预编译 wheel，需要先安装带 GRM 扩展的 OpenFST：

```bash
brew install openfst
python -m pip install "pynini==2.1.7" "WeTextProcessing==1.3.0"
python -m pip install ".[tn]"
```

首次编译 `pynini` 可能需要几分钟。也可以使用 conda-forge 提供的 macOS 预编译版本：

```bash
conda create -n m5tts python=3.12 -y
conda activate m5tts
conda install -c conda-forge pynini=2.1.7 -y
python -m pip install "WeTextProcessing==1.3.0"
python -m pip install .
```

安装后可以用以下模式控制：

```text
--normalize auto   自动检测，已安装时启用
--normalize on     强制启用，缺少依赖时明确报错
--normalize off    始终使用原文本
```

网页界面中的“完整文本规范化”复选框会在依赖可用时启用。首次使用会构建并缓存中文规范化 FST，通常需要数秒。可通过 `M5_TN_CACHE` 指定缓存目录。

文本规范化只处理目标文本。参考音频的转写应保持原录音的准确内容。

## 网页界面

```bash
m5-tts-ui
```

打开 `http://127.0.0.1:7860`。界面支持：

- 创建、重命名、试听和删除音色。
- 上传或录制参考音频。
- 选择语言、语速、音量和音调。
- 生成并下载 MP3 或 WAV。

界面启动时不会加载模型，首次创建音色或合成时按需加载。

## 工作流程

```text
参考音频 + 准确转写
        |
        v
参考音频 codec 编码
        |
        v
本地 .m5voice 音色文件
        |
        v
目标文本 + 音色 codec
        |
        v
CPU ONNX 推理
        |
        v
PCM 后处理与编码
        |
        v
MP3 / WAV / FLAC
```

更多设计说明见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)，实践过程见 [docs/PROCESS.md](docs/PROCESS.md)。

## 模型与缓存

- 默认模型：`ASLP-lab/M5-TTS-50M-ONNX`。
- 固定修订：`6a009494173b36257c1dc8611625956de08b27f3`。
- 默认从 ModelScope 下载，失败时回退 Hugging Face。
- CPU 路径只下载流式缓存解码器，不下载额外的非缓存解码器。
- ModelScope 缓存默认位于 `~/.cache/m5-tts/models`。
- `HF_HOME`、`HF_HUB_CACHE` 或 `--cache-dir` 可调整缓存位置。
- 设置 `M5_TTS_HOME` 可迁移音色目录。

## 已知限制

- 仅支持参考音频克隆，不支持精品说话人 ID。
- 仅支持 CPU。
- 仅支持 24 kHz 单声道输出。
- 不提供粤语和四川话口音条件控制。
- 语速使用本地时间伸缩，音调以约 200 Hz 为基准做近似 Hz 偏移。
- 单次目标文本最多 250 字，参考音频限制为 0.5 至 30 秒。
- 当前 Mac 实测实时系数约 2.0，生成速度受 CPU 影响。

## 开发与测试

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
ruff check src tests
ruff format --check src tests
pytest
python -m build
```

真实模型测试会下载约 1.40 GB 权重：

```bash
M5_RUN_INTEGRATION=1 \
M5_REFERENCE_AUDIO=/path/to/reference.wav \
pytest tests/test_integration.py -s
```

## 隐私与使用边界

请只使用本人拥有或已获授权的录音。音色文件包含参考音频的 codec 表示和转写文字，应作为私人数据保存。

## 许可证

本项目的原创封装、命令行、网页界面和测试代码按 Apache License 2.0 发布。

M5-TTS 模型卡声明 Apache-2.0。Qwen 12 Hz codec 声明 Apache-2.0。M5-TTS GitHub 仓库目前没有声明根许可证，相关上游推理代码的再分发条件仍需向上游确认。完整归属与风险说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

