"""Local Chinese web interface."""

from __future__ import annotations

import argparse
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from .communicate import Communicate
from .engine import DEFAULT_MODEL, DEFAULT_REVISION
from .exceptions import M5TTSError
from .normalization import normalization_available
from .voices import (
    LANGUAGES,
    create_voice,
    delete_voice,
    list_voice_profiles,
    rename_voice,
)


@dataclass(frozen=True)
class UIConfig:
    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    cache_dir: str | None = None
    local_files_only: bool = False
    model_source: str = "auto"
    proxy: str | None = None
    threads: int = 4


class UIBackend:
    def __init__(self, config: UIConfig):
        self.config = config
        self.output_dir = Path(tempfile.mkdtemp(prefix="m5-tts-ui-"))
        self.profiles = {profile.name: profile for profile in list_voice_profiles()}
        self._sequence = 0
        if config.proxy:
            for name in (
                "HTTP_PROXY",
                "HTTPS_PROXY",
                "ALL_PROXY",
                "http_proxy",
                "https_proxy",
                "all_proxy",
            ):
                os.environ[name] = config.proxy

    def choices(self, selected: str | None = None) -> list[str]:
        self.refresh()
        names = sorted(self.profiles, key=str.casefold)
        if selected in names:
            return names, selected
        return names, names[0] if names else None

    def refresh(self) -> None:
        self.profiles = {profile.name: profile for profile in list_voice_profiles()}

    def create(
        self,
        name: str,
        reference_audio: str | None,
        reference_text: str,
        language: str,
        overwrite: bool,
    ):
        if not reference_audio:
            raise gr.Error("请上传或录制参考音频。")
        try:
            profile = create_voice(
                name,
                reference_audio,
                reference_text,
                language=language,
                model=self.config.model,
                revision=self.config.revision,
                cache_dir=self.config.cache_dir,
                local_files_only=self.config.local_files_only,
                threads=self.config.threads,
                model_source=self.config.model_source,
                overwrite=overwrite,
            )
            names, selected = self.choices(profile.name)
            return (
                f"已创建音色“{profile.name}”，共 {profile.frames} 帧。",
                gr.update(choices=names, value=selected),
            )
        except (
            M5TTSError,
            ValueError,
            TypeError,
            FileNotFoundError,
            ImportError,
        ) as error:
            raise gr.Error(str(error)) from error

    def rename(self, old_name: str, new_name: str):
        if not old_name:
            raise gr.Error("请选择要重命名的音色。")
        try:
            profile = rename_voice(old_name, new_name)
            names, selected = self.choices(profile.name)
            return (
                f"已重命名为“{profile.name}”。",
                gr.update(choices=names, value=selected),
            )
        except (M5TTSError, ValueError, TypeError) as error:
            raise gr.Error(str(error)) from error

    def delete(self, name: str, confirmed: bool):
        if not name:
            raise gr.Error("请选择要删除的音色。")
        if not confirmed:
            raise gr.Error("请先勾选删除确认。")
        try:
            delete_voice(name)
            names, selected = self.choices()
            return (
                f"已删除音色“{name}”。",
                gr.update(choices=names, value=selected),
            )
        except (M5TTSError, ValueError, TypeError) as error:
            raise gr.Error(str(error)) from error

    def synthesize(
        self,
        voice: str,
        text: str,
        language: str,
        rate: int,
        volume: int,
        pitch: int,
        seed: int,
        normalize: bool,
        output_format: str,
    ):
        if not voice:
            raise gr.Error("请先创建一个音色。")
        try:
            communicate = Communicate(
                text,
                voice,
                rate=f"{rate:+d}%",
                volume=f"{volume:+d}%",
                pitch=f"{pitch:+d}Hz",
                lang=language,
                seed=int(seed),
                threads=self.config.threads,
                model=self.config.model,
                revision=self.config.revision,
                cache_dir=self.config.cache_dir,
                local_files_only=self.config.local_files_only,
                model_source=self.config.model_source,
                normalize="on" if normalize else "off",
            )
            self._sequence += 1
            suffix = ".wav" if output_format == "WAV" else ".mp3"
            output = self.output_dir / f"speech-{self._sequence:04d}{suffix}"
            communicate.save_sync(output)
            return (
                str(output),
                str(output),
                communicate.stats,
                "合成完成。",
            )
        except (
            M5TTSError,
            ValueError,
            TypeError,
            FileNotFoundError,
            ImportError,
        ) as error:
            raise gr.Error(str(error)) from error

    def preview(self, voice: str, language: str):
        result = self.synthesize(
            voice,
            "你好，这是当前音色的试听。",
            language,
            0,
            0,
            0,
            1234,
            False,
            "WAV",
        )
        return result[0], result[3]


def create_demo(config: UIConfig | None = None) -> gr.Blocks:
    config = config or UIConfig()
    backend = UIBackend(config)
    names, selected = backend.choices()
    tn_state = "可用" if normalization_available() else "未安装"

    def create_with_progress(*args, progress=gr.Progress()):  # noqa: B008
        progress(0.05, desc="正在下载或加载参考音频编码器")
        return backend.create(*args)

    def synthesize_with_progress(*args, progress=gr.Progress()):  # noqa: B008
        progress(0.05, desc="正在下载或加载模型并生成语音")
        return backend.synthesize(*args)

    def preview_with_progress(*args, progress=gr.Progress()):  # noqa: B008
        progress(0.05, desc="正在生成试听语音")
        return backend.preview(*args)

    with gr.Blocks(title="M5-TTS CPU", analytics_enabled=False) as demo:
        gr.Markdown(
            "# M5-TTS CPU\n"
            "先创建本地音色，再输入目标文本。创建音色只编码参考录音，不训练模型。"
        )
        gr.Markdown(
            "首次创建音色会下载约 190 MB 编码器，首次合成会补齐到总计约 1.40 GB。"
            " 使用本人拥有或已获授权的录音。"
        )
        voice_selector = gr.Dropdown(
            choices=names,
            value=selected,
            label="当前音色",
            interactive=True,
        )
        with gr.Tab("创建音色"):
            with gr.Row():
                with gr.Column():
                    voice_name = gr.Textbox(
                        label="音色名称", placeholder="例如：我的声音"
                    )
                    reference_audio = gr.Audio(
                        label="参考音频",
                        type="filepath",
                        sources=["upload", "microphone"],
                    )
                    reference_text = gr.Textbox(
                        label="参考音频的准确文字",
                        lines=3,
                        max_length=500,
                        placeholder="逐字填写录音实际说出的内容",
                    )
                    reference_language = gr.Dropdown(
                        choices=LANGUAGES,
                        value="Chinese",
                        label="参考语言",
                    )
                    overwrite = gr.Checkbox(label="覆盖同名音色", value=False)
                    create_button = gr.Button("创建音色", variant="primary")
                with gr.Column():
                    create_status = gr.Textbox(label="状态", interactive=False)
                    preview_button = gr.Button("试听当前音色")
                    preview_audio = gr.Audio(label="试听", type="filepath")
            create_button.click(
                create_with_progress,
                inputs=[
                    voice_name,
                    reference_audio,
                    reference_text,
                    reference_language,
                    overwrite,
                ],
                outputs=[create_status, voice_selector],
                concurrency_limit=1,
            )
            preview_button.click(
                preview_with_progress,
                inputs=[voice_selector, reference_language],
                outputs=[preview_audio, create_status],
                concurrency_limit=1,
            )

        with gr.Tab("合成语音"):
            with gr.Row():
                with gr.Column(scale=3):
                    target_text = gr.Textbox(
                        label="目标文本",
                        lines=6,
                        max_length=250,
                        placeholder="最多 250 字",
                    )
                    synth_language = gr.Dropdown(
                        choices=LANGUAGES,
                        value="Chinese",
                        label="目标语言",
                    )
                    with gr.Row():
                        rate = gr.Slider(-50, 100, value=0, step=1, label="语速 %")
                        volume = gr.Slider(-50, 100, value=0, step=1, label="音量 %")
                        pitch = gr.Slider(-100, 100, value=0, step=1, label="音调 Hz")
                    with gr.Row():
                        seed = gr.Number(value=1234, precision=0, label="随机种子")
                        output_format = gr.Radio(
                            choices=["MP3", "WAV"], value="MP3", label="格式"
                        )
                        normalize = gr.Checkbox(
                            value=False,
                            label=f"完整文本规范化（{tn_state}）",
                        )
                    generate_button = gr.Button("生成语音", variant="primary")
                with gr.Column(scale=2):
                    synth_status = gr.Textbox(label="状态", interactive=False)
                    output_audio = gr.Audio(label="生成结果", type="filepath")
                    output_file = gr.File(label="下载")
                    metadata = gr.JSON(label="生成信息")
            generate_button.click(
                synthesize_with_progress,
                inputs=[
                    voice_selector,
                    target_text,
                    synth_language,
                    rate,
                    volume,
                    pitch,
                    seed,
                    normalize,
                    output_format,
                ],
                outputs=[output_audio, output_file, metadata, synth_status],
                concurrency_limit=1,
            )

        with gr.Tab("管理音色"):
            gr.Markdown("在上方“当前音色”中选择要管理的音色。")
            with gr.Row():
                new_name = gr.Textbox(label="新名称")
                rename_button = gr.Button("重命名")
            rename_status = gr.Textbox(label="重命名状态", interactive=False)
            with gr.Row():
                confirmed = gr.Checkbox(label="我确认删除这个音色", value=False)
                delete_button = gr.Button("删除音色", variant="stop")
            delete_status = gr.Textbox(label="删除状态", interactive=False)
            rename_button.click(
                backend.rename,
                inputs=[voice_selector, new_name],
                outputs=[rename_status, voice_selector],
                concurrency_limit=1,
            )
            delete_button.click(
                backend.delete,
                inputs=[voice_selector, confirmed],
                outputs=[delete_status, voice_selector],
                concurrency_limit=1,
            )
    return demo.queue(default_concurrency_limit=1, max_size=8)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Launch the local M5-TTS CPU interface."
    )
    parser.add_argument("--model", default=os.environ.get("M5_MODEL", DEFAULT_MODEL))
    parser.add_argument(
        "--revision", default=os.environ.get("M5_REVISION", DEFAULT_REVISION)
    )
    parser.add_argument("--cache-dir", default=os.environ.get("M5_CACHE_DIR"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--model-source",
        choices=("auto", "modelscope", "huggingface"),
        default=os.environ.get("M5_TTS_MODEL_SOURCE", "auto"),
    )
    parser.add_argument("--proxy")
    args = parser.parse_args(argv)
    config = UIConfig(
        model=args.model,
        revision=args.revision,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
        model_source=args.model_source,
        proxy=args.proxy,
        threads=args.threads,
    )
    create_demo(config).launch(
        server_name=args.host,
        server_port=args.port,
        share=False,
        show_error=False,
        max_file_size="25mb",
    )


if __name__ == "__main__":
    main()
