"""Command line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from . import __version__
from .communicate import Communicate
from .engine import DEFAULT_MODEL, DEFAULT_REVISION
from .exceptions import M5TTSError
from .voices import (
    LANGUAGES,
    create_voice,
    delete_voice,
    list_voice_profiles,
    rename_voice,
)


def _set_proxy(proxy: str | None) -> None:
    if proxy is None:
        return
    os.environ["HTTP_PROXY"] = proxy
    os.environ["HTTPS_PROXY"] = proxy
    os.environ["ALL_PROXY"] = proxy
    os.environ["http_proxy"] = proxy
    os.environ["https_proxy"] = proxy
    os.environ["all_proxy"] = proxy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m5-tts",
        description="CPU-only M5-TTS with local voice cloning.",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("-t", "--text", help="text to synthesize")
    action.add_argument(
        "-f", "--file", help="read synthesis text from a UTF-8 file, or -"
    )
    action.add_argument(
        "-l", "--list-voices", action="store_true", help="list local voices"
    )
    action.add_argument(
        "--create-voice", metavar="NAME", help="create a local voice profile"
    )
    action.add_argument(
        "--delete-voice", metavar="NAME", help="delete a local voice profile"
    )
    action.add_argument(
        "--rename-voice",
        nargs=2,
        metavar=("OLD", "NEW"),
        help="rename a local voice profile",
    )

    parser.add_argument("-v", "--voice", default="default", help="local voice name")
    parser.add_argument("--rate", default="+0%", help="speech rate, for example +10%%")
    parser.add_argument("--volume", default="+0%", help="volume, for example +10%%")
    parser.add_argument(
        "--pitch", default="+0Hz", help="pitch offset, for example +20Hz"
    )
    parser.add_argument("--write-media", help="output .mp3, .wav, or .flac path")
    parser.add_argument("--write-subtitles", help=argparse.SUPPRESS)
    parser.add_argument("--lang", default="Chinese", choices=LANGUAGES)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--normalize", choices=("auto", "off", "on"), default="auto")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--cache-dir")
    parser.add_argument(
        "--model-source",
        choices=("auto", "modelscope", "huggingface"),
        default=os.environ.get("M5_TTS_MODEL_SOURCE", "auto"),
    )
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--proxy", help="proxy used for model download")
    parser.add_argument("--reference-audio", help="reference audio for --create-voice")
    parser.add_argument("--reference-text", help="exact transcript for --create-voice")
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing voice"
    )
    parser.add_argument("--no-progress", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", action="version", version=f"m5-tts {__version__}")
    return parser


def _read_text(args: argparse.Namespace) -> str | None:
    if args.text is not None:
        return args.text
    if args.file is None:
        return None
    if args.file in ("-", "/dev/stdin"):
        return sys.stdin.buffer.read().decode("utf-8")
    return Path(args.file).read_text(encoding="utf-8")


def _validate_action(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.write_subtitles is not None:
        parser.error("M5-TTS does not provide subtitle or word-boundary metadata")
    if args.create_voice and (not args.reference_audio or not args.reference_text):
        parser.error("--create-voice requires --reference-audio and --reference-text")


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_action(parser, args)
    _set_proxy(args.proxy)
    try:
        if args.list_voices:
            profiles = list_voice_profiles()
            if not profiles:
                print("No local voices. Create one with --create-voice NAME.")
                return
            print("Name\tLanguage\tFrames\tCreated")
            for profile in profiles:
                print(
                    f"{profile.name}\t{profile.language}\t{profile.frames}\t"
                    f"{profile.created_at}"
                )
            return
        if args.create_voice:
            profile = create_voice(
                args.create_voice,
                args.reference_audio,
                args.reference_text,
                language=args.lang,
                model=args.model,
                revision=args.revision,
                cache_dir=args.cache_dir,
                local_files_only=args.local_files_only,
                threads=args.threads,
                model_source=args.model_source,
                overwrite=args.force,
            )
            print(json.dumps(profile.as_dict(), ensure_ascii=False, indent=2))
            return
        if args.delete_voice:
            delete_voice(args.delete_voice)
            print(f"Deleted voice: {args.delete_voice}")
            return
        if args.rename_voice:
            renamed = rename_voice(args.rename_voice[0], args.rename_voice[1])
            print(f"Renamed voice to: {renamed.name}")
            return

        text = _read_text(args)
        assert text is not None
        communicate = Communicate(
            text,
            args.voice,
            rate=args.rate,
            volume=args.volume,
            pitch=args.pitch,
            lang=args.lang,
            seed=args.seed,
            threads=args.threads,
            model=args.model,
            revision=args.revision,
            cache_dir=args.cache_dir,
            local_files_only=args.local_files_only,
            model_source=args.model_source,
            normalize=args.normalize,
            max_frames=args.max_frames,
            proxy=args.proxy,
        )
        if args.write_media and args.write_media != "-":
            communicate.save_sync(args.write_media)
            print(
                json.dumps(communicate.stats, ensure_ascii=False, indent=2),
                file=sys.stderr,
            )
        else:
            if sys.stdout.isatty():
                print("Writing MP3 bytes to standard output.", file=sys.stderr)
            for message in communicate.stream_sync():
                if message["type"] == "audio":
                    sys.stdout.buffer.write(message["data"])
            sys.stdout.buffer.flush()
    except (M5TTSError, ValueError, TypeError, FileNotFoundError, ImportError) as error:
        parser.exit(1, f"m5-tts: error: {error}\n")


if __name__ == "__main__":
    main()
