from m5_tts.cli import build_parser
from m5_tts.engine import ENCODER_FILES, SYNTH_FILES


def test_edge_compatible_cli_flags():
    args = build_parser().parse_args(
        ["-t", "你好", "-v", "myvoice", "--rate=+10%", "--write-media", "x.mp3"]
    )
    assert args.text == "你好"
    assert args.voice == "myvoice"
    assert args.rate == "+10%"
    assert args.write_media == "x.mp3"


def test_model_file_sets_skip_uncached_decoder():
    assert "codec_decoder_cached.onnx" in SYNTH_FILES
    assert "codec_decoder.onnx" not in SYNTH_FILES
    assert "codec_encoder.onnx" in ENCODER_FILES
