# Contributing

## Development setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Checks

```bash
ruff check src tests
ruff format --check src tests
pytest
python -m build
```

The default test suite does not download model weights. Set
`M5_RUN_INTEGRATION=1` and `M5_REFERENCE_AUDIO` to run the real-model test.

## Pull requests

- Keep CPU-only behavior as the default.
- Add tests for parsers, storage formats, and error handling.
- Do not commit model weights, private voice profiles, reference recordings, or
  generated speech files.
- Preserve `edge-tts` compatible method names and CLI flags where practical.
- Update `CHANGELOG.md` for user-visible changes.

Only submit reference audio that you own or have permission to use.

