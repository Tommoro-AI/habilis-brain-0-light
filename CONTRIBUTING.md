# Contributing

Thanks for your interest in Habilis Brain 0 Light.

## Development setup

```bash
uv venv --python 3.12
uv pip install -e ".[dev]"
```

## Before opening a pull request

```bash
ruff check hsg scripts tests
pytest -q
```

The tests are CPU-only and need no dataset or model download.

## Guidelines

- Keep pull requests focused: one change per PR, with a description of what changed and why.
- New training or model options must default to the existing behavior, so that released
  checkpoints keep loading and reproducing.
- Add or extend a `tests/check_*.py` script when you change model, data or training logic.
- Code, comments, commit messages and documentation are written in English.

## Reporting issues

Please include the command you ran, the full error output, and your `torch`, `lerobot` and
`transformers` versions.
