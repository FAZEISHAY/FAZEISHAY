# AGENTS.md

## Cursor Cloud specific instructions

This is a pure-Python (stdlib-only) project. No `pip install`, `requirements.txt`, or virtual environment is needed.

### Running the application

```bash
python3 -m runtime_loop.main
```

Outputs a deterministic JSON tick to stdout (market data, signals, decision, portfolio state). See `README.md` for module descriptions.

### Running tests

```bash
python3 -m unittest discover -s tests -p 'test_*.py'
```

### Caveats

- Use `python3`, not `python` — the VM does not have a bare `python` symlink.
- The project requires Python 3.10+ (uses `dataclasses`, `typing.Literal`, `from __future__ import annotations`).
- There are no external dependencies, no Docker, no database, and no web server. All data connectors fall back to deterministic simulated data.
- There is no linter or formatter configured in the repository.
