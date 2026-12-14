# Contributing

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

## Workflow

1. Create a branch from `main`.
2. Keep each change focused on one purpose.
3. Add or update tests for behavioral changes.
4. Run the full verification suite before opening a pull request.
5. Describe model, data, and configuration compatibility in the PR.

Suggested branch prefixes:

- `feat/` new capability
- `fix/` bug fix
- `docs/` documentation
- `refactor/` internal restructuring
- `test/` test-only changes

Suggested commit style:

```text
feat(roi): support normalized crop coordinates
fix(pipeline): release camera resource on interruption
docs(deploy): add Orin TensorRT validation checklist
```

## Required checks

```bash
python -m pytest
python -m ruff check src tests
```

For model or preprocessing changes, also include:

- model checkpoint identifier;
- input shape and color order;
- normalization values;
- RNG or threshold changes;
- before/after metrics on a held-out ignition cycle;
- CPU/GPU latency and hardware information.

## Data and model assets

Do not commit videos, annotations, `.pt`/`.pth`/`.onnx`/`.engine` files, or personal
absolute paths. Use the directories documented in `data/README.md` and
`models/README.md`.

## Compatibility policy

- Configuration schema changes require a migration note.
- Output CSV fields should be additive within a major version.
- Removing or renaming feature columns requires a schema version increment.
- A model cannot be advertised for a view mode it was not trained on.
