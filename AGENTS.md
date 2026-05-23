# AGENTS.md

## Current Repo State
- This is a minimal Python scaffold: `src/` only contains `.keep`; there is no `README.md`, `uv.lock`, `predict.py`, test suite, data, or model weights yet.
- Executable config currently targets Python 3.12 (`.mise.toml`, `.python-version`, `ruff.toml`, `pyproject.toml`), but hackathon private evaluation is Python 3.11; reconcile this before final submission instead of assuming compatibility.

## Tooling
- Use `mise run install` for `uv sync`; `mise run install-dev` maps to `uv sync --all-packages --all-extras`.
- CI runs only `mise run pre-commit`, which is `pre-commit run -a`.
- `mise run test` runs `uv run --all-packages --all-extras pytest -q`, but `pytest` is not declared and no tests exist yet.
- Ruff uses line length 127, double quotes, Python 3.12 target, and pre-commit runs `ruff --fix` before `ruff-format`.

## Hackathon Contract
- Final inference entrypoint must be `python predict.py --input <dir> --output predictions.json`.
- Final reproducibility command must work without manual steps: `uv sync --locked && uv run python predict.py --input <dir> --output predictions.json`; add/update `uv.lock` when dependencies are introduced.
- `predictions.json` must be COCO detection format: a JSON array of records with `image_id`, valid `category_id`, `bbox` as `[x, y, width, height]`, and `score`.
- `image_id` values must match images from the input test directory, and `category_id` values must come from `taxonomy.json`.
- Private evaluation runs on Python 3.11, CUDA 12.x, a 16 GB VRAM GPU, internet access, and a 30 minute timeout covering dependency install, weight download, and inference.
- Model weights may live in the repo if under 100 MB; larger weights should be downloaded automatically by `predict.py` from a stable public URL such as Hugging Face Hub.
- Required submission artifacts include `README.md`, `pyproject.toml`, `uv.lock`, `predict.py`, model weights or automatic download, `predictions.json`, and a 5-7 slide PDF/PPTX presentation.
- README must document the approach, tradeoffs, external data and licenses, paid API/cloud use, AI tooling if used in the pipeline, metrics, and error/limitation analysis.

## Data And Safety
- Task scope is product detection on shelf images using the provided taxonomy; do not spend effort on production admin panels or external system integrations.
- Do not attempt to access hidden private test data or publish competition data without permission.
- Current `.gitignore` does not broadly ignore image files, COCO JSON files, or model weight files; check carefully before adding data or weights.
