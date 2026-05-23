# AGENTS.md

## Goal
- This repo is for Hackology II product detection on shelf images; optimize valid COCO detections for `mAP@0.5`, not production app features.
- Private evaluation runs on Python 3.11, CUDA 12.x, NVIDIA T4 16 GB VRAM, with a 30 minute timeout including install, weight download, and inference.

## Runtime Contract
- Keep the solution reproducible with `uv sync` from committed `uv.lock`; update `uv.lock` in the same change as dependency edits.
- Required CLI is `uv run predict --input <image_dir> --annotations test_images.json --output predictions.json`; `predict.py` also defaults `--annotations` to root `test_images.json`.
- `predictions.json` must be a COCO detection JSON array with `image_id`, `category_id`, `bbox` as `[x, y, width, height]`, and `score`.
- Generate predictions only for images listed in the annotations file; unknown `image_id` values are rejected by evaluation.
- `category_id` values must come from `taxonomy.json`; do not submit raw model class indexes unless they have been mapped.
- The GitHub submission workflow only watches `submissions/*.json` and dispatches `submissions/predictions.json`; file size limit is 50 MB, with 5 submissions/hour and 30 total.

## Current Wiring
- `predict.py` is the real entrypoint and current YOLOv8 baseline; it loads `yolov8n.pt`, maps filenames via `test_images.json`, and maps categories through `taxonomy.json`.
- `download_data.sh` creates `data/`, downloads `data/dataset.zip`, verifies `checksums.sha256`, extracts `data/train/` and `data/public_test/`, then copies root `test_images.json` to `data/test_images.json`.
- Training annotations live at `data/train/annotations.json`; train images are mixed in `data/train/images/` and source is recorded as `images[*].source_dataset`.
- Synthetic training sources are `SIDG_TRAIN` and `SIDG_SYNTH_TRAIN`; document any source filtering in `README.md`.
- `.gitignore` ignores `data` and `test-submissions`; do not commit downloaded datasets, generated local predictions, caches, or large experiment artifacts.

## Commands
- Install runtime deps: `uv sync` or `mise run install`.
- Install dev deps: `uv sync --all-packages --all-extras` or `mise run install-dev`.
- Prepare YOLO train/val data: `uv run prepare-yolo-dataset --annotations data/train/annotations.json --images data/train/images --taxonomy taxonomy.json --output data/yolo --train-ratio 0.85 --seed 42`.
- Fine-tune first-pass YOLO: `uv run train-detector --data data/yolo/dataset.yaml --model yolov8n.pt --epochs 30 --imgsz 640 --batch 16 --device auto --seed 42`; `auto` selects CUDA, Apple MPS, then CPU.
- Train on private Hugging Face Jobs: see `docs/huggingface-jobs-training.md`; all HF datasets/repos must remain private under your `$HF_DATASET_REPO`, and only training runs on HF.
- Evaluate local val split: `uv run evaluate-detector --data data/yolo/dataset.yaml --model runs/train/yolov8n-finetune/weights/best.pt --imgsz 640 --batch 16 --device auto`.
- Run public-test inference (full-frame): `uv run predict --input data/public_test/images/ --annotations test_images.json --output submissions/predictions.json`.
- Run public-test inference (sliced): `uv run predict --input data/public_test/images/ --annotations test_images.json --output submissions/predictions.json --slicing --tile-size 1024 --tile-overlap 0.2 --confidence 0.15 --slice-iou-threshold 0.5`.
- Run pre-commit checks: `mise run pre-commit` or `pre-commit run -a`; hooks run `ruff --fix`, `ruff-format`, YAML/JSON checks, and large-file checks.
- Run all tests when present: `mise run test`; focused tests should use `uv run --all-packages --all-extras pytest tests/<path> -q`.

## Project Structure
- Keep `predict.py` as a thin, stable CLI shim; do not break its flags when refactoring internals.
- Put reusable implementation under `src/team_15_detector/` once logic grows beyond the baseline, and update `pyproject.toml` packaging/script config in the same change.
- Mirror production modules with `tests/` for validation helpers, category mapping, COCO output formatting, and CLI argument behavior.
- Keep notebooks in `notebooks/` for EDA/training only; production inference must run without notebook state or manual steps.
- Keep generated outputs under `submissions/` only when intentionally submitting; use `test-submissions/` or ignored local files for experiments.

## Tooling Quirks
- Ruff uses line length 127 and double quotes; pre-commit may modify files via `ruff --fix` before formatting.
- If model weights exceed normal GitHub/pre-commit limits, make `predict.py` download them automatically from a stable public URL and count that time against the 30 minute budget.
