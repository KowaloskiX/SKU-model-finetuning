# Hugging Face Jobs Training

This runbook describes Phase 3: train on Hugging Face Jobs, then evaluate, predict, validate, and submit locally.

## Privacy Rules

- All Hugging Face datasets and repos used by this workflow must be private.
- Use the private HF dataset repo `$HF_DATASET_REPO` for code/data snapshots and training artifacts.
- Do not upload `submissions/predictions.json` to Hugging Face.
- Do not publish trained weights publicly.
- Leaderboard submissions still happen from the local repo through `submissions/predictions.json`.

## 1) Prerequisites

Install or upgrade the Hugging Face CLI locally:

```bash
python -m pip install -U huggingface_hub
```

Login and verify the active account is `<your_hf_username>`:

```bash
hf auth login
hf auth whoami
```

Create the private dataset repo if it does not exist yet (you can set `HF_DATASET_REPO="<your_hf_username>/<your_dataset_name>"` in your shell):

```bash
hf repo create $HF_DATASET_REPO --type dataset --private
```

In Hugging Face, add `HF_TOKEN` as a Job secret. The token needs read/write access to the private dataset repo.

## 2) Private Dataset Layout

Use one private HF dataset repo:

```text
<your_hf_username>/<your_dataset_name>
  src/
  scripts/
  predict.py
  pyproject.toml
  uv.lock
  taxonomy.json
  download_data.sh
  checksums.sha256
  test_images.json
  data/
  runs/
    <run_name>/
      hf_job_summary.json
      train_metadata.json
      args.yaml
      results.csv
      weights/
        best.pt
        last.pt
```

Hugging Face Jobs runs the helper script, not the full repository checkout. Upload a private source snapshot before launching a job, especially after changing training code:

```bash
hf upload $HF_DATASET_REPO src src --repo-type dataset --private
hf upload $HF_DATASET_REPO scripts scripts --repo-type dataset --private
hf upload $HF_DATASET_REPO predict.py predict.py --repo-type dataset --private
hf upload $HF_DATASET_REPO pyproject.toml pyproject.toml --repo-type dataset --private
hf upload $HF_DATASET_REPO uv.lock uv.lock --repo-type dataset --private
hf upload $HF_DATASET_REPO taxonomy.json taxonomy.json --repo-type dataset --private
hf upload $HF_DATASET_REPO download_data.sh download_data.sh --repo-type dataset --private
hf upload $HF_DATASET_REPO checksums.sha256 checksums.sha256 --repo-type dataset --private
hf upload $HF_DATASET_REPO test_images.json test_images.json --repo-type dataset --private
```

The HF job can either download `data/` from the private dataset repo or run `download_data.sh` inside the job. Uploading `data/` once is faster and more repeatable for repeated jobs.

Upload the current dataset privately when needed. For this dataset, use the resumable large-folder uploader instead of `hf upload data/ ...`; the regular uploader can fail with `504 Gateway Time-out` after hashing/uploading many files.

```bash
hf upload-large-folder $HF_DATASET_REPO . \
  --repo-type dataset \
  --private \
  --include "data/**" \
  --exclude "**/.DS_Store" \
  --exclude "**/__MACOSX/**" \
  --num-workers 8
```

If the data changes, upload it again before launching new jobs.

## 3) Launch Training Jobs

The helper script `scripts/hf_train_job.py` is intended to run inside Hugging Face Jobs via `hf jobs uv run`. It downloads the private source snapshot into `/tmp/team-15-detector`, runs `uv sync`, reinstalls CUDA 12.8 PyTorch wheels for HF GPU drivers, replaces `opencv-python` with `opencv-python-headless` for HF's headless Linux container, prepares the YOLO split, verifies train images map to labels, trains, resolves the actual Ultralytics save directory from `train_metadata.json`, and uploads only training artifacts back to `$HF_DATASET_REPO/runs/<run_name>/`.

Starter run on a T4/L4-style GPU:

```bash
hf jobs uv run scripts/hf_train_job.py \
  --flavor t4-small \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 4h \
  -d -- \
  --data-source auto \
  --run-name yolov8n-hf-phase3 \
  --model yolov8n.pt \
  --epochs 30 \
  --imgsz 640 \
  --batch 16 \
  --device 0 \
  --torch-index-url https://download.pytorch.org/whl/cu128 \
  --seed 42
```

If the selected HF hardware flavor is unavailable, change `--flavor` to the GPU flavor available on your account, for example `l4x1`, `a10g-small`, or `a100-large`.

Balanced follow-up run:

```bash
hf jobs uv run scripts/hf_train_job.py \
  --flavor l4x1 \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 6h \
  -d -- \
  --data-source auto \
  --run-name yolov8s-img768-hf \
  --model yolov8s.pt \
  --epochs 40 \
  --imgsz 768 \
  --batch 8 \
  --device 0 \
  --seed 42
```

DPR-only fine-tune from a locally trained mixed/hierarchical checkpoint:

```bash
hf upload $HF_DATASET_REPO \
  runs/train/hierarchical_e30/weights/best.pt \
  data/weights/hierarchical_e30_best.pt \
  --repo-type dataset \
  --private
```

Then re-upload the source snapshot and launch the fine-tune:

```bash
hf jobs uv run scripts/hf_train_job.py \
  --flavor a100-large \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 4h \
  -d -- \
  --data-source hf-dataset \
  --run-name hierarchical_e30-dpr-ft-e15 \
  --model data/weights/hierarchical_e30_best.pt \
  --epochs 15 \
  --imgsz 1024 \
  --batch 0.8 \
  --device 0 \
  --yolo-output data/yolo-dpr-ft \
  --include-source DPR_MIR_3963_QUALITY_EVALUATION_09072025 \
  --train-ratio 0.85 \
  --patience 8 \
  --seed 42
```

This keeps the mixed/hierarchical checkpoint as the warm start and adapts it to the DPR domain used by public test images. Keep the first DPR-only fine-tune short; if DPR validation is still improving at epoch 15, run a second job with `--epochs 25`.

Aggressive run if memory allows:

```bash
hf jobs uv run scripts/hf_train_job.py \
  --flavor a10g-small \
  --secrets HF_TOKEN \
  --env HF_DATASET_REPO=$HF_DATASET_REPO \
  --timeout 8h \
  -d -- \
  --data-source auto \
  --run-name yolov8m-img768-hf \
  --model yolov8m.pt \
  --epochs 50 \
  --imgsz 768 \
  --batch 4 \
  --device 0 \
  --seed 42
```

The helper runs a CUDA preflight before downloading data/training. If CUDA is not visible in the job container, it fails fast instead of silently training on CPU. Use `--allow-cpu` only for debugging.

The helper also runs a YOLO label preflight after dataset preparation. It fails before training if the generated train images do not map to labels through Ultralytics' `/images/` to `/labels/` convention.

The default PyTorch override is `torch==2.7.1`, `torchvision==0.22.1`, and CUDA 12.8 wheels from `https://download.pytorch.org/whl/cu128`. Override `--torch-index-url`, `--torch-version`, and `--torchvision-version` only if HF changes the GPU driver/runtime.

The helper accepts these useful data modes:

- `--data-source auto`: first tries private HF `data/`, then falls back to `./download_data.sh`.
- `--data-source hf-dataset`: requires private HF `data/` to exist.
- `--data-source download-script`: ignores HF data and runs `./download_data.sh`.
- `--data-source existing`: expects `data/train/` to already exist inside the job.

## 4) GPU Utilization And Batch Tuning

In `hf jobs stats`, `GPU UTIL %` and `GPU MEM %` mean different things:

- `GPU UTIL %` is compute activity. Values around `85-100%` mean the GPU is actively training.
- `GPU MEM %` is VRAM occupancy. Low VRAM usage is not automatically bad; it usually means the current model, image size, and batch fit comfortably.
- More VRAM usage does not guarantee better `mAP@0.5`; it mostly lets you increase batch size, image size, or model size.

If `GPU UTIL %` is high, training is using the GPU. If you want higher throughput or fuller VRAM usage, tune in this order:

1. Increase `--batch` explicitly, for example `--batch 24`, `--batch 32`, then watch for OOM.
2. Use Ultralytics memory-targeted autobatch, for example `--batch 0.8` to target roughly 80% VRAM.
3. Increase `--imgsz`, for example `768`, `960`, or `1280`, if validation improves.
4. Use a larger model, for example `yolo11m.pt` or `yolo11l.pt`, if runtime still fits.
5. If data loading becomes the bottleneck, increase `--workers` gradually.

For leaderboard quality, prefer the configuration with better local `map50`, not the one with the highest VRAM percentage.

## 5) Monitor Jobs

Inspect state:

```bash
hf jobs inspect <job_id>
```

Tail logs:

```bash
hf jobs logs <job_id>
```

On success, logs print a line like:

```text
Results uploaded: https://huggingface.co/datasets/<your_hf_username>/<your_dataset_name>/tree/main/runs/yolov8n-hf-phase3
```

## 6) Download Weights Locally

After training finishes, download `best.pt` to the local machine:

```bash
hf download $HF_DATASET_REPO \
  runs/yolov8n-hf-phase3/weights/best.pt \
  --repo-type dataset \
  --local-dir hf-artifacts
```

Optional: download the full run directory for metadata and curves:

```bash
hf download $HF_DATASET_REPO \
  --repo-type dataset \
  --local-dir hf-artifacts \
  --include "runs/yolov8n-hf-phase3/**"
```

## 7) Evaluate Locally

Keep local evaluation separate from HF training. Recreate the same train/val split locally before evaluation:

```bash
uv run prepare-yolo-dataset \
  --annotations data/train/annotations.json \
  --images data/train/images \
  --taxonomy taxonomy.json \
  --output data/yolo \
  --train-ratio 0.85 \
  --seed 42
```

Evaluate the downloaded checkpoint:

```bash
uv run evaluate-detector \
  --data data/yolo/dataset.yaml \
  --model hf-artifacts/runs/yolov8n-hf-phase3/weights/best.pt \
  --imgsz 640 \
  --batch 16 \
  --device auto
```

Compare `map50` in `runs/val/<run-name>-val/eval_metadata.json` against the current baseline before spending a leaderboard submission.

To properly decide whether to use full-frame or sliced inference for your submission, use the comparison script on the validation set:

```bash
./scripts/compare_inference.sh hf-artifacts/runs/yolov8n-hf-phase3/weights/best.pt 0.15
```

This will extract the validation annotations, run both inference modes, and score them using COCO `mAP@0.5`. Pick the mode that gives higher mAP without exceeding the 50 MB limit.

## 8) Predict And Submit Locally

Generate public-test predictions locally with Phase 2 sliced inference:

```bash
uv run predict \
  --input data/public_test/images/ \
  --annotations test_images.json \
  --output submissions/predictions.json \
  --model hf-artifacts/runs/yolov8n-hf-phase3/weights/best.pt \
  --slicing \
  --tile-size 1024 \
  --tile-overlap 0.2 \
  --confidence 0.15 \
  --slice-iou-threshold 0.5
```

Validate before submission:

```bash
python -m json.tool submissions/predictions.json >/dev/null
du -h submissions/predictions.json
```

Submit only if the file is below 50 MB and local validation beats the previous best run:

```bash
git add submissions/predictions.json
git commit -m "submission: hf trained yolov8n sliced"
git push
```

## 9) Troubleshooting

- `HF_TOKEN environment variable is required`: pass `--secrets HF_TOKEN` to the job and make sure the secret exists in Hugging Face.
- `401` or `403` from `hf upload`/`hf download`: confirm your `$HF_DATASET_REPO` is private and the token has read/write access.
- Job runs old code: re-upload the private source snapshot commands before launching the job. `hf jobs uv run scripts/hf_train_job.py` runs the helper but does not provide the full repo checkout by itself.
- `504 Gateway Time-out` during data upload: use `hf upload-large-folder $HF_DATASET_REPO . --repo-type dataset --private --include "data/**" --exclude "**/.DS_Store" --exclude "**/__MACOSX/**" --num-workers 8` from the repo root; it is resumable and intended for large folders.
- `Permission denied: data/.DS_Store` during job data download: re-run the job with the current helper. It downloads into `/tmp/team-15-detector` and excludes macOS metadata files.
- `ImportError: libGL.so.1: cannot open shared object file`: re-upload the current `scripts/` source snapshot and re-run the job. The current helper swaps `opencv-python` for `opencv-python-headless` after `uv sync` and uses `uv run --no-sync` for training commands.
- GPU utilization stays at `0%`: check the CUDA preflight in job logs. If it says `cuda_available: false`, the job is not seeing CUDA and the helper should fail fast unless `--allow-cpu` was passed. Use a GPU flavor and keep `--device 0` for HF training jobs.
- GPU memory stays low but `GPU UTIL %` is high: this is normal. Increase `--batch`, use `--batch 0.8`, increase `--imgsz`, or use a larger model only if you need more throughput or better validation quality.
- `The NVIDIA driver on your system is too old (found version 12090)`: `uv sync` installed a CUDA 13 PyTorch wheel that is too new for HF's CUDA 12.9 driver. Re-upload the current `scripts/` source snapshot and rerun; the helper now reinstalls CUDA 12.8 PyTorch wheels before the CUDA preflight.
- `data/` not found: upload private data with `hf upload-large-folder`, or use `--data-source download-script`.
- CUDA OOM: lower `--batch`, then lower `--imgsz`, then use a smaller model.
- Timeout: reduce `--epochs`, use `yolov8n.pt`, or choose a larger HF GPU flavor.
- Empty or missing `best.pt`: inspect logs and verify `data/yolo/dataset.yaml` was created before training.

## 10) Local/HF Boundary Checklist

- HF: train only.
- HF: upload `runs/<run_name>/` artifacts only.
- Local: evaluate checkpoint.
- Local: generate `submissions/predictions.json`.
- Local: commit and push submission.
