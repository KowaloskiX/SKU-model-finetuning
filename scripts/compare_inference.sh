#!/bin/bash
set -e

MODEL_PATH=${1:-"yolov8n.pt"}
CONFIDENCE=${2:-0.15}
TILE_SIZE=${3:-1536}
TILE_OVERLAP=${4:-0.1}
DEVICE=${5:-auto}

echo "=========================================="
echo "Phase 4: Inference Comparison"
echo "Model: $MODEL_PATH"
echo "Confidence: $CONFIDENCE"
echo "Device: $DEVICE"
echo "Sliced tile size: $TILE_SIZE"
echo "Sliced tile overlap: $TILE_OVERLAP"
echo "=========================================="

echo "[1/5] Extracting Validation Annotations..."
uv run python scripts/extract_val_annotations.py --split-file data/yolo/split.json --annotations data/train/annotations.json --output data/yolo/val_annotations.json

echo ""
echo "[2/5] Running Full-Frame Inference..."
uv run predict \
  --input data/yolo/images/val/ \
  --annotations data/yolo/val_annotations.json \
  --output submissions/val_predictions_full.json \
  --model "$MODEL_PATH" \
  --confidence "$CONFIDENCE" \
  --device "$DEVICE"

echo ""
echo "[3/5] Evaluating Full-Frame Inference..."
uv run python scripts/evaluate_coco_map.py \
  --annotations data/yolo/val_annotations.json \
  --predictions submissions/val_predictions_full.json

echo ""
echo "[4/5] Running Sliced Inference..."
uv run predict \
  --input data/yolo/images/val/ \
  --annotations data/yolo/val_annotations.json \
  --output submissions/val_predictions_sliced.json \
  --model "$MODEL_PATH" \
  --confidence "$CONFIDENCE" \
  --device "$DEVICE" \
  --slicing \
  --tile-size "$TILE_SIZE" \
  --tile-overlap "$TILE_OVERLAP"

echo ""
echo "[5/5] Evaluating Sliced Inference..."
uv run python scripts/evaluate_coco_map.py \
  --annotations data/yolo/val_annotations.json \
  --predictions submissions/val_predictions_sliced.json

echo ""
echo "=========================================="
echo "Comparison Complete"
echo "Check file sizes:"
du -h submissions/val_predictions_full.json
du -h submissions/val_predictions_sliced.json
echo "=========================================="
