# Time-Boxed Plan

## Goal
Use the most likely-to-work approach first, because time is limited. Prioritize one strong detector run, then improve inference quality with slicing before trying more complex ideas.

## Recommended Bet
- Train `yolov8s` on the 369 SKU classes.
- Start with `imgsz=1024`.
- Use sliced inference with overlap for public-test prediction.
- Validate full-frame vs sliced inference on the local val split.
- Submit only after local `map50` improves and output remains valid.

## Time Budget
- Phase 1: inference refactor and submission safety, 45 to 60 minutes.
- Phase 2: sliced inference, 1.5 to 2.5 hours.
- Phase 3: one strong training run, launch immediately and let it run while coding.
- Phase 4: fast local comparison, 45 to 60 minutes.
- Phase 5: submission generation and validation, 30 minutes.

## Phase 1: Submission-Safe Inference Refactor
Goal: make inference reusable and safe before adding slicing.

Tasks:
- Add `src/team_15_detector/inference.py`.
- Add `src/team_15_detector/submission.py`.
- Move YOLO inference logic out of `predict.py`.
- Keep `predict.py` flags unchanged.
- Validate only images from `test_images.json`.
- Validate only categories from `taxonomy.json`.
- Validate COCO output shape and score range.
- Add tests for mapping and output validation.

Success criteria:
- `uv run predict ...` still works.
- The submission writer can be reused by slicing and future pipelines.

## Phase 2: Sliced Inference
Goal: recover small products without retraining.

Tasks:
- Add `src/team_15_detector/slicing.py`.
- Implement tiles with overlap.
- Run YOLO per tile.
- Map tile boxes back to original coordinates.
- Merge duplicates with class-aware NMS first.
- Add flags such as `--slicing`, `--tile-size`, and `--tile-overlap`.

Initial config:
```bash
--slicing --tile-size 1024 --tile-overlap 0.2 --confidence 0.15
```

Success criteria:
- Local recall or `map50` improves.
- Predictions stay under 50 MB.
- Runtime remains acceptable.

## Phase 3: One Strong Training Run
Goal: avoid many experiments and get one useful checkpoint fast.

Primary run:
```bash
uv run train-detector \
  --data data/yolo/dataset.yaml \
  --model yolov8s.pt \
  --epochs 50 \
  --imgsz 1024 \
  --batch 8 \
  --device auto \
  --seed 42 \
  --name yolov8s-img1024-e50
```

Fallback if memory or time is tight:
```bash
uv run train-detector \
  --data data/yolo/dataset.yaml \
  --model yolov8s.pt \
  --epochs 30 \
  --imgsz 896 \
  --batch 8 \
  --device auto \
  --seed 42 \
  --name yolov8s-img896-e30
```

Success criteria:
- Checkpoint is usable on the local val split.
- The detector is clearly better than the baseline.

## Phase 4: Fast Local Comparison
Goal: decide whether full-frame or sliced inference is better.

Tasks:
- Run local evaluation on the best checkpoint.
- Compare full-frame and sliced inference on the val split.
- Try confidence thresholds `0.25` and `0.15` first.
- Use the better mode for submission.

Decision rule:
- If slicing causes too many duplicates, use full-frame.
- If slicing improves recall without exploding output size, use slicing.

## Phase 5: Submission Generation
Goal: create a valid `submissions/predictions.json` quickly and safely.

Tasks:
- Run public-test inference with the chosen checkpoint and mode.
- Validate JSON structure.
- Check all `image_id` values against `test_images.json`.
- Check all `category_id` values against `taxonomy.json`.
- Confirm file size is below 50 MB.

Example command:
```bash
uv run predict \
  --input data/public_test/images/ \
  --annotations test_images.json \
  --model runs/train/yolov8s-img1024-e50/weights/best.pt \
  --output submissions/predictions.json \
  --confidence 0.15 \
  --slicing \
  --tile-size 1024 \
  --tile-overlap 0.2
```

## If Time Gets Very Tight
- Train `yolov8s` at `imgsz=1024`.
- Keep inference simple unless slicing clearly helps.
- Skip crop classifier, OCR, VLM, RT-DETR, long-tail rebalancing, and ensembles.
- Submit the first valid result that improves on local validation.

## If Extra Time Remains
- Tune slicing overlap and confidence.
- Try class-aware WBF.
- Add basic error analysis.
- Only then consider a crop classifier or a challenger detector.

## Immediate Order
1. Refactor inference and submission validation.
2. Implement slicing inference.
3. Start the `yolov8s` high-resolution training run.
4. Compare full-frame vs sliced validation behavior.
5. Generate and validate the submission JSON.
