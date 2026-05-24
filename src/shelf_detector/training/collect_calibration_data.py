from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from shelf_detector.training.calibration import inverse_sigmoid


@dataclass(frozen=True)
class CollectionConfig:
    model: Path
    data_yaml: Path
    output: Path
    split: str
    iou_match_threshold: float
    device: str
    imgsz: int
    confidence_floor: float
    max_per_image: int


def main() -> None:
    config = parse_args()
    collect(config)


def parse_args() -> CollectionConfig:
    p = argparse.ArgumentParser(
        description="Run a trained YOLO model on the val split and emit (logits, targets) for calibration"
    )
    p.add_argument("--model", type=Path, required=True, help="Path to trained best.pt")
    p.add_argument(
        "--data",
        type=Path,
        default=Path("data/yolo/dataset.yaml"),
        help="YOLO dataset.yaml with 'val:' pointing at the validation image directory",
    )
    p.add_argument("--output", type=Path, default=Path("runs/calibration/data.npz"))
    p.add_argument("--split", default="val", choices=("val", "train"))
    p.add_argument(
        "--iou-match",
        type=float,
        default=0.5,
        help="IoU threshold for matching a prediction to a ground-truth box",
    )
    p.add_argument("--device", default="auto")
    p.add_argument("--imgsz", type=int, default=960)
    p.add_argument(
        "--confidence-floor",
        type=float,
        default=0.01,
        help="Discard detections below this raw confidence before matching",
    )
    p.add_argument(
        "--max-per-image",
        type=int,
        default=500,
        help="Cap detections per image to keep collection bounded",
    )
    args = p.parse_args()
    return CollectionConfig(
        model=args.model,
        data_yaml=args.data,
        output=args.output,
        split=args.split,
        iou_match_threshold=args.iou_match,
        device=args.device,
        imgsz=args.imgsz,
        confidence_floor=args.confidence_floor,
        max_per_image=args.max_per_image,
    )


def collect(config: CollectionConfig) -> dict:
    if not config.model.exists():
        raise FileNotFoundError(f"missing model checkpoint: {config.model}")
    if not config.data_yaml.exists():
        raise FileNotFoundError(f"missing dataset yaml: {config.data_yaml}")

    image_paths, label_paths = _resolve_split(config.data_yaml, config.split)
    if not image_paths:
        raise RuntimeError(f"no images found for split={config.split}")

    from ultralytics import YOLO

    from shelf_detector.device import resolve_device

    model = YOLO(str(config.model))
    device = resolve_device(config.device)
    print(f"Using device {device} for {len(image_paths)} {config.split} images", file=sys.stderr)

    logits_acc: list[np.ndarray] = []
    targets_acc: list[np.ndarray] = []

    for img_path, label_path in zip(image_paths, label_paths):
        gt_boxes, gt_classes = _load_yolo_labels(label_path)
        results = model.predict(
            source=str(img_path),
            imgsz=config.imgsz,
            conf=config.confidence_floor,
            device=device,
            verbose=False,
        )
        for result in results:
            if result.boxes is None or len(result.boxes) == 0:
                continue
            img_h, img_w = result.orig_shape
            preds_xyxy = result.boxes.xyxy.cpu().numpy()
            preds_conf = result.boxes.conf.cpu().numpy()
            preds_cls = result.boxes.cls.cpu().numpy().astype(int)

            if len(preds_conf) > config.max_per_image:
                idx = np.argsort(preds_conf)[::-1][: config.max_per_image]
                preds_xyxy = preds_xyxy[idx]
                preds_conf = preds_conf[idx]
                preds_cls = preds_cls[idx]

            gt_xyxy = _normalized_to_xyxy(gt_boxes, img_w, img_h) if gt_boxes.size else np.empty((0, 4))
            targets = _match_predictions(preds_xyxy, preds_cls, gt_xyxy, gt_classes, config.iou_match_threshold)
            logits = inverse_sigmoid(preds_conf)

            logits_acc.append(logits.astype(np.float32))
            targets_acc.append(targets.astype(np.float32))

    if not logits_acc:
        raise RuntimeError("collected zero detections from the validation split")

    logits = np.concatenate(logits_acc)
    targets = np.concatenate(targets_acc)

    config.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(config.output, logits=logits, targets=targets)

    summary = {
        "output": str(config.output),
        "n_samples": int(logits.size),
        "positive_rate": float(targets.mean()),
        "logit_min": float(logits.min()),
        "logit_max": float(logits.max()),
        "logit_mean": float(logits.mean()),
    }
    print(json.dumps(summary, indent=2))
    return summary


def _resolve_split(data_yaml: Path, split: str) -> tuple[list[Path], list[Path]]:
    with data_yaml.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    root = Path(cfg.get("path", data_yaml.parent)).resolve()
    relative = cfg.get(split)
    if relative is None:
        raise RuntimeError(f"dataset.yaml has no '{split}:' entry")
    images_dir = (root / relative).resolve()
    if not images_dir.exists():
        raise FileNotFoundError(f"images directory does not exist: {images_dir}")
    image_paths = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    labels_dir = Path(str(images_dir).replace("/images/", "/labels/"))
    label_paths = [labels_dir / f"{p.stem}.txt" for p in image_paths]
    return image_paths, label_paths


def _load_yolo_labels(label_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not label_path.exists():
        return np.empty((0, 4)), np.empty((0,), dtype=int)
    raw = label_path.read_text(encoding="utf-8").strip()
    if not raw:
        return np.empty((0, 4)), np.empty((0,), dtype=int)
    rows = [line.split() for line in raw.splitlines()]
    arr = np.array(rows, dtype=float)
    return arr[:, 1:5], arr[:, 0].astype(int)


def _normalized_to_xyxy(boxes: np.ndarray, img_w: int, img_h: int) -> np.ndarray:
    cx, cy, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    x1 = (cx - w / 2) * img_w
    y1 = (cy - h / 2) * img_h
    x2 = (cx + w / 2) * img_w
    y2 = (cy + h / 2) * img_h
    return np.stack([x1, y1, x2, y2], axis=1)


def _match_predictions(
    preds_xyxy: np.ndarray,
    preds_cls: np.ndarray,
    gt_xyxy: np.ndarray,
    gt_classes: np.ndarray,
    iou_threshold: float,
) -> np.ndarray:
    """Return 0/1 target per prediction (1 if IoU>thr with a GT of the same class)."""
    n = len(preds_xyxy)
    targets = np.zeros(n, dtype=np.float32)
    if gt_xyxy.shape[0] == 0 or n == 0:
        return targets
    ious = _iou_matrix(preds_xyxy, gt_xyxy)
    for i in range(n):
        same_class = gt_classes == preds_cls[i]
        if not same_class.any():
            continue
        best_iou = float(ious[i, same_class].max())
        if best_iou >= iou_threshold:
            targets[i] = 1.0
    return targets


def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.size == 0 or b.size == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    inter_x1 = np.maximum(ax1, bx1)
    inter_y1 = np.maximum(ay1, by1)
    inter_x2 = np.minimum(ax2, bx2)
    inter_y2 = np.minimum(ay2, by2)
    inter_w = np.clip(inter_x2 - inter_x1, 0, None)
    inter_h = np.clip(inter_y2 - inter_y1, 0, None)
    inter = inter_w * inter_h
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0, inter / union, 0.0)


if __name__ == "__main__":
    main()
