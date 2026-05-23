def generate_tiles(image_w: int, image_h: int, tile_size: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """
    Generate tiles covering an image with a specified overlap.
    Returns a list of (x1, y1, x2, y2) tile coordinates.
    """
    if image_w <= tile_size and image_h <= tile_size:
        return [(0, 0, image_w, image_h)]

    stride = int(tile_size * (1 - overlap))
    if stride <= 0:
        stride = 1

    tiles = []

    y_coords = list(range(0, image_h - tile_size, stride))
    if not y_coords or y_coords[-1] + tile_size < image_h:
        y_coords.append(max(0, image_h - tile_size))

    x_coords = list(range(0, image_w - tile_size, stride))
    if not x_coords or x_coords[-1] + tile_size < image_w:
        x_coords.append(max(0, image_w - tile_size))

    for y in y_coords:
        for x in x_coords:
            x2 = min(x + tile_size, image_w)
            y2 = min(y + tile_size, image_h)
            tiles.append((x, y, x2, y2))

    # Remove duplicates if any were created by the edge-case padding
    return list(dict.fromkeys(tiles))


def clip_box_to_image(
    x1: float, y1: float, x2: float, y2: float, image_w: int, image_h: int
) -> tuple[float, float, float, float]:
    """Ensure box coordinates fall within image bounds."""
    return (
        max(0.0, min(x1, float(image_w))),
        max(0.0, min(y1, float(image_h))),
        max(0.0, min(x2, float(image_w))),
        max(0.0, min(y2, float(image_h))),
    )


def map_tile_box_to_global(
    tile_origin_x: int, tile_origin_y: int, local_xyxy: list[float]
) -> tuple[float, float, float, float]:
    """Convert tile-relative coordinates to global image coordinates."""
    x1, y1, x2, y2 = local_xyxy
    return (x1 + tile_origin_x, y1 + tile_origin_y, x2 + tile_origin_x, y2 + tile_origin_y)


def calculate_iou(box1: tuple[float, float, float, float], box2: tuple[float, float, float, float]) -> float:
    """Calculate Intersection over Union (IoU) of two bounding boxes (x1, y1, x2, y2)."""
    b1_x1, b1_y1, b1_x2, b1_y2 = box1
    b2_x1, b2_y1, b2_x2, b2_y2 = box2

    inter_x1 = max(b1_x1, b2_x1)
    inter_y1 = max(b1_y1, b2_y1)
    inter_x2 = min(b1_x2, b2_x2)
    inter_y2 = min(b1_y2, b2_y2)

    inter_area = max(0.0, inter_x2 - inter_x1) * max(0.0, inter_y2 - inter_y1)

    b1_area = (b1_x2 - b1_x1) * (b1_y2 - b1_y1)
    b2_area = (b2_x2 - b2_x1) * (b2_y2 - b2_y1)

    union_area = b1_area + b2_area - inter_area
    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def merge_detections_nms(detections: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """
    Merge overlapping detections using class-aware Non-Maximum Suppression (NMS).
    Detections should have keys: 'bbox' (xyxy), 'score', 'category_id'.
    """
    # Group by category
    by_category: dict[int, list[dict]] = {}
    for det in detections:
        cat = det["category_id"]
        if cat not in by_category:
            by_category[cat] = []
        by_category[cat].append(det)

    merged = []
    for cat, dets in by_category.items():
        # Sort by score descending
        dets = sorted(dets, key=lambda x: x["score"], reverse=True)
        keep = []

        for det in dets:
            box = tuple(det["bbox"])
            suppressed = False
            for kept_det in keep:
                kept_box = tuple(kept_det["bbox"])
                if calculate_iou(box, kept_box) >= iou_threshold:  # type: ignore
                    suppressed = True
                    break

            if not suppressed:
                keep.append(det)

        merged.extend(keep)

    return merged
