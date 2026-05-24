from shelf_detector.inference.slicing import (
    calculate_iou,
    clip_box_to_image,
    generate_tiles,
    map_tile_box_to_global,
    merge_detections_nms,
)


def test_generate_tiles():
    # Small image, single tile
    tiles = generate_tiles(800, 600, 1024, 0.2)
    assert tiles == [(0, 0, 800, 600)]

    # Exact fit (no overlap needed really if it fits exactly, but it should generate one)
    tiles = generate_tiles(1024, 1024, 1024, 0.2)
    assert tiles == [(0, 0, 1024, 1024)]

    # Requires multiple tiles
    tiles = generate_tiles(2000, 2000, 1024, 0.5)  # Stride 512
    # x: 0, 512, 1024 (1024+1024=2048 > 2000, clamped to 2000), so x coords: 0, 512, 976
    # (actually stride is 512. 0 to 976 is 976 step 512 -> 0, 512. Last padded is 2000-1024=976. So 0, 512, 976)
    assert (0, 0, 1024, 1024) in tiles

    # Check bounds
    for x1, y1, x2, y2 in tiles:
        assert 0 <= x1 < x2 <= 2000
        assert 0 <= y1 < y2 <= 2000
        assert (x2 - x1) <= 1024
        assert (y2 - y1) <= 1024


def test_clip_box():
    assert clip_box_to_image(-10, -20, 100, 200, 800, 600) == (0.0, 0.0, 100.0, 200.0)
    assert clip_box_to_image(50, 50, 900, 700, 800, 600) == (50.0, 50.0, 800.0, 600.0)


def test_map_tile_box():
    assert map_tile_box_to_global(100, 200, [50, 50, 150, 150]) == (150.0, 250.0, 250.0, 350.0)


def test_calculate_iou():
    box1 = (0, 0, 100, 100)
    box2 = (50, 0, 150, 100)
    assert calculate_iou(box1, box2) == 1 / 3  # 5000 / (10000 + 10000 - 5000) = 5000 / 15000 = 1/3

    # Disjoint
    assert calculate_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0

    # Complete overlap
    assert calculate_iou(box1, box1) == 1.0


def test_merge_detections_nms():
    detections = [
        {"category_id": 1, "score": 0.9, "bbox": [0, 0, 100, 100]},
        {"category_id": 1, "score": 0.8, "bbox": [10, 10, 110, 110]},  # high overlap with 0.9, should be suppressed
        {"category_id": 1, "score": 0.7, "bbox": [200, 200, 300, 300]},  # far away, keep
        {"category_id": 2, "score": 0.95, "bbox": [10, 10, 110, 110]},  # different class, keep
    ]

    merged = merge_detections_nms(detections, iou_threshold=0.5)

    assert len(merged) == 3
    scores = {d["score"] for d in merged}
    assert scores == {0.9, 0.7, 0.95}
    assert 0.8 not in scores
