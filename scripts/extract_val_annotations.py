import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-file", type=Path, default=Path("data/yolo/split.json"))
    parser.add_argument("--annotations", type=Path, default=Path("data/train/annotations.json"))
    parser.add_argument("--output", type=Path, default=Path("data/yolo/val_annotations.json"))
    args = parser.parse_args()

    print(f"Loading split from {args.split_file}")
    with open(args.split_file, "r") as f:
        split_data = json.load(f)

    val_image_ids = set(split_data.get("val_image_ids", []))
    print(f"Found {len(val_image_ids)} validation image IDs.")

    print(f"Loading annotations from {args.annotations}")
    with open(args.annotations, "r") as f:
        coco_data = json.load(f)

    val_images = [img for img in coco_data.get("images", []) if img["id"] in val_image_ids]
    val_annotations = [ann for ann in coco_data.get("annotations", []) if ann["image_id"] in val_image_ids]

    out_coco = {"images": val_images, "annotations": val_annotations, "categories": coco_data.get("categories", [])}

    print(f"Writing {len(val_images)} images and {len(val_annotations)} annotations to {args.output}")
    with open(args.output, "w") as f:
        json.dump(out_coco, f, indent=2)


if __name__ == "__main__":
    main()
