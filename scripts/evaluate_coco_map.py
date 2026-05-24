import argparse

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def main():
    parser = argparse.ArgumentParser(description="Evaluate COCO predictions using pycocotools")
    parser.add_argument("--annotations", required=True, help="Path to ground truth val_annotations.json")
    parser.add_argument("--predictions", required=True, help="Path to predictions.json")
    args = parser.parse_args()

    print(f"Loading ground truth from {args.annotations}")
    coco_gt = COCO(args.annotations)

    print(f"Loading predictions from {args.predictions}")
    coco_dt = coco_gt.loadRes(args.predictions)

    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # map50 is stats[1]
    map50 = coco_eval.stats[1]
    print(f"\nResulting mAP@0.5: {map50:.4f}")


if __name__ == "__main__":
    main()
