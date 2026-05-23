"""Strategy B: two-stage detect-then-classify pipeline.

Stage 1: single-class ('object') YOLO detector — every bottle is a positive example
for one head, so the detector only has to learn *where* products are, not which SKU.

Stage 2: crop each detection, embed with a pretrained backbone (DINOv2-S/14 by
default), and assign the nearest gallery class by cosine similarity. The gallery is
built once from labelled training crops; tail/zero-shot classes can be added later
by dropping reference crops into the gallery directory.

See ``README`` in this directory (TODO) for end-to-end commands.
"""
