"""
convert_enumeration_to_yolo.py
-------------------------------
Converts the DentEX quadrant enumeration dataset
from COCO JSON format to YOLO format with 32 classes,
one per FDI tooth position (teeth 11 through 48).

Key insight: Dataset uses zero-based indexing.
Add +1 to both category_id_1 (quadrant) and
category_id_2 (tooth position) to get correct FDI numbers.

Class mapping:
  Class 0  = Tooth 11
  Class 1  = Tooth 12
  ...
  Class 31 = Tooth 48

Dataset: DentEX Challenge Dataset (CC0 1.0 Public Domain)
Author: Deepa Bharani
"""

import json
import os
from pathlib import Path

# ── paths — update if your folder structure is different ────────────────────
ENUM_JSON  = r"C:\Users\bhara\vlm_project\quadrant_enumeration\train_quadrant_enumeration.json"
OUTPUT_DIR = r"C:\Users\bhara\vlm_project\data\yolo_enumeration"


def build_class_mapping():
    """
    Creates bidirectional mapping between class IDs and FDI tooth numbers.

    Returns:
        fdi_to_class: dict mapping FDI string to class id
                      e.g. '11' -> 0, '12' -> 1 ... '48' -> 31
        class_to_fdi: dict mapping class id to FDI string
                      e.g. 0 -> '11', 1 -> '12' ... 31 -> '48'
    """
    fdi_to_class = {}
    class_to_fdi = {}
    class_id = 0

    for quadrant in range(1, 5):       # quadrants 1, 2, 3, 4
        for position in range(1, 9):   # positions 1 through 8
            fdi = str(quadrant) + str(position)
            fdi_to_class[fdi] = class_id
            class_to_fdi[class_id] = fdi
            class_id += 1

    return fdi_to_class, class_to_fdi


def convert_bbox_to_yolo(bbox, img_width, img_height):
    """
    Convert COCO bbox [x_topleft, y_topleft, width, height]
    to YOLO format [x_center, y_center, width, height]
    all values normalised to 0-1 range.

    Args:
        bbox: list [x, y, w, h] in pixel coordinates
        img_width: image width in pixels
        img_height: image height in pixels

    Returns:
        tuple: (x_center, y_center, norm_w, norm_h) normalised 0-1
    """
    x_tl, y_tl, w, h = bbox

    x_center = (x_tl + w / 2) / img_width
    y_center = (y_tl + h / 2) / img_height
    norm_w   = w / img_width
    norm_h   = h / img_height

    # clamp to 0-1 in case of minor annotation overflow
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    norm_w   = max(0, min(1, norm_w))
    norm_h   = max(0, min(1, norm_h))

    return x_center, y_center, norm_w, norm_h


def convert_enumeration_dataset():
    """Convert enumeration dataset from COCO JSON to YOLO format"""

    print("=" * 50)
    print("ENUMERATION DATASET CONVERSION")
    print("=" * 50)

    fdi_to_class, class_to_fdi = build_class_mapping()

    print(f"Class mapping built — {len(fdi_to_class)} FDI positions")
    print(f"  First 5: {list(fdi_to_class.items())[:5]}")
    print(f"  Last 5:  {list(fdi_to_class.items())[-5:]}")

    # load json
    with open(ENUM_JSON, 'r') as f:
        data = json.load(f)

    print(f"\nLoaded {len(data['images'])} images")
    print(f"Loaded {len(data['annotations'])} annotations")

    # create output folders
    labels_dir = os.path.join(OUTPUT_DIR, 'labels')
    os.makedirs(labels_dir, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    # build lookups
    image_lookup = {img['id']: img for img in data['images']}

    annotations_by_image = {}
    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id not in annotations_by_image:
            annotations_by_image[img_id] = []
        annotations_by_image[img_id].append(ann)

    # counters
    total_labels_written = 0
    skipped_annotations  = 0
    images_processed     = 0

    for img_id, img_info in image_lookup.items():
        img_width  = img_info['width']
        img_height = img_info['height']
        filename   = img_info['file_name']

        anns = annotations_by_image.get(img_id, [])
        if len(anns) == 0:
            continue

        label_lines = []

        for ann in anns:
            cat1 = ann['category_id_1']
            cat2 = ann['category_id_2']

            # apply +1 correction
            real_quadrant = cat1 + 1
            real_tooth    = cat2 + 1

            # skip invalid values
            if real_quadrant < 1 or real_quadrant > 4:
                skipped_annotations += 1
                continue
            if real_tooth < 1 or real_tooth > 8:
                skipped_annotations += 1
                continue

            # get class id from fdi mapping
            fdi      = str(real_quadrant) + str(real_tooth)
            class_id = fdi_to_class[fdi]

            # convert bbox
            x_c, y_c, w, h = convert_bbox_to_yolo(
                ann['bbox'], img_width, img_height
            )

            label_lines.append(
                f"{class_id} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}"
            )
            total_labels_written += 1

        # write label file
        label_filename = Path(filename).stem + '.txt'
        label_path     = os.path.join(labels_dir, label_filename)

        with open(label_path, 'w') as f:
            f.write('\n'.join(label_lines))

        images_processed += 1

    # write data.yaml
    names_list = '\n'.join(
        f'  {i}: "{class_to_fdi[i]}"'
        for i in range(32)
    )

    yaml_content = f"""path: {OUTPUT_DIR}
train: images/train
val: images/val

nc: 32
names:
{names_list}
"""
    yaml_path = os.path.join(OUTPUT_DIR, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\nConversion complete:")
    print(f"  Images processed:    {images_processed}")
    print(f"  Labels written:      {total_labels_written}")
    print(f"  Annotations skipped: {skipped_annotations}")
    print(f"  YAML written to:     {yaml_path}")


if __name__ == '__main__':
    convert_enumeration_dataset()
