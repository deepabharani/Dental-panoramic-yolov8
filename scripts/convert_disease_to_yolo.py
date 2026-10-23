"""
convert_disease_to_yolo.py
--------------------------
Converts the DentEX quadrant enumeration disease dataset
from COCO JSON format to YOLO format.

Key insight: Dataset uses zero-based indexing for quadrant
and tooth position fields. Add +1 to category_id_1 and
category_id_2 to get correct FDI tooth numbers.

category_id_3 is used directly as the YOLO class ID:
  0 = Impacted
  1 = Caries
  2 = Periapical Lesion
  3 = Deep Caries

Dataset: DentEX Challenge Dataset (CC0 1.0 Public Domain)
Author: Deepa Bharani
"""

import json
import os
from pathlib import Path

# ── paths — update if your folder structure is different ────────────────────
DISEASE_JSON = r"C:\Users\bhara\vlm_project\quadrant-enumeration-disease\train_quadrant_enumeration_disease.json"
OUTPUT_DIR   = r"C:\Users\bhara\vlm_project\data\yolo_disease"

# ── class mapping ────────────────────────────────────────────────────────────
DISEASE_CLASS_NAMES = {
    0: 'impacted',
    1: 'caries',
    2: 'periapical_lesion',
    3: 'deep_caries'
}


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


def convert_disease_dataset():
    """Convert disease dataset from COCO JSON to YOLO format"""

    print("=" * 50)
    print("DISEASE DATASET CONVERSION")
    print("=" * 50)

    # load json
    with open(DISEASE_JSON, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data['images'])} images")
    print(f"Loaded {len(data['annotations'])} annotations")

    # create output folders
    labels_dir = os.path.join(OUTPUT_DIR, 'labels')
    os.makedirs(labels_dir, exist_ok=True)
    print(f"Output directory: {OUTPUT_DIR}")

    # build image id to image info lookup
    image_lookup = {img['id']: img for img in data['images']}

    # group annotations by image id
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

    # process each image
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
            cat3 = ann['category_id_3']

            # apply +1 correction and validate FDI range
            real_quadrant = cat1 + 1
            real_tooth    = cat2 + 1

            if real_quadrant < 1 or real_quadrant > 4:
                skipped_annotations += 1
                continue
            if real_tooth < 1 or real_tooth > 8:
                skipped_annotations += 1
                continue

            # class id is category_id_3 for disease model
            class_id = cat3

            # convert bbox to yolo format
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
    yaml_content = f"""path: {OUTPUT_DIR}
train: images/train
val: images/val

nc: 4
names:
  0: impacted
  1: caries
  2: periapical_lesion
  3: deep_caries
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
    convert_disease_dataset()
