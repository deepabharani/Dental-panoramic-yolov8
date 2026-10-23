"""
explore_data.py
---------------
Data exploration script for the DentEX dataset.
Loads the annotation JSON files and prints summary statistics
to understand the dataset structure before conversion.

Dataset: DentEX Challenge Dataset (CC0 1.0 Public Domain)
Author: Deepa Bharani
"""

import json
import os
from collections import Counter

# ── paths — update if your folder structure is different ────────────────────
DISEASE_JSON     = r"C:\Users\bhara\vlm_project\quadrant-enumeration-disease\train_quadrant_enumeration_disease.json"
ENUMERATION_JSON = r"C:\Users\bhara\vlm_project\quadrant_enumeration\train_quadrant_enumeration.json"

# ── class mappings ───────────────────────────────────────────────────────────
# NOTE: dataset uses zero-based indexing — add 1 to get real FDI values
# category_id_1: 0=Q1, 1=Q2, 2=Q3, 3=Q4  (add 1 for real quadrant)
# category_id_2: 0=pos1 ... 7=pos8        (add 1 for real tooth position)
# category_id_3: 0=Impacted, 1=Caries, 2=Periapical Lesion, 3=Deep Caries

ABNORMALITY_MAP = {
    0: 'Impacted',
    1: 'Caries',
    2: 'Periapical Lesion',
    3: 'Deep Caries'
}


def explore_disease_dataset():
    """Explore the quadrant enumeration disease dataset"""

    print("=" * 60)
    print("DISEASE DATASET EXPLORATION")
    print("=" * 60)

    with open(DISEASE_JSON, 'r') as f:
        data = json.load(f)

    print(f"\nTop level keys: {list(data.keys())}")
    print(f"Total images:      {len(data['images'])}")
    print(f"Total annotations: {len(data['annotations'])}")
    print(f"Avg annotations per image: "
          f"{len(data['annotations'])/len(data['images']):.1f}")

    # first image entry
    print(f"\nFirst image entry:")
    print(f"  {data['images'][0]}")

    # first annotation entry
    print(f"\nFirst annotation entry:")
    print(f"  {data['annotations'][0]}")

    # categories
    print(f"\nCategories 1 (quadrants — zero indexed):")
    for cat in data['categories_1']:
        print(f"  id={cat['id']} → quadrant {cat['id']+1}")

    print(f"\nCategories 2 (tooth positions — zero indexed):")
    for cat in data['categories_2']:
        print(f"  id={cat['id']} → position {cat['id']+1}")

    print(f"\nCategories 3 (pathologies):")
    for cat in data['categories_3']:
        print(f"  id={cat['id']} → {cat['name']}")

    # abnormality distribution
    print(f"\nAbnormality distribution (category_id_3):")
    counts = Counter(ann['category_id_3'] for ann in data['annotations'])
    for label_id, count in sorted(counts.items()):
        print(f"  {ABNORMALITY_MAP[label_id]}: {count}")

    # corrected quadrant distribution (apply +1)
    print(f"\nCorrected quadrant distribution (after +1 fix):")
    quad_counts = Counter(
        ann['category_id_1'] + 1 for ann in data['annotations']
    )
    for quadrant, count in sorted(quad_counts.items()):
        print(f"  Quadrant {quadrant}: {count}")

    # top 10 most annotated teeth
    print(f"\nTop 10 most annotated teeth (corrected FDI):")
    fdi_counts = Counter(
        str(ann['category_id_1']+1) + str(ann['category_id_2']+1)
        for ann in data['annotations']
    )
    for fdi, count in fdi_counts.most_common(10):
        print(f"  Tooth {fdi}: {count}")


def explore_enumeration_dataset():
    """Explore the quadrant enumeration dataset"""

    print("\n" + "=" * 60)
    print("ENUMERATION DATASET EXPLORATION")
    print("=" * 60)

    with open(ENUMERATION_JSON, 'r') as f:
        data = json.load(f)

    print(f"\nTop level keys: {list(data.keys())}")
    print(f"Total images:      {len(data['images'])}")
    print(f"Total annotations: {len(data['annotations'])}")
    print(f"Avg annotations per image: "
          f"{len(data['annotations'])/len(data['images']):.1f}")

    # annotation count per fdi tooth (corrected)
    print(f"\nAnnotation count per FDI tooth (corrected):")
    fdi_counts = Counter(
        str(ann['category_id_1']+1) + str(ann['category_id_2']+1)
        for ann in data['annotations']
    )

    for quadrant in range(1, 5):
        print(f"\n  Quadrant {quadrant}:")
        for position in range(1, 9):
            fdi   = str(quadrant) + str(position)
            count = fdi_counts.get(fdi, 0)
            bar   = '█' * (count // 10)
            print(f"    Tooth {fdi}: {count:4d}  {bar}")

    print(f"\nTotal unique FDI positions: {len(fdi_counts)}")


def run_data_quality_checks():
    """Run data quality checks on disease dataset"""

    print("\n" + "=" * 60)
    print("DATA QUALITY CHECKS — DISEASE DATASET")
    print("=" * 60)

    with open(DISEASE_JSON, 'r') as f:
        data = json.load(f)

    import numpy as np

    image_lookup = {img['id']: img for img in data['images']}

    tiny_boxes     = []
    huge_boxes     = []
    overflow_boxes = []

    for ann in data['annotations']:
        img    = image_lookup[ann['image_id']]
        x, y, w, h = ann['bbox']
        iw, ih = img['width'], img['height']

        if w < 10 or h < 10:
            tiny_boxes.append(ann['id'])
        if w > iw * 0.5 or h > ih * 0.5:
            huge_boxes.append(ann['id'])
        if x < 0 or y < 0 or (x + w) > iw or (y + h) > ih:
            overflow_boxes.append(ann['id'])

    print(f"\nTiny boxes (<10px):         {len(tiny_boxes)}")
    print(f"Huge boxes (>50% of image): {len(huge_boxes)}")
    print(f"Overflow boxes:             {len(overflow_boxes)}")

    # duplicates
    seen       = set()
    duplicates = []
    for ann in data['annotations']:
        key = (
            ann['image_id'],
            ann['category_id_1'],
            ann['category_id_2'],
            ann['category_id_3'],
            round(ann['bbox'][0], 1),
            round(ann['bbox'][1], 1)
        )
        if key in seen:
            duplicates.append(ann['id'])
        seen.add(key)

    print(f"Duplicate annotations:      {len(duplicates)}")

    # unannotated images
    annotated_ids   = set(ann['image_id'] for ann in data['annotations'])
    all_ids         = set(img['id'] for img in data['images'])
    unannotated     = all_ids - annotated_ids

    print(f"Unannotated images:         {len(unannotated)}")

    if (len(tiny_boxes) == 0 and len(overflow_boxes) == 0
            and len(duplicates) == 0):
        print("\n✓ All quality checks passed — dataset is clean")
    else:
        print("\n⚠ Issues found — review before training")


if __name__ == '__main__':
    explore_disease_dataset()
    explore_enumeration_dataset()
    run_data_quality_checks()
