"""
split_data.py
-------------
Splits the converted YOLO format datasets into
train and validation sets (80/20 split).

Copies both images and label txt files into
organised train/ and val/ subfolders ready
for YOLOv8 training.

Dataset: DentEX Challenge Dataset (CC0 1.0 Public Domain)
Author: Deepa Bharani
"""

import os
import shutil
import random


def create_train_val_split(
    images_source_dir,
    labels_source_dir,
    output_dir,
    val_split=0.2,
    seed=42
):
    """
    Split image-label pairs into train and validation sets.

    Args:
        images_source_dir: folder containing source PNG images
        labels_source_dir: folder containing YOLO txt label files
        output_dir: root output folder (creates images/ and labels/ inside)
        val_split: fraction of data for validation (default 0.2 = 20%)
        seed: random seed for reproducibility (default 42)

    Returns:
        tuple: (train_count, val_count)
    """
    random.seed(seed)

    # get all label files
    label_files = [
        f for f in os.listdir(labels_source_dir)
        if f.endswith('.txt')
    ]

    # only keep labels that have a matching image
    valid_pairs = []
    for label_file in label_files:
        image_file = label_file.replace('.txt', '.png')
        image_path = os.path.join(images_source_dir, image_file)
        if os.path.exists(image_path):
            valid_pairs.append(label_file)

    print(f"Valid image-label pairs found: {len(valid_pairs)}")

    # shuffle and split
    random.shuffle(valid_pairs)
    val_size   = int(len(valid_pairs) * val_split)
    train_size = len(valid_pairs) - val_size

    train_files = valid_pairs[:train_size]   # first 80%
    val_files   = valid_pairs[train_size:]   # last 20%

    print(f"Train: {len(train_files)} images")
    print(f"Val:   {len(val_files)} images")

    # clear existing output folders and recreate
    for split in ['train', 'val']:
        img_dir = os.path.join(output_dir, 'images', split)
        lbl_dir = os.path.join(output_dir, 'labels', split)

        for folder in [img_dir, lbl_dir]:
            if os.path.exists(folder):
                shutil.rmtree(folder)
            os.makedirs(folder, exist_ok=True)

    # copy files to split folders
    def copy_files(file_list, split_name):
        for i, label_file in enumerate(file_list):
            image_file = label_file.replace('.txt', '.png')

            src_img = os.path.join(images_source_dir, image_file)
            dst_img = os.path.join(
                output_dir, 'images', split_name, image_file)

            src_lbl = os.path.join(labels_source_dir, label_file)
            dst_lbl = os.path.join(
                output_dir, 'labels', split_name, label_file)

            shutil.copy2(src_img, dst_img)
            shutil.copy2(src_lbl, dst_lbl)

    print(f"\nCopying train files...")
    copy_files(train_files, 'train')
    print(f"Copying val files...")
    copy_files(val_files, 'val')

    # verify counts
    train_images = len(os.listdir(
        os.path.join(output_dir, 'images', 'train')))
    val_images   = len(os.listdir(
        os.path.join(output_dir, 'images', 'val')))
    train_labels = len(os.listdir(
        os.path.join(output_dir, 'labels', 'train')))
    val_labels   = len(os.listdir(
        os.path.join(output_dir, 'labels', 'val')))

    print(f"\nVerification:")
    print(f"  Train images: {train_images} | Train labels: {train_labels}")
    print(f"  Val images:   {val_images}   | Val labels:   {val_labels}")

    if train_images == train_labels and val_images == val_labels:
        print("✓ Images and labels match perfectly")
    else:
        print("⚠ Mismatch — investigate before training")

    return len(train_files), len(val_files)


if __name__ == '__main__':

    # ── disease dataset split ────────────────────────────────────────────────
    print("=" * 50)
    print("DISEASE DATASET — TRAIN/VAL SPLIT")
    print("=" * 50)

    create_train_val_split(
        images_source_dir = r"C:\Users\bhara\vlm_project\quadrant-enumeration-disease\xrays",
        labels_source_dir = r"C:\Users\bhara\vlm_project\data\yolo_disease\labels",
        output_dir        = r"C:\Users\bhara\vlm_project\data\yolo_disease",
        val_split         = 0.2,
        seed              = 42
    )

    # ── enumeration dataset split ────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("ENUMERATION DATASET — TRAIN/VAL SPLIT")
    print("=" * 50)

    create_train_val_split(
        images_source_dir = r"C:\Users\bhara\vlm_project\quadrant_enumeration\xrays",
        labels_source_dir = r"C:\Users\bhara\vlm_project\data\yolo_enumeration\labels",
        output_dir        = r"C:\Users\bhara\vlm_project\data\yolo_enumeration",
        val_split         = 0.2,
        seed              = 42
    )
