import os
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split

def prepare_binary_classification_dataset(source_dirs, output_dir, class_mapping):
    """
    Prepare binary classification dataset from source directories.

    Args:
        source_dirs: List of source directories containing class folders
        output_dir: Output directory for the dataset
        class_mapping: Dict mapping class names to binary classes
    """
    # Create output directories
    for split in ['train', 'val']:
        for cls in class_mapping.values():
            os.makedirs(os.path.join(output_dir, split, cls), exist_ok=True)

    # Collect all images
    all_images = []
    all_labels = []

    for source_dir in source_dirs:
        for cls_name, binary_cls in class_mapping.items():
            cls_path = os.path.join(source_dir, cls_name)
            if os.path.exists(cls_path):
                for img_file in os.listdir(cls_path):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        all_images.append(os.path.join(cls_path, img_file))
                        all_labels.append(binary_cls)

    # Split into train/val
    train_images, val_images, train_labels, val_labels = train_test_split(
        all_images, all_labels, test_size=0.2, stratify=all_labels, random_state=42
    )

    # Copy files
    def copy_files(images, labels, split):
        for img_path, label in zip(images, labels):
            dst_dir = os.path.join(output_dir, split, label)
            shutil.copy2(img_path, dst_dir)

    copy_files(train_images, train_labels, 'train')
    copy_files(val_images, val_labels, 'val')

    print(f"Dataset prepared in {output_dir}")
    print(f"Train: {len(train_images)} images")
    print(f"Val: {len(val_images)} images")

if __name__ == "__main__":
    # Prepare ripe/unripe dataset
    ripe_unripe_mapping = {
        'freshapples': 'ripe',
        'unripe apple': 'unripe'
    }
    prepare_binary_classification_dataset(
        ['data2/train', 'data2/test'],
        'ripe_unripe_classification',
        ripe_unripe_mapping
    )

    # Prepare fresh/rotten dataset
    fresh_rotten_mapping = {
        'freshapples': 'fresh',
        'rottenapples': 'rotten'
    }
    prepare_binary_classification_dataset(
        ['data2/train', 'data2/test'],
        'fresh_rotten_classification',
        fresh_rotten_mapping
    )

    print("Classification datasets prepared successfully!")
