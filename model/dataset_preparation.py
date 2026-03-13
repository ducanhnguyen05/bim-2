#!/usr/bin/env python3
"""
Script to convert Darknet YOLO format to YOLOv8 format and split dataset
"""

import os
import shutil
from pathlib import Path
import random

# Configuration
SOURCE_DIR = "/home/user/persistent/BIMBOM/symbols_dataset/obj_train_data"  # Directory containing .png images and .txt labels
OUTPUT_DIR = "/home/user/persistent/BIMBOM/yolov8_dataset2"

# Split ratios
TRAIN_RATIO = 0.6  # 60% for training (about 19 images)
VAL_RATIO = 0.2    # 20% for validation (about 6 images)
TEST_RATIO = 0.2   # 20% for testing (about 6 images)

# Class information
CLASS_NAMES = [
    "antenna","junction_box","lamp_point","lamp_point2","light_diamond","light_dot",
    "smoke_alarm","socket","switch_diamond","switch_double","switch","T","transformer"
]

print("="*60)
print("YOLOv8 Dataset Preparation")
print("="*60)
print(f"Source directory: {SOURCE_DIR}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"Split: Train={TRAIN_RATIO*100}%, Val={VAL_RATIO*100}%, Test={TEST_RATIO*100}%")
print("="*60)

# Create output directory structure
def create_directory_structure(base_dir):
    """Create YOLOv8 directory structure"""
    dirs = [
        f"{base_dir}/images/train",
        f"{base_dir}/images/val",
        f"{base_dir}/images/test",
        f"{base_dir}/labels/train",
        f"{base_dir}/labels/val",
        f"{base_dir}/labels/test",
    ]
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
    print("✓ Created directory structure")

# Get all image files
def get_image_files(source_dir):
    """Get all PNG image files"""
    image_files = sorted([f for f in os.listdir(source_dir) if f.endswith('.png')])
    print(f"✓ Found {len(image_files)} images")
    return image_files

# Split dataset
def split_dataset(image_files, train_ratio, val_ratio, test_ratio):
    """Split images into train, val, test sets"""
    random.seed(42)  # For reproducibility
    random.shuffle(image_files)
    
    total = len(image_files)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    
    train_files = image_files[:train_size]
    val_files = image_files[train_size:train_size + val_size]
    test_files = image_files[train_size + val_size:]
    
    print(f"✓ Split: Train={len(train_files)}, Val={len(val_files)}, Test={len(test_files)}")
    return train_files, val_files, test_files

# Copy files to appropriate directories
def copy_files(source_dir, output_dir, file_list, split_name):
    """Copy image and label files to output directory"""
    for filename in file_list:
        # Copy image
        src_img = os.path.join(source_dir, filename)
        dst_img = os.path.join(output_dir, f"images/{split_name}", filename)
        shutil.copy2(src_img, dst_img)
        
        # Copy label
        label_filename = filename.replace('.png', '.txt')
        src_label = os.path.join(source_dir, label_filename)
        dst_label = os.path.join(output_dir, f"labels/{split_name}", label_filename)
        
        if os.path.exists(src_label):
            shutil.copy2(src_label, dst_label)
        else:
            print(f"⚠️  Warning: Label file not found for {filename}")
    
    print(f"✓ Copied {len(file_list)} files to {split_name} set")

# Create data.yaml file
def create_data_yaml(output_dir, class_names):
    """Create YOLOv8 data.yaml configuration file"""
    yaml_content = f"""# YOLOv8 Dataset Configuration
path: {output_dir}
train: images/train
val: images/val
test: images/test

# Classes
nc: {len(class_names)}
names: {class_names}
"""
    
    yaml_path = os.path.join(output_dir, "data.yaml")
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"✓ Created data.yaml at {yaml_path}")
    return yaml_path

# Main execution
def main():
    if not os.path.exists(SOURCE_DIR):
        print(f"❌ Error: Source directory not found: {SOURCE_DIR}")
        return
    
    # Create directory structure
    create_directory_structure(OUTPUT_DIR)
    
    # Get image files
    image_files = get_image_files(SOURCE_DIR)
    
    if len(image_files) == 0:
        print("❌ Error: No PNG images found in source directory")
        return
    
    # Split dataset
    train_files, val_files, test_files = split_dataset(
        image_files, TRAIN_RATIO, VAL_RATIO, TEST_RATIO
    )
    
    # Copy files
    copy_files(SOURCE_DIR, OUTPUT_DIR, train_files, 'train')
    copy_files(SOURCE_DIR, OUTPUT_DIR, val_files, 'val')
    copy_files(SOURCE_DIR, OUTPUT_DIR, test_files, 'test')
    
    # Create data.yaml
    yaml_path = create_data_yaml(OUTPUT_DIR, CLASS_NAMES)
    
    print("\n" + "="*60)
    print("✅ Dataset preparation complete!")
    print("="*60)
    print(f"Dataset location: {OUTPUT_DIR}")
    print(f"Configuration file: {yaml_path}")
    print("\nDataset statistics:")
    print(f"  Training images:   {len(train_files)}")
    print(f"  Validation images: {len(val_files)}")
    print(f"  Test images:       {len(test_files)}")
    print(f"  Total images:      {len(image_files)}")
    print("="*60)
    print("\nNext steps:")
    print("1. Run 'python train_yolo.py' to start training")
    print("2. After training, run 'python test_yolo.py' to evaluate on test set")
    print("="*60)

if __name__ == "__main__":
    main()