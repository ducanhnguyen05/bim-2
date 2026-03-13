#!/usr/bin/env python3
"""
Dataset Health Check and Repair Tool
Finds and fixes:
- Corrupt images
- Images that are too large
- Mismatched image-label pairs
"""

import os
from PIL import Image
import cv2
from pathlib import Path
import shutil

# Configuration
DATASET_DIR = input("Enter dataset directory (e.g., /home/user/persistent/BIMBOM/yolov8_dataset3): ").strip()
MAX_IMAGE_PIXELS = 178956970  # Set higher limit (default is ~89M pixels)
BACKUP_DIR = f"{DATASET_DIR}_backup_corrupt"

print("="*70)
print("Dataset Health Check")
print("="*70)
print(f"Dataset: {DATASET_DIR}")
print(f"Max pixels: {MAX_IMAGE_PIXELS:,}")
print("="*70)

# Set PIL limit
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

def check_image(image_path):
    """Check if image is valid and return issues"""
    issues = []
    
    try:
        # Try opening with PIL
        img = Image.open(image_path)
        width, height = img.size
        pixels = width * height
        
        # Check size
        if pixels > 89478485:  # Default PIL limit
            issues.append(f"Large image: {width}x{height} = {pixels:,} pixels")
        
        # Try loading
        img.verify()
        
        # Try opening again (verify closes the file)
        img = Image.open(image_path)
        img.load()
        
    except Exception as e:
        issues.append(f"Corrupt/unreadable: {e}")
    
    return issues

def check_dataset():
    """Scan entire dataset for issues"""
    
    splits = ['train', 'val', 'test']
    all_issues = {}
    
    for split in splits:
        images_dir = os.path.join(DATASET_DIR, 'images', split)
        labels_dir = os.path.join(DATASET_DIR, 'labels', split)
        
        if not os.path.exists(images_dir):
            print(f"⚠️  {split} split not found, skipping...")
            continue
        
        print(f"\n🔍 Checking {split} split...")
        
        image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
        
        for i, img_file in enumerate(image_files):
            if (i + 1) % 100 == 0:
                print(f"  Checked {i+1}/{len(image_files)} images...")
            
            img_path = os.path.join(images_dir, img_file)
            issues = check_image(img_path)
            
            if issues:
                all_issues[img_path] = issues
                
            # Check for matching label
            label_file = img_file.replace('.png', '.txt').replace('.jpg', '.txt').replace('.jpeg', '.txt')
            label_path = os.path.join(labels_dir, label_file)
            
            if not os.path.exists(label_path):
                if img_path not in all_issues:
                    all_issues[img_path] = []
                all_issues[img_path].append("Missing label file")
    
    return all_issues

def resize_large_image(image_path, max_pixels=89478485):
    """Resize image to be under pixel limit while maintaining aspect ratio"""
    try:
        img = Image.open(image_path)
        width, height = img.size
        pixels = width * height
        
        if pixels <= max_pixels:
            return False  # No resize needed
        
        # Calculate scale factor
        scale = (max_pixels / pixels) ** 0.5
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        print(f"  Resizing: {width}x{height} → {new_width}x{new_height}")
        
        # Resize
        img_resized = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        # Save
        img_resized.save(image_path)
        
        return True
        
    except Exception as e:
        print(f"  ❌ Failed to resize: {e}")
        return False

def fix_issues(issues):
    """Fix or remove problematic images"""
    
    if not issues:
        print("\n✅ No issues found!")
        return
    
    print(f"\n" + "="*70)
    print(f"Found {len(issues)} problematic images")
    print("="*70)
    
    # Create backup directory
    os.makedirs(BACKUP_DIR, exist_ok=True)
    print(f"\n📁 Backup directory: {BACKUP_DIR}")
    
    for img_path, img_issues in issues.items():
        print(f"\n📄 {Path(img_path).name}")
        for issue in img_issues:
            print(f"   ⚠️  {issue}")
        
        # Determine action
        has_corrupt = any('Corrupt' in issue or 'unreadable' in issue for issue in img_issues)
        has_large = any('Large image' in issue for issue in img_issues)
        has_missing_label = any('Missing label' in issue for issue in img_issues)
        
        if has_corrupt:
            # Corrupt image - move to backup
            print(f"   🗑️  Moving corrupt image to backup...")
            backup_path = os.path.join(BACKUP_DIR, Path(img_path).name)
            shutil.move(img_path, backup_path)
            
            # Also move label if exists
            label_path = img_path.replace('/images/', '/labels/').replace('.png', '.txt').replace('.jpg', '.txt').replace('.jpeg', '.txt')
            if os.path.exists(label_path):
                label_backup = os.path.join(BACKUP_DIR, Path(label_path).name)
                shutil.move(label_path, label_backup)
        
        elif has_large:
            # Large image - resize
            print(f"   📐 Resizing image...")
            success = resize_large_image(img_path)
            if success:
                print(f"   ✅ Resized successfully")
            else:
                print(f"   ❌ Resize failed, moving to backup...")
                backup_path = os.path.join(BACKUP_DIR, Path(img_path).name)
                shutil.move(img_path, backup_path)
        
        elif has_missing_label:
            # Missing label - move to backup
            print(f"   🗑️  Moving image with missing label to backup...")
            backup_path = os.path.join(BACKUP_DIR, Path(img_path).name)
            shutil.move(img_path, backup_path)

def summary_stats():
    """Show dataset statistics after cleanup"""
    
    print("\n" + "="*70)
    print("Dataset Statistics After Cleanup")
    print("="*70)
    
    splits = ['train', 'val', 'test']
    total_images = 0
    total_labels = 0
    
    for split in splits:
        images_dir = os.path.join(DATASET_DIR, 'images', split)
        labels_dir = os.path.join(DATASET_DIR, 'labels', split)
        
        if os.path.exists(images_dir):
            images = len([f for f in os.listdir(images_dir) if f.endswith(('.png', '.jpg', '.jpeg'))])
            labels = len([f for f in os.listdir(labels_dir) if f.endswith('.txt')]) if os.path.exists(labels_dir) else 0
            
            print(f"{split:10s}: {images:5d} images, {labels:5d} labels")
            total_images += images
            total_labels += labels
    
    print("-"*70)
    print(f"{'Total':10s}: {total_images:5d} images, {total_labels:5d} labels")
    print("="*70)
    
    if total_images != total_labels:
        print("\n⚠️  Warning: Image and label counts don't match!")
        print("   Check for missing labels.")
    else:
        print("\n✅ All images have matching labels!")

# Main execution
if __name__ == "__main__":
    
    if not os.path.exists(DATASET_DIR):
        print(f"❌ Error: Dataset directory not found: {DATASET_DIR}")
        exit(1)
    
    # Check dataset
    print("\n🔍 Scanning dataset for issues...")
    issues = check_dataset()
    
    if not issues:
        print("\n" + "="*70)
        print("✅ Dataset is healthy! No issues found.")
        print("="*70)
        summary_stats()
        exit(0)
    
    # Show issues
    print("\n" + "="*70)
    print("Issues Found:")
    print("="*70)
    
    issue_types = {}
    for img_path, img_issues in issues.items():
        for issue in img_issues:
            issue_type = issue.split(':')[0]
            issue_types[issue_type] = issue_types.get(issue_type, 0) + 1
    
    for issue_type, count in sorted(issue_types.items()):
        print(f"  {issue_type}: {count}")
    
    # Ask for confirmation
    print("\n" + "="*70)
    response = input("\nFix these issues? (yes/no): ").strip().lower()
    
    if response in ['yes', 'y']:
        fix_issues(issues)
        summary_stats()
        
        print("\n" + "="*70)
        print("✅ Dataset cleanup complete!")
        print("="*70)
        print("\nNext steps:")
        print("1. Check backup folder for removed files")
        print("2. Review resized images if needed")
        print("3. Restart training")
        print("="*70)
    else:
        print("\n❌ Cancelled. No changes made.")