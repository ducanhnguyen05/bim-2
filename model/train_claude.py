#!/usr/bin/env python3
"""
Enhanced YOLOv8 Training Script for Electrical Symbol Detection
Improvements:
- Data augmentation
- Better hyperparameters
- Learning rate scheduling
- Model comparison options
- Resume training capability
"""

from ultralytics import YOLO
import os
from pathlib import Path
import torch

# ============ CONFIGURATION ============

# Paths
DATA_YAML = "/home/user/persistent/BIMBOM/yolov8_dataset_latest/data.yaml"
PROJECT_DIR = '/home/user/persistent/BIMBOM/yolo_runs_claude_latest'
RUN_NAME = 'detector_enhanced'

# Model Configuration
MODEL_SIZE = 'n'  # Options: n (nano), s (small), m (medium), l (large), x (xlarge)
# For better accuracy, try 's' or 'm' if you have GPU memory

# Training Parameters
EPOCHS = 100  # Increased from 100
IMG_SIZE = 1024  # Good for detailed drawings
BATCH_SIZE = 16  # Adjust based on GPU memory
DEVICE = 0  # GPU 0, or 'cpu' for CPU

# Advanced Settings
PATIENCE = 30  # Early stopping patience (increased from 20)
SAVE_PERIOD = 10  # Save checkpoint every N epochs

# Resume Training (set to path if you want to continue from checkpoint)
RESUME = False  # Set to True and provide path below if resuming
RESUME_PATH = None  # e.g., '/path/to/weights/last.pt'

# Data Augmentation (Important for small datasets!)
AUGMENT = {
    'hsv_h': 0.015,      # HSV Hue augmentation (fraction)
    'hsv_s': 0.7,        # HSV Saturation augmentation (fraction)
    'hsv_v': 0.4,        # HSV Value augmentation (fraction)
    'degrees': 0.0,      # Image rotation (+/- degrees) - SET TO 0 for architectural drawings
    'translate': 0.1,    # Image translation (+/- fraction)
    'scale': 0.5,        # Image scale (+/- gain)
    'shear': 0.0,        # Image shear (+/- degrees) - SET TO 0 for architectural drawings
    'perspective': 0.0,  # Image perspective (+/- fraction) - SET TO 0 for architectural drawings
    'flipud': 0.0,       # Image flip up-down (probability) - SET TO 0 for text-containing drawings
    'fliplr': 0.5,       # Image flip left-right (probability)
    'mosaic': 1.0,       # Mosaic augmentation (probability)
    'mixup': 0.0,        # MixUp augmentation (probability)
    'copy_paste': 0.0,   # Copy-paste augmentation (probability)
}

# Optimizer Settings
OPTIMIZER = 'AdamW'  # Options: 'SGD', 'Adam', 'AdamW', 'RMSProp'
LEARNING_RATE = 0.01  # Initial learning rate
MOMENTUM = 0.937      # Momentum (for SGD)
WEIGHT_DECAY = 0.0005 # Weight decay

# Loss Weights (fine-tune these for better detection)
BOX_LOSS_GAIN = 7.5    # Box loss gain
CLS_LOSS_GAIN = 0.5    # Classification loss gain
DFL_LOSS_GAIN = 1.5    # Distribution Focal Loss gain

# Confidence & IoU Thresholds (for validation)
CONF_THRESHOLD = 0.001  # Confidence threshold (lower = more sensitive)
IOU_THRESHOLD = 0.6     # NMS IoU threshold

# =======================================

print("="*70)
print("Enhanced YOLOv8 Training Configuration")
print("="*70)
print(f"Data config:        {DATA_YAML}")
print(f"Model size:         YOLOv8{MODEL_SIZE}")
print(f"Epochs:             {EPOCHS}")
print(f"Image size:         {IMG_SIZE}")
print(f"Batch size:         {BATCH_SIZE}")
print(f"Device:             {'GPU' if DEVICE != 'cpu' else 'CPU'} {DEVICE}")
print(f"Optimizer:          {OPTIMIZER}")
print(f"Learning rate:      {LEARNING_RATE}")
print(f"Early stopping:     {PATIENCE} epochs")
print(f"Data augmentation:  {'Enabled' if AUGMENT else 'Disabled'}")
print(f"Resume training:    {RESUME}")
print("="*70)

def train_model():
    """Train YOLOv8 model with enhanced settings"""
    
    # Check if data.yaml exists
    if not os.path.exists(DATA_YAML):
        print(f"❌ Error: data.yaml not found at {DATA_YAML}")
        return
    
    # Load model (pretrained or resume)
    if RESUME and RESUME_PATH and os.path.exists(RESUME_PATH):
        print(f"\n📦 Resuming training from: {RESUME_PATH}")
        model = YOLO(RESUME_PATH)
    else:
        print(f"\n📦 Loading pretrained YOLOv8{MODEL_SIZE} model...")
        model = YOLO(f'yolov8{MODEL_SIZE}.pt')
    
    # Check GPU availability (use local variable)
    device = DEVICE
    if device != 'cpu':
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
            print(f"   Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("⚠️  GPU not available, falling back to CPU")
            device = 'cpu'
    
    # Train the model
    print("\n🚀 Starting enhanced training...")
    print("=" * 70)
    
    try:
        results = model.train(
            # Data
            data=DATA_YAML,
            epochs=EPOCHS,
            imgsz=IMG_SIZE,
            batch=BATCH_SIZE,
            device=device,  # Use local variable
            
            # Output
            project=PROJECT_DIR,
            name=RUN_NAME,
            exist_ok=True,
            save=True,
            save_period=SAVE_PERIOD,
            
            # Training settings
            patience=PATIENCE,
            optimizer=OPTIMIZER,
            lr0=LEARNING_RATE,
            lrf=0.01,  # Final learning rate (lr0 * lrf)
            momentum=MOMENTUM,
            weight_decay=WEIGHT_DECAY,
            warmup_epochs=3.0,  # Warmup epochs
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            
            # Loss weights
            box=BOX_LOSS_GAIN,
            cls=CLS_LOSS_GAIN,
            dfl=DFL_LOSS_GAIN,
            
            # Augmentation
            hsv_h=AUGMENT['hsv_h'],
            hsv_s=AUGMENT['hsv_s'],
            hsv_v=AUGMENT['hsv_v'],
            degrees=AUGMENT['degrees'],
            translate=AUGMENT['translate'],
            scale=AUGMENT['scale'],
            shear=AUGMENT['shear'],
            perspective=AUGMENT['perspective'],
            flipud=AUGMENT['flipud'],
            fliplr=AUGMENT['fliplr'],
            mosaic=AUGMENT['mosaic'],
            mixup=AUGMENT['mixup'],
            copy_paste=AUGMENT['copy_paste'],
            
            # Validation
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
            
            # Other
            verbose=True,
            plots=True,
            val=True,  # Validate during training
            resume=RESUME,
            amp=True,  # Automatic Mixed Precision (faster training)
            fraction=1.0,  # Use 100% of training data
        )
        
        print("\n" + "="*70)
        print("✅ Training completed successfully!")
        print("="*70)
        
        # Get output paths
        weights_dir = Path(PROJECT_DIR) / RUN_NAME / "weights"
        best_model = weights_dir / "best.pt"
        last_model = weights_dir / "last.pt"
        
        print(f"Best model:     {best_model}")
        print(f"Last model:     {last_model}")
        print(f"Results folder: {Path(PROJECT_DIR) / RUN_NAME}")
        print("="*70)
        
        # Validate on validation set
        print("\n📊 Running final validation...")
        metrics = model.val()
        
        print("\n" + "="*70)
        print("Final Validation Metrics")
        print("="*70)
        print(f"mAP50 (IoU=0.5):     {metrics.box.map50:.4f}  (Higher is better, max 1.0)")
        print(f"mAP50-95:            {metrics.box.map:.4f}  (Higher is better, max 1.0)")
        print(f"Precision:           {metrics.box.mp:.4f}  (Higher is better, max 1.0)")
        print(f"Recall:              {metrics.box.mr:.4f}  (Higher is better, max 1.0)")
        
        # Per-class metrics
        if hasattr(metrics.box, 'ap_class_index'):
            print("\nPer-Class Performance:")
            for i, cls_idx in enumerate(metrics.box.ap_class_index):
                class_name = model.names[int(cls_idx)]
                class_map50 = metrics.box.maps[i]
                print(f"  {class_name:15s}: mAP50 = {class_map50:.4f}")
        
        print("="*70)
        
        # Performance interpretation
        print("\n📈 Performance Interpretation:")
        if metrics.box.map50 > 0.9:
            print("  🎉 Excellent! Model is performing very well.")
        elif metrics.box.map50 > 0.7:
            print("  ✅ Good performance. Model should work well.")
        elif metrics.box.map50 > 0.5:
            print("  ⚠️  Moderate performance. Consider more training data or tuning.")
        else:
            print("  ❌ Poor performance. Needs more training data or better augmentation.")
        
        print("\n💡 Tips to improve:")
        if metrics.box.mr < 0.7:
            print("  - Low recall: Model is missing detections")
            print("    → Lower confidence threshold during inference")
            print("    → Add more training examples")
        if metrics.box.mp < 0.7:
            print("  - Low precision: Model has false positives")
            print("    → Increase confidence threshold during inference")
            print("    → Add negative examples to training")
        
        print("="*70)
        
        return model, best_model
        
    except Exception as e:
        print(f"\n❌ Error during training: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def compare_models():
    """Optional: Compare different model sizes"""
    print("\n" + "="*70)
    print("Model Size Comparison Guide")
    print("="*70)
    print("Model  | Speed    | Accuracy | Parameters | Use Case")
    print("-------|----------|----------|------------|---------------------------")
    print("Nano   | Fastest  | Good     | 3.2M       | Real-time, edge devices")
    print("Small  | Fast     | Better   | 11.2M      | Balanced performance")
    print("Medium | Moderate | Best     | 25.9M      | High accuracy needed")
    print("Large  | Slow     | Best+    | 43.7M      | Maximum accuracy")
    print("XLarge | Slowest  | Best++   | 68.2M      | Research/benchmarking")
    print("="*70)
    print(f"\nCurrently using: YOLOv8{MODEL_SIZE}")
    print("\nRecommendation for electrical symbols:")
    print("  - Start with 'n' (nano) for fast experimentation")
    print("  - Use 's' (small) for production with good accuracy")
    print("  - Try 'm' (medium) if you have GPU and need best accuracy")
    print("="*70)

if __name__ == "__main__":
    try:
        # Show model comparison
        compare_models()
        
        # Confirm settings
        print("\n⏳ Starting training in 3 seconds...")
        print("   Press Ctrl+C to cancel\n")
        import time
        time.sleep(3)
        
        # Train
        model, best_model_path = train_model()
        
        if model and best_model_path:
            print("\n" + "="*70)
            print("✅ Training Complete!")
            print("="*70)
            print("\nNext steps:")
            print(f"1. Test model: python test_yolo.py")
            print(f"   Model path: {best_model_path}")
            print("\n2. Predict on new images:")
            print(f"   python predict_single_image.py")
            print("\n3. If performance is poor:")
            print("   - Check validation metrics above")
            print("   - Try lowering confidence threshold")
            print("   - Generate more training data")
            print("   - Consider manual annotation of real drawings")
            print("="*70)
        
    except KeyboardInterrupt:
        print("\n\n❌ Training cancelled by user")
    except Exception as e:
        print(f"\n❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()