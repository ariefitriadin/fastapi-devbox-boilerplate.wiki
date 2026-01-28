# YOLO Custom Training Tutorial

Learn how to train YOLO on your own custom dataset to detect specific objects for your unique use case.

---

## 🎯 What You'll Learn

By the end of this tutorial, you'll be able to:

- ✅ **Prepare custom datasets** - Collect and organize your images
- ✅ **Annotate images** - Label objects with bounding boxes
- ✅ **Configure training** - Set up YOLO training parameters
- ✅ **Train custom models** - Fine-tune YOLO on your data
- ✅ **Evaluate performance** - Test and validate your model
- ✅ **Deploy custom models** - Use in your FastAPI application
- ✅ **Optimize results** - Improve accuracy and performance

---

## 📋 Why Custom Training?

While pre-trained YOLO models can detect 80 common objects (person, car, dog, etc.), you may need to detect:

- **Specific products** - Your company's products or parts
- **Medical images** - X-rays, CT scans, cell types
- **Industrial defects** - Manufacturing defects, cracks
- **Custom objects** - Logos, documents, specialized equipment
- **Domain-specific items** - Agricultural crops, wildlife species

**Example Use Cases:**
- 🏭 Quality control in manufacturing
- 🏥 Medical imaging diagnostics
- 🌾 Agricultural pest detection
- 🚗 Automotive part identification
- 📦 Custom package recognition

---

## 📝 Prerequisites

Before starting, ensure you have:

1. ✅ Completed the [YOLO Detection Tutorial](YOLO-Detection.md)
2. ✅ Python 3.8+ and poetry installed
3. ✅ GPU with CUDA (recommended but not required)
4. ✅ At least 100 images of your target objects
5. ✅ 10+ GB free disk space

---

## 🗂️ Step 1: Understand Dataset Requirements

### Minimum Dataset Size

| Objects per Image | Minimum Images | Recommended Images |
|-------------------|----------------|-------------------|
| 1-2 objects | 100 | 300+ |
| 3-5 objects | 200 | 500+ |
| 6-10 objects | 300 | 1000+ |
| 10+ objects | 500 | 2000+ |

### Dataset Quality Guidelines

**Good Dataset:**
- ✅ Variety of angles and distances
- ✅ Different lighting conditions
- ✅ Various backgrounds
- ✅ Mix of object sizes
- ✅ Include edge cases

**Poor Dataset:**
- ❌ All similar angles
- ❌ Same lighting/background
- ❌ Only one object size
- ❌ Missing difficult cases

### YOLO Dataset Format

YOLO uses a simple format:

```
dataset/
├── images/
│   ├── train/
│   │   ├── img1.jpg
│   │   ├── img2.jpg
│   │   └── ...
│   └── val/
│       ├── img100.jpg
│       └── ...
└── labels/
    ├── train/
    │   ├── img1.txt
    │   ├── img2.txt
    │   └── ...
    └── val/
        ├── img100.txt
        └── ...
```

**Label Format (per line in .txt file):**
```
<class_id> <x_center> <y_center> <width> <height>
```

All values are normalized (0.0 to 1.0):
```
0 0.5 0.5 0.3 0.4
1 0.2 0.3 0.15 0.25
```

Where:
- `class_id`: Integer class ID (0-indexed)
- `x_center`, `y_center`: Center point of box (relative to image size)
- `width`, `height`: Box dimensions (relative to image size)

---

## 📸 Step 2: Collect Your Dataset

### Option A: Take Your Own Photos

**Best Practices:**

```bash
# Create collection script
mkdir -p dataset/raw_images
cd dataset/raw_images
```

**Photography Tips:**
1. **Multiple Angles** - Top, side, front, back, diagonal
2. **Various Distances** - Close-up, medium, far away
3. **Different Lighting** - Natural light, artificial, shadows
4. **Backgrounds** - Clean, cluttered, indoor, outdoor
5. **Object States** - Different colors, sizes, conditions

**Quick Collection:**
```python
# collect_images.py - Use webcam to collect training images
import cv2
import os
from datetime import datetime

def collect_images(output_dir="dataset/raw_images", num_images=100):
    """Collect images from webcam"""
    os.makedirs(output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(0)
    count = 0
    
    print(f"Press SPACE to capture image ({num_images} needed)")
    print("Press Q to quit")
    
    while count < num_images:
        ret, frame = cap.read()
        if not ret:
            break
        
        cv2.putText(frame, f"Images: {count}/{num_images}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Collect Images', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord(' '):  # Space to capture
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{output_dir}/img_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            count += 1
            print(f"Saved: {filename}")
        
        elif key == ord('q'):  # Q to quit
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\nCollected {count} images!")

if __name__ == "__main__":
    collect_images(num_images=100)
```

### Option B: Download Existing Dataset

**Public Datasets:**
- [Roboflow Universe](https://universe.roboflow.com/) - 100,000+ datasets
- [Open Images](https://storage.googleapis.com/openimages/web/index.html) - Google's dataset
- [COCO Dataset](https://cocodataset.org/) - Common objects
- [Kaggle Datasets](https://www.kaggle.com/datasets) - Various domains

**Download Example:**
```bash
# Install roboflow
pip install roboflow

# Download dataset
python -c "
from roboflow import Roboflow
rf = Roboflow(api_key='YOUR_API_KEY')
project = rf.workspace('workspace-name').project('project-name')
dataset = project.version(1).download('yolov8')
"
```

### Option C: Web Scraping (Use Responsibly)

```python
# scrape_images.py - Download images from Google Images
import requests
from bs4 import BeautifulSoup
import os

def download_images(query, num_images=100, output_dir="dataset/raw_images"):
    """Download images from Google (for educational purposes only)"""
    # Note: Consider using official APIs or datasets instead
    # This is a simplified example - real implementation needs more handling
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Use DuckDuckGo or other search engines with proper APIs
    # Or better: use Roboflow, Kaggle, or official datasets
    
    print("⚠️  Reminder: Always respect copyright and terms of service!")
    print("📚 Consider using: Roboflow Universe, Kaggle, or COCO")
```

---

## 🏷️ Step 3: Annotate Your Dataset

### Option A: LabelImg (Simple, Desktop App)

**Install:**
```bash
pip install labelImg

# Run
labelImg dataset/raw_images
```

**Usage:**
1. Open directory with images
2. Create bounding box (W key)
3. Label the object
4. Save (Ctrl+S) - creates .txt file
5. Next image (D key)

**Keyboard Shortcuts:**
- `W` - Create box
- `D` - Next image
- `A` - Previous image
- `Del` - Delete box
- `Ctrl+S` - Save

### Option B: CVAT (Web-based, Team Collaboration)

**Setup Local Instance:**
```bash
# Using Docker
git clone https://github.com/opencv/cvat
cd cvat
docker-compose up -d

# Access at http://localhost:8080
```

**Features:**
- Multi-user support
- Advanced shapes (polygons, points)
- Video annotation
- AI-assisted labeling
- Export to multiple formats

### Option C: Roboflow (Cloud, AI-Assisted)

**Steps:**
1. Create account at [Roboflow](https://roboflow.com)
2. Upload images
3. Use Smart Polygon or Auto-Label
4. Review and adjust
5. Export in YOLO format

**Advantages:**
- AI-assisted labeling (faster)
- Automatic train/val split
- Data augmentation
- Version control
- Team collaboration

### Option D: Programmatic Annotation (For Simple Cases)

```python
# simple_annotator.py - CLI annotation tool
import cv2
import os

class SimpleAnnotator:
    def __init__(self, image_dir, output_dir):
        self.image_dir = image_dir
        self.output_dir = output_dir
        self.classes = []
        self.current_class = 0
        
    def run(self):
        """Run annotation tool"""
        # Get list of images
        images = sorted([f for f in os.listdir(self.image_dir) 
                        if f.endswith(('.jpg', '.png', '.jpeg'))])
        
        print("Enter class names (comma-separated):")
        self.classes = input().strip().split(',')
        
        for img_file in images:
            self.annotate_image(img_file)
    
    def annotate_image(self, img_file):
        """Annotate single image"""
        img_path = os.path.join(self.image_dir, img_file)
        img = cv2.imread(img_path)
        
        # Draw boxes and save
        # Implementation details...
        pass

# Usage
annotator = SimpleAnnotator('dataset/raw_images', 'dataset/labels')
annotator.run()
```

---

## 📦 Step 4: Prepare Dataset Structure

### Create Dataset Configuration

**File: `dataset/data.yaml`**

```yaml
# Dataset configuration for YOLO training

# Paths (relative to this file or absolute)
path: /path/to/your/dataset  # Dataset root directory
train: images/train  # Training images (relative to 'path')
val: images/val      # Validation images (relative to 'path')
test: images/test    # Optional: test images

# Classes
names:
  0: person
  1: car
  2: dog
  # Add your custom classes here

# Number of classes
nc: 3
```

### Organize Your Dataset

```python
# organize_dataset.py - Split and organize your dataset
import os
import shutil
import random
from pathlib import Path

def organize_dataset(
    source_images_dir,
    source_labels_dir,
    output_dir,
    train_split=0.8,
    val_split=0.1,
    test_split=0.1
):
    """
    Organize dataset into train/val/test splits
    
    Args:
        source_images_dir: Directory with all images
        source_labels_dir: Directory with all labels
        output_dir: Output directory for organized dataset
        train_split: Percentage for training (0.8 = 80%)
        val_split: Percentage for validation
        test_split: Percentage for testing
    """
    
    assert abs(train_split + val_split + test_split - 1.0) < 0.001, \
        "Splits must sum to 1.0"
    
    # Create directory structure
    splits = ['train', 'val', 'test']
    for split in splits:
        Path(output_dir, 'images', split).mkdir(parents=True, exist_ok=True)
        Path(output_dir, 'labels', split).mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = [f for f in os.listdir(source_images_dir)
                   if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    # Shuffle
    random.shuffle(image_files)
    
    # Calculate split indices
    n = len(image_files)
    train_end = int(n * train_split)
    val_end = train_end + int(n * val_split)
    
    # Split files
    train_files = image_files[:train_end]
    val_files = image_files[train_end:val_end]
    test_files = image_files[val_end:]
    
    print(f"Total images: {n}")
    print(f"Train: {len(train_files)}")
    print(f"Val: {len(val_files)}")
    print(f"Test: {len(test_files)}")
    
    # Copy files to appropriate directories
    for split_name, files in [('train', train_files), 
                               ('val', val_files), 
                               ('test', test_files)]:
        print(f"\nProcessing {split_name} split...")
        
        for img_file in files:
            # Copy image
            src_img = Path(source_images_dir, img_file)
            dst_img = Path(output_dir, 'images', split_name, img_file)
            shutil.copy2(src_img, dst_img)
            
            # Copy label
            label_file = Path(img_file).stem + '.txt'
            src_label = Path(source_labels_dir, label_file)
            dst_label = Path(output_dir, 'labels', split_name, label_file)
            
            if src_label.exists():
                shutil.copy2(src_label, dst_label)
            else:
                print(f"Warning: No label for {img_file}")
    
    print("\n✅ Dataset organized successfully!")
    
    # Create data.yaml
    create_data_yaml(output_dir, train_files, val_files, test_files)


def create_data_yaml(output_dir, train_files, val_files, test_files):
    """Create data.yaml configuration file"""
    
    # Get class names from labels
    classes = set()
    label_dir = Path(output_dir, 'labels', 'train')
    
    for label_file in label_dir.glob('*.txt'):
        with open(label_file, 'r') as f:
            for line in f:
                class_id = int(line.split()[0])
                classes.add(class_id)
    
    # Prompt for class names
    print("\nEnter class names (in order, comma-separated):")
    print(f"Found {len(classes)} classes with IDs: {sorted(classes)}")
    class_names_input = input("Class names: ")
    class_names = [name.strip() for name in class_names_input.split(',')]
    
    # Create YAML content
    yaml_content = f"""# Custom Dataset Configuration
# Generated automatically

# Paths
path: {Path(output_dir).absolute()}
train: images/train
val: images/val
test: images/test

# Classes
names:
"""
    
    for i, name in enumerate(class_names):
        yaml_content += f"  {i}: {name}\n"
    
    yaml_content += f"\n# Number of classes\nnc: {len(class_names)}\n"
    
    # Save
    yaml_path = Path(output_dir, 'data.yaml')
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)
    
    print(f"\n✅ Created {yaml_path}")


if __name__ == "__main__":
    organize_dataset(
        source_images_dir="dataset/raw_images",
        source_labels_dir="dataset/raw_labels",
        output_dir="dataset/organized",
        train_split=0.8,
        val_split=0.15,
        test_split=0.05
    )
```

**Run the script:**
```bash
python organize_dataset.py
```

---

## 🎓 Step 5: Train Your Custom Model

### Basic Training Script

**File: `train_custom_yolo.py`**

```python
"""
Train custom YOLO model on your dataset
"""

from ultralytics import YOLO
import torch
from pathlib import Path

def train_custom_model(
    data_yaml="dataset/data.yaml",
    model_size="n",  # n, s, m, l, x
    epochs=100,
    batch_size=16,
    image_size=640,
    device="cuda",
    project="runs/train",
    name="custom_model"
):
    """
    Train custom YOLO model
    
    Args:
        data_yaml: Path to data.yaml configuration
        model_size: Model size (n=nano, s=small, m=medium, l=large, x=xlarge)
        epochs: Number of training epochs
        batch_size: Batch size for training
        image_size: Input image size
        device: Device to use (cuda, cpu, mps)
        project: Project directory for outputs
        name: Experiment name
    """
    
    # Check if GPU is available
    if device == "cuda" and not torch.cuda.is_available():
        print("⚠️  CUDA not available, falling back to CPU")
        device = "cpu"
    
    print(f"🚀 Starting training with YOLOv8{model_size}")
    print(f"📊 Dataset: {data_yaml}")
    print(f"🔧 Device: {device}")
    print(f"📈 Epochs: {epochs}")
    print(f"📦 Batch size: {batch_size}")
    
    # Load pre-trained model (transfer learning)
    model = YOLO(f'yolov8{model_size}.pt')
    
    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        device=device,
        project=project,
        name=name,
        
        # Training parameters
        patience=50,  # Early stopping patience
        save=True,    # Save checkpoints
        save_period=10,  # Save every N epochs
        
        # Optimizer settings
        optimizer='AdamW',
        lr0=0.01,     # Initial learning rate
        lrf=0.01,     # Final learning rate (lr0 * lrf)
        momentum=0.937,
        weight_decay=0.0005,
        
        # Augmentation
        hsv_h=0.015,  # Hue augmentation
        hsv_s=0.7,    # Saturation
        hsv_v=0.4,    # Value
        degrees=0.0,  # Rotation
        translate=0.1,  # Translation
        scale=0.5,    # Scale
        shear=0.0,    # Shear
        perspective=0.0,  # Perspective
        flipud=0.0,   # Flip up-down
        fliplr=0.5,   # Flip left-right
        mosaic=1.0,   # Mosaic augmentation
        mixup=0.0,    # Mixup augmentation
        
        # Validation
        val=True,
        plots=True,   # Generate plots
        
        # Advanced
        cache=False,  # Cache images (uses more RAM but faster)
        workers=8,    # Number of worker threads
        verbose=True,
    )
    
    print("\n✅ Training completed!")
    print(f"📁 Results saved to: {project}/{name}")
    
    return results


def evaluate_model(model_path, data_yaml):
    """Evaluate trained model"""
    model = YOLO(model_path)
    
    print("\n📊 Evaluating model...")
    metrics = model.val(data=data_yaml)
    
    print("\n📈 Validation Metrics:")
    print(f"  mAP50: {metrics.box.map50:.4f}")
    print(f"  mAP50-95: {metrics.box.map:.4f}")
    print(f"  Precision: {metrics.box.mp:.4f}")
    print(f"  Recall: {metrics.box.mr:.4f}")
    
    return metrics


if __name__ == "__main__":
    # Train model
    results = train_custom_model(
        data_yaml="dataset/data.yaml",
        model_size="n",  # Start with nano for quick testing
        epochs=100,
        batch_size=16,
        device="cuda",  # or "cpu" or "mps"
    )
    
    # Evaluate
    best_model = "runs/train/custom_model/weights/best.pt"
    evaluate_model(best_model, "dataset/data.yaml")
```

### Start Training

```bash
# Quick training (for testing)
python train_custom_yolo.py

# Or use command line directly
yolo train data=dataset/data.yaml model=yolov8n.pt epochs=100 imgsz=640
```

### Training Output

Training will create:
```
runs/train/custom_model/
├── weights/
│   ├── best.pt      # Best model weights
│   └── last.pt      # Last epoch weights
├── results.png      # Training curves
├── confusion_matrix.png
├── F1_curve.png
├── PR_curve.png
├── P_curve.png
├── R_curve.png
└── args.yaml        # Training arguments
```

---

## 📊 Step 6: Monitor Training

### Understanding Training Metrics

**Key Metrics:**

1. **mAP (Mean Average Precision)**
   - mAP50: Precision at IoU=0.5 (easier)
   - mAP50-95: Average precision at IoU 0.5 to 0.95 (harder)
   - Higher is better (0-1 scale)

2. **Precision**
   - How many predictions were correct
   - `Precision = TP / (TP + FP)`

3. **Recall**
   - How many actual objects were found
   - `Recall = TP / (TP + FN)`

4. **Box Loss**
   - How accurate the bounding boxes are
   - Lower is better

5. **Class Loss**
   - Classification accuracy
   - Lower is better

**Good Training Signs:**
- ✅ Losses decreasing smoothly
- ✅ mAP increasing
- ✅ Validation and training metrics close
- ✅ No overfitting

**Warning Signs:**
- ⚠️ Validation loss increasing while training loss decreases (overfitting)
- ⚠️ Metrics plateauing early
- ⚠️ High variance in metrics

### Real-time Monitoring with TensorBoard

```python
# Enable TensorBoard logging
from ultralytics import YOLO

model = YOLO('yolov8n.pt')
model.train(
    data='dataset/data.yaml',
    epochs=100,
    # ... other params
    tensorboard=True  # Enable TensorBoard
)
```

**View in TensorBoard:**
```bash
tensorboard --logdir runs/train
# Open http://localhost:6006
```

### Custom Progress Callback

```python
def on_train_epoch_end(trainer):
    """Custom callback for each epoch"""
    epoch = trainer.epoch
    metrics = trainer.metrics
    
    print(f"\nEpoch {epoch} Summary:")
    print(f"  mAP50: {metrics.get('metrics/mAP50(B)', 0):.4f}")
    print(f"  Box Loss: {trainer.loss.item():.4f}")
    
    # Save to database, send notification, etc.

model.add_callback("on_train_epoch_end", on_train_epoch_end)
```

---

## 🧪 Step 7: Test Your Custom Model

### Quick Test Script

**File: `test_custom_model.py`**

```python
"""
Test custom trained YOLO model
"""

from ultralytics import YOLO
import cv2
from pathlib import Path

def test_on_image(model_path, image_path, conf=0.5):
    """Test model on single image"""
    model = YOLO(model_path)
    
    # Run prediction
    results = model(image_path, conf=conf)
    
    # Display results
    for result in results:
        # Get annotated image
        annotated = result.plot()
        
        # Show
        cv2.imshow('Detections', annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        
        # Print detections
        print(f"\nDetections in {Path(image_path).name}:")
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])
            print(f"  - {class_name}: {confidence:.2f}")


def test_on_directory(model_path, test_dir, output_dir, conf=0.5):
    """Test model on directory of images"""
    model = YOLO(model_path)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Get all images
    image_files = list(Path(test_dir).glob('*.jpg')) + \
                  list(Path(test_dir).glob('*.png'))
    
    print(f"Testing on {len(image_files)} images...")
    
    total_detections = 0
    
    for img_path in image_files:
        results = model(str(img_path), conf=conf)
        
        for result in results:
            # Save annotated image
            annotated = result.plot()
            output_file = output_path / img_path.name
            cv2.imwrite(str(output_file), annotated)
            
            # Count detections
            num_detections = len(result.boxes)
            total_detections += num_detections
            
            print(f"  {img_path.name}: {num_detections} objects")
    
    print(f"\n✅ Processed {len(image_files)} images")
    print(f"📊 Total detections: {total_detections}")
    print(f"📁 Results saved to: {output_dir}")


def compare_models(model_paths, image_path, conf=0.5):
    """Compare multiple models on same image"""
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(1, len(model_paths), figsize=(15, 5))
    
    for i, model_path in enumerate(model_paths):
        model = YOLO(model_path)
        results = model(image_path, conf=conf)
        
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        
        axes[i].imshow(annotated_rgb)
        axes[i].set_title(Path(model_path).stem)
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.savefig('model_comparison.png')
    print("Comparison saved to model_comparison.png")


if __name__ == "__main__":
    # Test on single image
    test_on_image(
        model_path="runs/train/custom_model/weights/best.pt",
        image_path="test_images/test1.jpg",
        conf=0.5
    )
    
    # Test on directory
    test_on_directory(
        model_path="runs/train/custom_model/weights/best.pt",
        test_dir="test_images",
        output_dir="test_results",
        conf=0.5
    )
```

---

## 🎯 Step 8: Integrate with Your API

### Update YOLO Service for Custom Models

**File: `app/services/ai/yolo_service.py`**

```python
from ultralytics import YOLO
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class YOLOService:
    def __init__(
        self, 
        model_path: str = None,
        device: str = "cpu",
        use_custom: bool = False
    ):
        """
        Initialize YOLO service with custom or pre-trained model
        
        Args:
            model_path: Path to model weights
            device: Device to use (cpu, cuda, mps)
            use_custom: Whether this is a custom trained model
        """
        if model_path is None:
            # Use pre-trained model
            model_path = "yolov8n.pt"
        
        self.model_path = model_path
        self.device = device
        self.use_custom = use_custom
        self._model = None
        
        logger.info(f"Initializing YOLO with model: {model_path}")
    
    @property
    def model(self):
        """Lazy load model"""
        if self._model is None:
            self._model = YOLO(self.model_path)
            self._model.to(self.device)
            logger.info(f"Loaded model on {self.device}")
        return self._model
    
    def get_custom_classes(self):
        """Get custom class names from model"""
        return self.model.names
    
    # ... rest of the detection methods
```

### Add Custom Model Endpoint

**File: `app/api/detection.py`**

```python
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.services.ai.yolo_service import YOLOService

router = APIRouter()

# Load custom model
custom_model = YOLOService(
    model_path="runs/train/custom_model/weights/best.pt",
    use_custom=True
)

@router.post("/detect/custom")
async def detect_custom_objects(
    file: UploadFile = File(...),
    confidence: float = 0.5
):
    """Detect objects using custom trained model"""
    
    # Read image
    contents = await file.read()
    
    # Detect
    detections = custom_model.detect_from_bytes(contents, confidence=confidence)
    
    return {
        "filename": file.filename,
        "detections": [d.to_dict() for d in detections],
        "model": "custom",
        "classes": custom_model.get_custom_classes()
    }


@router.get("/models/custom/info")
async def get_custom_model_info():
    """Get information about custom model"""
    return {
        "model_path": custom_model.model_path,
        "classes": custom_model.get_custom_classes(),
        "num_classes": len(custom_model.get_custom_classes()),
        "is_custom": custom_model.use_custom
    }
```

### Model Management

**File: `app/services/ai/model_manager.py`**

```python
"""
Manage multiple YOLO models (pre-trained and custom)
"""

from typing import Dict, Optional
from pathlib import Path
from app.services.ai.yolo_service import YOLOService

class ModelManager:
    """Manage multiple YOLO models"""
    
    def __init__(self, models_dir: str = "./data/models"):
        self.models_dir = Path(models_dir)
        self.models: Dict[str, YOLOService] = {}
        self.load_available_models()
    
    def load_available_models(self):
        """Load all available models"""
        # Pre-trained models
        pretrained = ['yolov8n.pt', 'yolov8s.pt', 'yolov8m.pt']
        for model in pretrained:
            model_path = self.models_dir / model
            if model_path.exists():
                self.models[model.stem] = YOLOService(str(model_path))
        
        # Custom models
        custom_dir = self.models_dir / "custom"
        if custom_dir.exists():
            for model_path in custom_dir.glob("*.pt"):
                self.models[f"custom_{model_path.stem}"] = YOLOService(
                    str(model_path), 
                    use_custom=True
                )
    
    def get_model(self, model_name: str) -> Optional[YOLOService]:
        """Get specific model by name"""
        return self.models.get(model_name)
    
    def list_models(self) -> list:
        """List all available models"""
        return list(self.models.keys())
```

---

## 💡 Step 9: Optimize Your Model

### Data Augmentation

Already included in training, but here are the key augmentation parameters:

```python
# train with heavy augmentation for small datasets
model.train(
    data='dataset/data.yaml',
    epochs=200,
    
    # Augmentation (increase for small datasets)
    hsv_h=0.015,      # HSV-Hue augmentation (0-1)
    hsv_s=0.7,        # HSV-Saturation (0-1)
    hsv_v=0.4,        # HSV-Value (0-1)
    degrees=10.0,     # Rotation (+/- deg)
    translate=0.1,    # Translation (+/- fraction)
    scale=0.5,        # Image scale (+/- gain)
    shear=0.0,        # Shear (+/- deg)
    perspective=0.0,  # Perspective (+/- fraction)
    flipud=0.0,       # Flip up-down (probability)
    fliplr=0.5,       # Flip left-right (probability)
    mosaic=1.0,       # Mosaic augmentation (probability)
    mixup=0.1,        # Mixup augmentation (probability)
    copy_paste=0.0,   # Copy-paste augmentation (probability)
)
```

### Hyperparameter Tuning

```python
# hyperparameter_tuning.py
from ultralytics import YOLO

def tune_hyperparameters():
    """Automatic hyperparameter tuning"""
    model = YOLO('yolov8n.pt')
    
    # Run tuning
    model.tune(
        data='dataset/data.yaml',
        epochs=30,
        iterations=300,  # Number of tuning iterations
        optimizer='AdamW',
        plots=True,
        save=True,
        val=True,
    )

# Manual grid search
learning_rates = [0.001, 0.01, 0.1]
batch_sizes = [8, 16, 32]

best_map = 0
best_params = {}

for lr in learning_rates:
    for batch in batch_sizes:
        model = YOLO('yolov8n.pt')
        results = model.train(
            data='dataset/data.yaml',
            epochs=50,
            lr0=lr,
            batch=batch,
            name=f'tune_lr{lr}_batch{batch}'
        )
        
        val_map = results.results_dict['metrics/mAP50(B)']
        if val_map > best_map:
            best_map = val_map
            best_params = {'lr': lr, 'batch': batch}

print(f"Best parameters: {best_params} with mAP50: {best_map:.4f}")
```

### Model Pruning and Quantization

```python
# optimize_model.py - Reduce model size
from ultralytics import YOLO
import torch

def export_optimized_model(model_path, output_path):
    """Export optimized model for deployment"""
    model = YOLO(model_path)
    
    # Export to different formats
    
    # 1. ONNX (cross-platform)
    model.export(format='onnx', dynamic=True, simplify=True)
    
    # 2. TensorRT (NVIDIA GPU, fastest)
    model.export(format='engine', half=True)
    
    # 3. TFLite (mobile devices)
    model.export(format='tflite', int8=True)
    
    # 4. CoreML (Apple devices)
    model.export(format='coreml')
    
    print("✅ Exported models:")
    print("  - ONNX: for general deployment")
    print("  - TensorRT: for NVIDIA GPUs")
    print("  - TFLite: for mobile/edge devices")
    print("  - CoreML: for iOS/macOS")
```

### Ensemble Models

```python
# ensemble.py - Combine multiple models
from ultralytics import YOLO
import numpy as np

def ensemble_predict(image_path, model_paths, weights=None):
    """
    Combine predictions from multiple models
    
    Args:
        image_path: Path to image
        model_paths: List of model paths
        weights: Optional weights for each model
    """
    if weights is None:
        weights = [1.0 / len(model_paths)] * len(model_paths)
    
    all_predictions = []
    
    for model_path, weight in zip(model_paths, weights):
        model = YOLO(model_path)
        results = model(image_path)
        all_predictions.append((results, weight))
    
    # Combine predictions (weighted voting or NMS)
    combined = combine_detections(all_predictions)
    
    return combined

def combine_detections(predictions):
    """Combine detections using weighted box fusion"""
    # Implementation of weighted boxes fusion
    # See: https://github.com/ZFTurbo/Weighted-Boxes-Fusion
    pass
```

---

## 🐛 Step 10: Troubleshooting

### Common Issues and Solutions

#### 1. Low mAP / Poor Performance

**Symptoms:**
- mAP < 0.3
- Model not detecting objects
- Many false positives

**Solutions:**

```python
# Increase training epochs
model.train(epochs=300)  # Instead of 100

# Use larger model
model = YOLO('yolov8m.pt')  # Instead of 'yolov8n.pt'

# Increase dataset size
# Aim for 500+ images per class

# Check annotations
# Make sure labels are correct and precise

# Adjust confidence threshold
results = model(image, conf=0.3)  # Lower threshold
```

#### 2. Overfitting

**Symptoms:**
- Training loss low, validation loss high
- Good on training data, poor on new data

**Solutions:**

```python
# Add more data augmentation
model.train(
    mosaic=1.0,
    mixup=0.2,
    copy_paste=0.1,
    degrees=15.0,
)

# Use dropout (implicit in training)
# Reduce model size
model = YOLO('yolov8n.pt')  # Smaller model

# Early stopping (automatic)
model.train(patience=50)

# Add more training data
```

#### 3. Class Imbalance

**Problem:** Some classes have many more examples than others

**Solutions:**

```python
# Weighted sampling
# Over-sample minority classes

# Class-balanced loss
# Adjust loss weights per class

# Data augmentation on minority classes
# Create more variations of rare classes
```

#### 4. Small Object Detection

**Problem:** Model misses small objects

**Solutions:**

```python
# Use higher resolution
model.train(imgsz=1280)  # Instead of 640

# Adjust anchor boxes
# YOLO automatically adjusts, but you can manually tune

# Use mosaic augmentation (helps with small objects)
model.train(mosaic=1.0)

# Tile large images
# Split large images into smaller tiles
```

#### 5. Out of Memory (OOM)

**Symptoms:**
- CUDA out of memory error
- Training crashes

**Solutions:**

```python
# Reduce batch size
model.train(batch=8)  # Instead of 16

# Use smaller model
model = YOLO('yolov8n.pt')

# Reduce image size
model.train(imgsz=320)  # Instead of 640

# Enable gradient accumulation
model.train(accumulate=4)  # Accumulate gradients

# Use mixed precision (automatic in YOLO)
model.train(amp=True)
```

---

## 📊 Step 11: Evaluate and Compare Models

### Comprehensive Evaluation Script

```python
# evaluate_models.py
from ultralytics import YOLO
import pandas as pd
from pathlib import Path

def comprehensive_evaluation(model_path, data_yaml, output_dir='evaluation'):
    """Run comprehensive evaluation"""
    model = YOLO(model_path)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # 1. Validation metrics
    print("📊 Running validation...")
    metrics = model.val(data=data_yaml)
    
    # 2. Per-class performance
    print("\n📈 Per-class performance:")
    results = []
    for class_id, class_name in model.names.items():
        class_metrics = {
            'class': class_name,
            'precision': metrics.box.class_result(class_id)[0],
            'recall': metrics.box.class_result(class_id)[1],
            'mAP50': metrics.box.class_result(class_id)[2],
        }
        results.append(class_metrics)
        print(f"  {class_name}: P={class_metrics['precision']:.3f}, "
              f"R={class_metrics['recall']:.3f}, mAP50={class_metrics['mAP50']:.3f}")
    
    # Save to CSV
    df = pd.DataFrame(results)
    df.to_csv(output_path / 'per_class_metrics.csv', index=False)
    
    # 3. Speed test
    print("\n⚡ Speed test...")
    import time
    test_image = "test.jpg"
    
    times = []
    for _ in range(100):
        start = time.time()
        _ = model(test_image, verbose=False)
        times.append(time.time() - start)
    
    avg_time = sum(times) / len(times)
    fps = 1 / avg_time
    
    print(f"  Average inference time: {avg_time*1000:.2f}ms")
    print(f"  FPS: {fps:.2f}")
    
    # 4. Confusion matrix
    print("\n🎯 Confusion matrix saved to results")
    
    return {
        'overall_metrics': metrics,
        'per_class': results,
        'speed': {'avg_time': avg_time, 'fps': fps}
    }

def compare_multiple_models(model_paths, data_yaml, test_images_dir):
    """Compare multiple models side by side"""
    
    comparison = []
    
    for model_path in model_paths:
        print(f"\n📊 Evaluating {Path(model_path).stem}...")
        model = YOLO(model_path)
        
        # Validate
        metrics = model.val(data=data_yaml, verbose=False)
        
        # Speed test
        import time
        times = []
        for img in Path(test_images_dir).glob('*.jpg')[:10]:
            start = time.time()
            _ = model(str(img), verbose=False)
            times.append(time.time() - start)
        
        avg_time = sum(times) / len(times) if times else 0
        
        comparison.append({
            'model': Path(model_path).stem,
            'mAP50': metrics.box.map50,
            'mAP50-95': metrics.box.map,
            'precision': metrics.box.mp,
            'recall': metrics.box.mr,
            'inference_time_ms': avg_time * 1000,
            'fps': 1 / avg_time if avg_time > 0 else 0
        })
    
    # Create comparison table
    df = pd.DataFrame(comparison)
    print("\n📊 Model Comparison:")
    print(df.to_string(index=False))
    
    df.to_csv('model_comparison.csv', index=False)
    print("\n💾 Saved to model_comparison.csv")
    
    return df

if __name__ == "__main__":
    # Evaluate single model
    comprehensive_evaluation(
        model_path='runs/train/custom_model/weights/best.pt',
        data_yaml='dataset/data.yaml'
    )
    
    # Compare multiple models
    compare_multiple_models(
        model_paths=[
            'yolov8n.pt',
            'yolov8s.pt',
            'runs/train/custom_model/weights/best.pt'
        ],
        data_yaml='dataset/data.yaml',
        test_images_dir='test_images'
    )
```

---

## 🚀 Step 12: Deploy Your Custom Model

### Production Deployment Checklist

- [ ] Model performance acceptable (mAP > 0.7)
- [ ] Tested on diverse real-world data
- [ ] Inference speed meets requirements
- [ ] Model size reasonable for deployment
- [ ] Error handling implemented
- [ ] Monitoring and logging configured
- [ ] Backup models available

### Docker Deployment

**File: `Dockerfile.yolo`**

```dockerfile
FROM ultralytics/ultralytics:latest

WORKDIR /app

# Copy custom model
COPY runs/train/custom_model/weights/best.pt /app/models/custom.pt

# Copy application code
COPY app /app/app
COPY requirements.txt /app/

# Install dependencies
RUN pip install -r requirements.txt

# Expose port
EXPOSE 8000

# Run FastAPI
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Model Versioning

```python
# model_versioning.py
import shutil
from pathlib import Path
from datetime import datetime

def version_model(model_path, version_name=None):
    """Save model with version number"""
    
    if version_name is None:
        version_name = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    model_path = Path(model_path)
    versions_dir = Path("models/versions")
    versions_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy model
    dest = versions_dir / f"model_{version_name}.pt"
    shutil.copy2(model_path, dest)
    
    # Save metadata
    metadata = {
        'version': version_name,
        'created': datetime.now().isoformat(),
        'source': str(model_path),
        'size_mb': dest.stat().st_size / 1024 / 1024
    }
    
    import json
    with open(dest.with_suffix('.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Model versioned as: {dest}")
    return dest
```

---

## 📚 Best Practices

### 1. Dataset Quality Over Quantity

```python
# quality_check.py - Check dataset quality
def check_dataset_quality(dataset_dir):
    """Check for common dataset issues"""
    
    issues = []
    
    # Check for empty labels
    labels_dir = Path(dataset_dir) / 'labels' / 'train'
    for label_file in labels_dir.glob('*.txt'):
        if label_file.stat().st_size == 0:
            issues.append(f"Empty label: {label_file.name}")
    
    # Check for missing labels
    images_dir = Path(dataset_dir) / 'images' / 'train'
    for img_file in images_dir.glob('*.jpg'):
        label_file = labels_dir / f"{img_file.stem}.txt"
        if not label_file.exists():
            issues.append(f"Missing label for: {img_file.name}")
    
    # Check for very small boxes
    for label_file in labels_dir.glob('*.txt'):
        with open(label_file) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    w, h = float(parts[3]), float(parts[4])
                    if w < 0.01 or h < 0.01:
                        issues.append(f"Very small box in: {label_file.name}")
    
    if issues:
        print("⚠️  Dataset quality issues:")
        for issue in issues[:10]:  # Show first 10
            print(f"  - {issue}")
        print(f"  ... and {len(issues) - 10} more" if len(issues) > 10 else "")
    else:
        print("✅ Dataset quality check passed!")
    
    return issues
```

### 2. Start Small, Then Scale

```python
# Progressive training strategy
def progressive_training():
    """Train progressively from small to large"""
    
    # Stage 1: Quick test with nano model
    print("Stage 1: Quick test (nano model, 50 epochs)")
    model = YOLO('yolov8n.pt')
    model.train(data='dataset/data.yaml', epochs=50, imgsz=320)
    
    # Stage 2: Medium training
    print("\nStage 2: Medium training (small model, 100 epochs)")
    model = YOLO('yolov8s.pt')
    model.train(data='dataset/data.yaml', epochs=100, imgsz=640)
    
    # Stage 3: Full training (if results are good)
    print("\nStage 3: Full training (medium model, 300 epochs)")
    model = YOLO('yolov8m.pt')
    model.train(data='dataset/data.yaml', epochs=300, imgsz=640)
```

### 3. Continuous Improvement

```python
# active_learning.py - Continuously improve model
def active_learning_loop(model_path, unlabeled_images_dir):
    """Find hard examples for labeling"""
    
    model = YOLO(model_path)
    
    hard_examples = []
    
    for img_path in Path(unlabeled_images_dir).glob('*.jpg'):
        results = model(str(img_path))
        
        # Find images with low confidence detections
        max_conf = max([box.conf for box in results[0].boxes], default=0)
        
        if 0.3 < max_conf < 0.6:  # Uncertain predictions
            hard_examples.append((img_path, max_conf))
    
    # Sort by confidence (most uncertain first)
    hard_examples.sort(key=lambda x: abs(x[1] - 0.5))
    
    print(f"Found {len(hard_examples)} hard examples to label")
    for img_path, conf in hard_examples[:10]:
        print(f"  {img_path.name}: max_conf={conf:.3f}")
    
    return hard_examples
```

---

## 🎯 Real-World Examples

### Example 1: Custom Product Detection

```python
# Use case: Detect your company's products on shelves

# 1. Collect data: Photos of products on shelves
#    - Different angles, lighting, distances
#    - 300+ images per product type

# 2. Annotate with product names
classes = ['product_a', 'product_b', 'product_c']

# 3. Train
model = YOLO('yolov8s.pt')
model.train(
    data='products/data.yaml',
    epochs=200,
    imgsz=640,
    batch=16
)

# 4. Deploy to retail analytics system
```

### Example 2: Medical Imaging

```python
# Use case: Detect anomalies in X-rays

# 1. Collect medical images (with proper permissions)
#    - Minimum 500 normal, 500 abnormal
#    - Diverse patient demographics

# 2. Have medical professionals annotate
classes = ['normal', 'fracture', 'tumor', 'infection']

# 3. Train with care
model = YOLO('yolov8m.pt')
model.train(
    data='medical/data.yaml',
    epochs=300,
    imgsz=1024,  # Higher resolution for medical images
    augment=True
)

# 4. Validate thoroughly before clinical use
# Note: Requires regulatory approval!
```

### Example 3: Manufacturing Defect Detection

```python
# Use case: Detect defects in manufacturing

# 1. Collect images of parts (good and defective)
#    - 1000+ images
#    - Various defect types

# 2. Annotate defects
classes = ['scratch', 'dent', 'crack', 'discoloration']

# 3. Train
model = YOLO('yolov8n.pt')  # Fast inference for real-time
model.train(
    data='manufacturing/data.yaml',
    epochs=150,
    imgsz=640
)

# 4. Deploy to production line
# Inference time < 50ms for real-time detection
```

---

## 🚀 Summary

Congratulations! You now know how to:

✅ **Collect and prepare datasets** for custom objects  
✅ **Annotate images** with various tools  
✅ **Train YOLO models** on custom data  
✅ **Evaluate and optimize** model performance  
✅ **Deploy custom models** to production  
✅ **Continuously improve** with active learning  

---

## 🎓 Next Steps

Continue with the remaining tutorials:

3. **Real-time Streaming** - Process webcam/RTSP feeds
4. **Mobile Deployment** - Export to ONNX/TFLite
5. **Combine with RAG** - Add AI descriptions to detections
6. **Production Deploy** - See [[Docker Production Setup]]

---

## 📖 Related Tutorials

- [[YOLO Detection]] - Basic YOLO tutorial (prerequisite)
- [[YOLO Video Processing]] - Process videos with custom models
- [[Docker Production Setup]] - Deploy your models
- [[Provider Comparison]] - Choose the right hardware

---

## 📚 Additional Resources

- **Ultralytics Docs**: https://docs.ultralytics.com/modes/train/
- **Roboflow Universe**: https://universe.roboflow.com/
- **Papers With Code**: https://paperswithcode.com/task/object-detection
- **YOLO GitHub**: https://github.com/ultralytics/ultralytics

---

**You're now ready to train YOLO for any custom detection task! 🎯🚀**