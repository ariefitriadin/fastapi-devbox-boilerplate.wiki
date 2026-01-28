# YOLO Object Detection

Build a complete computer vision API with real-time object detection using YOLO.

---

## 🎯 What You'll Build

A production-ready object detection system with:
- ✅ Real-time object detection with YOLOv8
- ✅ Image upload and processing
- ✅ Batch processing for multiple images
- ✅ Bounding box coordinates and labels
- ✅ Confidence scores and filtering
- ✅ Result storage in database
- ✅ REST API endpoints

**Total Time:** 45-60 minutes  
**Difficulty:** Intermediate  
**Cost:** $0.00 (runs locally)

---

## 📋 What is YOLO?

**YOLO = You Only Look Once**

### Overview
YOLO is a state-of-the-art real-time object detection system that can:
- Detect 80+ object classes (person, car, dog, etc.)
- Process images in milliseconds
- Return bounding boxes with confidence scores
- Work on CPU or GPU

### How It Works

```
Input Image
    ↓
YOLO Model
    ↓
[
  {object: "person", confidence: 0.95, bbox: [x, y, w, h]},
  {object: "car", confidence: 0.87, bbox: [x, y, w, h]},
  {object: "dog", confidence: 0.92, bbox: [x, y, w, h]}
]
```

### Use Cases
- 🚗 Autonomous vehicles
- 🏭 Manufacturing quality control
- 🛒 Retail analytics (people counting)
- 🔒 Security and surveillance
- 📸 Photo organization
- 🎮 Gaming and AR

---

## 📝 Prerequisites

Before starting:
- ✅ Completed [[Installation Guide]]
- ✅ Basic understanding of computer vision
- ✅ Familiarity with REST APIs
- ✅ 2GB+ free disk space (for model)

---

## 🔧 Step 1: Install Dependencies

### Install YOLO and OpenCV

```bash
# Enter devbox shell
devbox shell

# Install YOLO and computer vision libraries
poetry add ultralytics opencv-python-headless pillow

# For GPU support (optional, NVIDIA only)
poetry add torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Download YOLO Model

```bash
# Create models directory
mkdir -p data/models/yolo

# Download YOLOv8 nano model (smallest, fastest)
cd data/models/yolo
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# Or download via Python
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

**Model Options:**
- `yolov8n.pt` - Nano (6.3MB, fastest)
- `yolov8s.pt` - Small (21.5MB, balanced)
- `yolov8m.pt` - Medium (49.7MB, accurate)
- `yolov8l.pt` - Large (83.7MB, very accurate)
- `yolov8x.pt` - Extra Large (130.5MB, most accurate)

---

## 📝 Step 2: Create Database Models

**File:** `app/models/detection.py`

```python
from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, DateTime, JSON
from sqlalchemy.dialects.postgresql import JSONB

from app.core.database import Base


class DetectionJob(Base):
    """Object detection job"""
    __tablename__ = "detection_jobs"
    
    id = Column(Integer, primary_key=True, index=True)
    image_path = Column(String)
    status = Column(String, default="pending")  # pending, processing, completed, failed
    model_version = Column(String, default="yolov8n")
    
    # Results
    objects_detected = Column(Integer, default=0)
    detections = Column(JSONB, default=[])  # List of detected objects
    
    # Processing info
    processing_time_ms = Column(Float, nullable=True)
    error_message = Column(String, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime, nullable=True)
    
    def __repr__(self):
        return f"<DetectionJob {self.id}: {self.objects_detected} objects>"
```

**Create migration:**

```bash
poetry run alembic revision --autogenerate -m "Add detection models"
poetry run alembic upgrade head
```

---

## 📝 Step 3: Create YOLO Service

**File:** `app/services/ai/vision/__init__.py`

```python
"""Computer vision services"""
```

**File:** `app/services/ai/vision/yolo_service.py`

```python
"""
YOLO Object Detection Service
"""
import time
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

from app.core.ai_config import AISettings

logger = logging.getLogger(__name__)


class Detection:
    """Detected object"""
    def __init__(
        self,
        class_name: str,
        confidence: float,
        bbox: List[float],
        class_id: int
    ):
        self.class_name = class_name
        self.confidence = confidence
        self.bbox = bbox  # [x1, y1, x2, y2]
        self.class_id = class_id
    
    def to_dict(self) -> dict:
        return {
            "class": self.class_name,
            "confidence": round(self.confidence, 4),
            "bbox": {
                "x1": int(self.bbox[0]),
                "y1": int(self.bbox[1]),
                "x2": int(self.bbox[2]),
                "y2": int(self.bbox[3]),
                "width": int(self.bbox[2] - self.bbox[0]),
                "height": int(self.bbox[3] - self.bbox[1])
            },
            "class_id": self.class_id
        }


class YOLOService:
    """
    YOLO-based object detection service
    
    Supports YOLOv8 models (nano to extra-large)
    """
    
    def __init__(self, settings: AISettings):
        self.settings = settings
        self.model_path = settings.yolo_model_path
        self.confidence_threshold = settings.yolo_confidence_threshold
        self.iou_threshold = settings.yolo_iou_threshold
        self.device = settings.yolo_device
        self._model = None
        
        logger.info(f"YOLO service initialized: {self.model_path}")
    
    @property
    def model(self) -> YOLO:
        """Lazy load YOLO model"""
        if self._model is None:
            logger.info(f"Loading YOLO model from {self.model_path}")
            self._model = YOLO(self.model_path)
            logger.info(f"Model loaded successfully on device: {self.device}")
        return self._model
    
    def detect(
        self,
        image_path: str,
        confidence: Optional[float] = None,
        iou: Optional[float] = None
    ) -> Tuple[List[Detection], float]:
        """
        Detect objects in an image
        
        Args:
            image_path: Path to image file
            confidence: Confidence threshold (override default)
            iou: IoU threshold for NMS (override default)
            
        Returns:
            (detections, processing_time_ms)
        """
        start_time = time.time()
        
        # Use provided thresholds or defaults
        conf_threshold = confidence or self.confidence_threshold
        iou_threshold = iou or self.iou_threshold
        
        # Run inference
        results = self.model.predict(
            source=image_path,
            conf=conf_threshold,
            iou=iou_threshold,
            device=self.device,
            verbose=False
        )
        
        # Extract detections
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                
                # Get confidence and class
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                
                detection = Detection(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    class_id=class_id
                )
                detections.append(detection)
        
        # Calculate processing time
        processing_time = (time.time() - start_time) * 1000
        
        logger.info(
            f"Detected {len(detections)} objects in {processing_time:.0f}ms"
        )
        
        return detections, processing_time
    
    def detect_from_bytes(
        self,
        image_bytes: bytes,
        confidence: Optional[float] = None
    ) -> Tuple[List[Detection], float]:
        """
        Detect objects from image bytes
        
        Args:
            image_bytes: Image data as bytes
            confidence: Confidence threshold
            
        Returns:
            (detections, processing_time_ms)
        """
        # Convert bytes to numpy array
        nparr = np.frombuffer(image_bytes, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise ValueError("Invalid image data")
        
        start_time = time.time()
        
        # Run inference
        conf_threshold = confidence or self.confidence_threshold
        
        results = self.model.predict(
            source=image,
            conf=conf_threshold,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False
        )
        
        # Extract detections
        detections = []
        
        for result in results:
            boxes = result.boxes
            
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = result.names[class_id]
                
                detection = Detection(
                    class_name=class_name,
                    confidence=confidence,
                    bbox=[float(x1), float(y1), float(x2), float(y2)],
                    class_id=class_id
                )
                detections.append(detection)
        
        processing_time = (time.time() - start_time) * 1000
        
        return detections, processing_time
    
    def draw_detections(
        self,
        image_path: str,
        detections: List[Detection],
        output_path: str
    ) -> str:
        """
        Draw bounding boxes on image
        
        Args:
            image_path: Input image path
            detections: List of detections
            output_path: Output image path
            
        Returns:
            Path to annotated image
        """
        # Load image
        image = cv2.imread(image_path)
        
        if image is None:
            raise ValueError(f"Cannot read image: {image_path}")
        
        # Draw each detection
        for det in detections:
            x1, y1, x2, y2 = [int(coord) for coord in det.bbox]
            
            # Choose color based on class
            color = self._get_color(det.class_id)
            
            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            label = f"{det.class_name} {det.confidence:.2f}"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            
            # Draw label background
            cv2.rectangle(
                image,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                image,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                2
            )
        
        # Save annotated image
        cv2.imwrite(output_path, image)
        
        return output_path
    
    def _get_color(self, class_id: int) -> Tuple[int, int, int]:
        """Get color for class ID"""
        # Generate consistent color for each class
        np.random.seed(class_id)
        color = tuple(np.random.randint(0, 255, 3).tolist())
        return color
    
    def get_supported_classes(self) -> List[str]:
        """Get list of classes the model can detect"""
        return list(self.model.names.values())
    
    def get_model_info(self) -> dict:
        """Get model information"""
        return {
            "model_path": self.model_path,
            "device": self.device,
            "confidence_threshold": self.confidence_threshold,
            "iou_threshold": self.iou_threshold,
            "supported_classes": self.get_supported_classes(),
            "num_classes": len(self.get_supported_classes())
        }
```

---

## 📝 Step 4: Create Detection Service

**File:** `app/services/detection_service.py`

```python
"""
Object detection job management service
"""
from datetime import datetime
from typing import Optional, List
from pathlib import Path
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select

from app.models.detection import DetectionJob
from app.services.ai.vision.yolo_service import YOLOService
from app.core.ai_config import ai_settings


class DetectionService:
    """Manage object detection jobs"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.yolo = YOLOService(ai_settings)
    
    async def create_job(self, image_path: str) -> DetectionJob:
        """Create a new detection job"""
        job = DetectionJob(
            image_path=image_path,
            status="pending",
            model_version=ai_settings.yolo_model_version
        )
        
        self.db.add(job)
        await self.db.commit()
        await self.db.refresh(job)
        
        return job
    
    async def process_job(
        self,
        job_id: int,
        confidence: Optional[float] = None
    ) -> DetectionJob:
        """
        Process a detection job
        
        Args:
            job_id: Job ID
            confidence: Confidence threshold override
            
        Returns:
            Updated job
        """
        # Get job
        job = await self.get_job(job_id)
        
        if not job:
            raise ValueError(f"Job {job_id} not found")
        
        # Update status
        job.status = "processing"
        await self.db.commit()
        
        try:
            # Run detection
            detections, processing_time = self.yolo.detect(
                job.image_path,
                confidence=confidence
            )
            
            # Update job with results
            job.status = "completed"
            job.objects_detected = len(detections)
            job.detections = [det.to_dict() for det in detections]
            job.processing_time_ms = processing_time
            job.completed_at = datetime.utcnow()
            
        except Exception as e:
            job.status = "failed"
            job.error_message = str(e)
        
        await self.db.commit()
        await self.db.refresh(job)
        
        return job
    
    async def detect_from_upload(
        self,
        image_bytes: bytes,
        filename: str,
        confidence: Optional[float] = None
    ) -> DetectionJob:
        """
        Detect objects from uploaded image
        
        Args:
            image_bytes: Image data
            filename: Original filename
            confidence: Confidence threshold
            
        Returns:
            Detection job with results
        """
        # Save image
        upload_dir = Path(ai_settings.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        image_path = upload_dir / filename
        with open(image_path, "wb") as f:
            f.write(image_bytes)
        
        # Create job
        job = await self.create_job(str(image_path))
        
        # Process immediately
        job = await self.process_job(job.id, confidence=confidence)
        
        return job
    
    async def get_job(self, job_id: int) -> Optional[DetectionJob]:
        """Get job by ID"""
        result = await self.db.execute(
            select(DetectionJob).where(DetectionJob.id == job_id)
        )
        return result.scalar_one_or_none()
    
    async def list_jobs(
        self,
        limit: int = 50,
        status: Optional[str] = None
    ) -> List[DetectionJob]:
        """List all jobs"""
        query = select(DetectionJob).order_by(DetectionJob.created_at.desc())
        
        if status:
            query = query.where(DetectionJob.status == status)
        
        query = query.limit(limit)
        
        result = await self.db.execute(query)
        return result.scalars().all()
    
    async def delete_job(self, job_id: int) -> bool:
        """Delete a job"""
        job = await self.get_job(job_id)
        
        if not job:
            return False
        
        # Delete image file if exists
        try:
            Path(job.image_path).unlink(missing_ok=True)
        except Exception:
            pass
        
        await self.db.delete(job)
        await self.db.commit()
        
        return True
    
    def get_statistics(self, jobs: List[DetectionJob]) -> dict:
        """Calculate statistics from jobs"""
        if not jobs:
            return {
                "total_jobs": 0,
                "total_objects": 0,
                "avg_processing_time": 0,
                "class_distribution": {}
            }
        
        completed_jobs = [j for j in jobs if j.status == "completed"]
        
        total_objects = sum(j.objects_detected for j in completed_jobs)
        avg_time = sum(
            j.processing_time_ms for j in completed_jobs if j.processing_time_ms
        ) / len(completed_jobs) if completed_jobs else 0
        
        # Count classes
        class_counts = {}
        for job in completed_jobs:
            for det in job.detections:
                class_name = det.get("class", "unknown")
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        return {
            "total_jobs": len(jobs),
            "completed_jobs": len(completed_jobs),
            "total_objects": total_objects,
            "avg_processing_time_ms": round(avg_time, 2),
            "class_distribution": class_counts
        }
```

---

## 📝 Step 5: Create API Endpoints

**File:** `app/api/v1/endpoints/vision.py`

```python
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from pydantic import BaseModel, Field
from pathlib import Path

from app.core.database import get_db
from app.services.detection_service import DetectionService
from app.services.ai.vision.yolo_service import YOLOService
from app.core.ai_config import ai_settings


router = APIRouter(prefix="/vision", tags=["Computer Vision"])


# Schemas
class DetectionInfo(BaseModel):
    class_name: str = Field(..., alias="class")
    confidence: float
    bbox: dict
    class_id: int
    
    class Config:
        populate_by_name = True


class DetectionJobResponse(BaseModel):
    id: int
    image_path: str
    status: str
    model_version: str
    objects_detected: int
    detections: List[dict]
    processing_time_ms: Optional[float]
    error_message: Optional[str]
    created_at: str
    completed_at: Optional[str]


class DetectionRequest(BaseModel):
    confidence: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold"
    )


class ModelInfoResponse(BaseModel):
    model_path: str
    device: str
    confidence_threshold: float
    iou_threshold: float
    supported_classes: List[str]
    num_classes: int


class StatisticsResponse(BaseModel):
    total_jobs: int
    completed_jobs: int
    total_objects: int
    avg_processing_time_ms: float
    class_distribution: dict


# Endpoints
@router.post("/detect", response_model=DetectionJobResponse)
async def detect_objects(
    file: UploadFile = File(...),
    confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    db: AsyncSession = Depends(get_db)
):
    """
    Upload an image and detect objects
    
    Example:
    ```bash
    curl -X POST "http://localhost:8000/api/v1/vision/detect" \
      -F "file=@image.jpg" \
      -F "confidence=0.5"
    ```
    """
    # Validate file type
    allowed_types = ["image/jpeg", "image/png", "image/jpg", "image/webp"]
    
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type. Allowed: {allowed_types}"
        )
    
    # Read file
    image_bytes = await file.read()
    
    # Process detection
    service = DetectionService(db)
    
    try:
        job = await service.detect_from_upload(
            image_bytes,
            file.filename,
            confidence=confidence
        )
        
        return DetectionJobResponse(
            id=job.id,
            image_path=job.image_path,
            status=job.status,
            model_version=job.model_version,
            objects_detected=job.objects_detected,
            detections=job.detections,
            processing_time_ms=job.processing_time_ms,
            error_message=job.error_message,
            created_at=job.created_at.isoformat(),
            completed_at=job.completed_at.isoformat() if job.completed_at else None
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection error: {str(e)}")


@router.get("/jobs/{job_id}", response_model=DetectionJobResponse)
async def get_detection_job(
    job_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Get detection job details"""
    service = DetectionService(db)
    job = await service.get_job(job_id)
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return DetectionJobResponse(
        id=job.id,
        image_path=job.image_path,
        status=job.status,
        model_version=job.model_version,
        objects_detected=job.objects_detected,
        detections=job.detections,
        processing_time_ms=job.processing_time_ms,
        error_message=job.error_message,
        created_at=job.created_at.isoformat(),
        completed_at=job.completed_at.isoformat() if job.completed_at else None
    )


@router.get("/jobs", response_model=List[DetectionJobResponse])
async def list_detection_jobs(
    limit: int = Query(50, ge=1, le=100),
    status: Optional[str] = Query(None, regex="^(pending|processing|completed|failed)$"),
    db: AsyncSession = Depends(get_db)
):
    """List all detection jobs"""
    service = DetectionService(db)
    jobs = await service.list_jobs(limit=limit, status=status)
    
    return [
        DetectionJobResponse(
            id=job.id,
            image_path=job.image_path,
            status=job.status,
            model_version=job.model_version,
            objects_detected=job.objects_detected,
            detections=job.detections,
            processing_time_ms=job.processing_time_ms,
            error_message=job.error_message,
            created_at=job.created_at.isoformat(),
            completed_at=job.completed_at.isoformat() if job.completed_at else None
        )
        for job in jobs
    ]


@router.delete("/jobs/{job_id}")
async def delete_detection_job(
    job_id: int,
    db: AsyncSession = Depends(get_db)
):
    """Delete a detection job"""
    service = DetectionService(db)
    deleted = await service.delete_job(job_id)
    
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return {"message": f"Job {job_id} deleted"}


@router.get("/model/info", response_model=ModelInfoResponse)
def get_model_info():
    """Get YOLO model information"""
    yolo = YOLOService(ai_settings)
    info = yolo.get_model_info()
    
    return ModelInfoResponse(**info)


@router.get("/model/classes")
def get_supported_classes():
    """Get list of classes the model can detect"""
    yolo = YOLOService(ai_settings)
    classes = yolo.get_supported_classes()
    
    return {"classes": classes, "count": len(classes)}


@router.get("/statistics", response_model=StatisticsResponse)
async def get_statistics(
    limit: int = Query(100, ge=1, le=1000),
    db: AsyncSession = Depends(get_db)
):
    """Get detection statistics"""
    service = DetectionService(db)
    jobs = await service.list_jobs(limit=limit)
    stats = service.get_statistics(jobs)
    
    return StatisticsResponse(**stats)
```

**Register router in `app/main.py`:**

```python
from app.api.v1.endpoints import vision

app.include_router(vision.router, prefix="/api/v1")
```

---

## 🧪 Step 6: Test Your YOLO System

### 1. Start the Server

```bash
poetry run uvicorn app.main:app --reload --port 8000
```

### 2. Test with Sample Image

```bash
# Download a test image
wget https://ultralytics.com/images/bus.jpg -O test_image.jpg

# Detect objects
curl -X POST "http://localhost:8000/api/v1/vision/detect" \
  -F "file=@test_image.jpg" \
  -F "confidence=0.5"
```

**Expected Response:**
```json
{
  "id": 1,
  "image_path": "./data/uploads/test_image.jpg",
  "status": "completed",
  "model_version": "yolov8n",
  "objects_detected": 4,
  "detections": [
    {
      "class": "person",
      "confidence": 0.8934,
      "bbox": {
        "x1": 112,
        "y1": 234,
        "x2": 267,
        "y2": 541,
        "width": 155,
        "height": 307
      },
      "class_id": 0
    },
    {
      "class": "bus",
      "confidence": 0.8712,
      "bbox": {
        "x1": 45,
        "y1": 123,
        "x2": 678,
        "y2": 456,
        "width": 633,
        "height": 333
      },
      "class_id": 5
    }
  ],
  "processing_time_ms": 234.5,
  "error_message": null,
  "created_at": "2024-01-20T10:30:00",
  "completed_at": "2024-01-20T10:30:00"
}
```

### 3. Check Model Info

```bash
curl "http://localhost:8000/api/v1/vision/model/info"
```

### 4. Get Supported Classes

```bash
curl "http://localhost:8000/api/v1/vision/model/classes"
```

**Response:**
```json
{
  "classes": [
    "person", "bicycle", "car", "motorcycle", "airplane",
    "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat",
    "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut",
    "cake", "chair", "couch", "potted plant", "bed",
    "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven",
    "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
  ],
  "count": 80
}
```

---

## 📊 Step 7: Python Testing

**File:** `test_yolo.py`

```python
import requests
from pathlib import Path

BASE_URL = "http://localhost:8000/api/v1/vision"

def test_detection(image_path: str, confidence: float = 0.5):
    """Test object detection"""
    
    with open(image_path, "rb") as f:
        response = requests.post(
            f"{BASE_URL}/detect",
            files={"file": f},
            params={"confidence": confidence}
        )
    
    if response.status_code == 200:
        result = response.json()
        
        print(f"✅ Detection completed!")
        print(f"Job ID: {result['id']}")
        print(f"Status: {result['status']}")
        print(f"Objects detected: {result['objects_detected']}")
        print(f"Processing time: {result['processing_time_ms']:.0f}ms\n")
        
        for i, det in enumerate(result['detections'], 1):
            print(f"{i}. {det['class']} (confidence: {det['confidence']:.2f})")
            print(f"   Bbox: {det['bbox']}\n")
        
        return result
    else:
        print(f"❌ Error: {response.status_code}")
        print(response.text)
        return None

def test_model_info():
    """Get model information"""
    response = requests.get(f"{BASE_URL}/model/info")
    
    if response.status_code == 200:
        info = response.json()
        print("\n📊 Model Information:")
        print(f"Model: {info['model_path']}")
        print(f"Device: {info['device']}")
        print(f"Classes: {info['num_classes']}")
        print(f"Confidence threshold: {info['confidence_threshold']}")
    else:
        print(f"❌ Error: {response.status_code}")

def test_statistics():
    """Get detection statistics"""
    response = requests.get(f"{BASE_URL}/statistics")
    
    if response.status_code == 200:
        stats = response.json()
        print("\n📈 Statistics:")
        print(f"Total jobs: {stats['total_jobs']}")
        print(f"Completed: {stats['completed_jobs']}")
        print(f"Total objects detected: {stats['total_objects']}")
        print(f"Avg processing time: {stats['avg_processing_time_ms']:.0f}ms")
        
        if stats['class_distribution']:
            print("\nClass distribution:")
            for cls, count in sorted(
                stats['class_distribution'].items(),
                key=lambda x: x[1],
                reverse=True
            ):
                print(f"  {cls}: {count}")
    else:
        print(f"❌ Error: {response.status_code}")

if __name__ == "__main__":
    # Test with your image
    image_path = "test_image.jpg"
    
    if not Path(image_path).exists():
        print(f"❌ Image not found: {image_path}")
        print("Download a test image first:")
        print("wget https://ultralytics.com/images/bus.jpg -O test_image.jpg")
    else:
        print("🔍 Testing YOLO Detection\n")
        print("="*60)
        
        # Test detection
        result = test_detection(image_path, confidence=0.5)
        
        # Get model info
        test_model_info()
        
        # Get statistics
        test_statistics()
        
        print("\n" + "="*60)
        print("✅ All tests completed!")
```

**Run it:**
```bash
poetry run python test_yolo.py
```

---

## 🎨 Step 8: Advanced Features

### Object Tracking (Video)

```python
# Add to yolo_service.py:
def track_video(
    self,
    video_path: str,
    output_path: str,
    confidence: float = 0.5
) -> dict:
    """
    Track objects in video
    
    Args:
        video_path: Input video path
        output_path: Output video path
        confidence: Confidence threshold
        
    Returns:
        Statistics about tracking
    """
    results = self.model.track(
        source=video_path,
        conf=confidence,
        save=True,
        project=str(Path(output_path).parent),
        name=Path(output_path).stem
    )
    
    total_frames = len(results)
    total_detections = sum(len(r.boxes) for r in results)
    
    return {
        "total_frames": total_frames,
        "total_detections": total_detections,
        "avg_detections_per_frame": total_detections / total_frames if total_frames > 0 else 0
    }
```

### Custom Training

```python
# Train on custom dataset
from ultralytics import YOLO

# Load pretrained model
model = YOLO('yolov8n.pt')

# Train on custom data
model.train(
    data='custom_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

### Batch Processing

```python
# Add to detection_service.py:
async def batch_detect(
    self,
    image_paths: List[str],
    confidence: float = 0.5
) -> List[DetectionJob]:
    """Process multiple images in batch"""
    jobs = []
    
    for image_path in image_paths:
        job = await self.create_job(image_path)
        job = await self.process_job(job.id, confidence=confidence)
        jobs.append(job)
    
    return jobs
```

---

## 💡 Step 9: Performance Optimization

### Use GPU Acceleration

```bash
# Install PyTorch with CUDA support
poetry add torch torchvision --index-url https://download.pytorch.org/whl/cu118

# Update .env
YOLO_DEVICE=cuda
```

**Speed Comparison:**
- CPU (Intel i7): ~500-1000ms per image
- GPU (NVIDIA RTX 3060): ~50-100ms per image
- **10x faster with GPU!**

### Model Selection

```python
# .env configurations for different needs:

# Fastest (6.3MB, ~50ms on GPU)
YOLO_MODEL_VERSION=yolov8n
YOLO_MODEL_PATH=./data/models/yolo/yolov8n.pt

# Balanced (21.5MB, ~100ms on GPU)
YOLO_MODEL_VERSION=yolov8s
YOLO_MODEL_PATH=./data/models/yolo/yolov8s.pt

# Most Accurate (130.5MB, ~300ms on GPU)
YOLO_MODEL_VERSION=yolov8x
YOLO_MODEL_PATH=./data/models/yolo/yolov8x.pt
```

### Image Preprocessing

```python
# Resize large images before detection
def preprocess_image(image_path: str, max_size: int = 1280) -> str:
    """Resize image if too large"""
    from PIL import Image
    
    img = Image.open(image_path)
    
    if max(img.size) > max_size:
        img.thumbnail((max_size, max_size))
        img.save(image_path)
    
    return image_path
```

---

## 🐛 Troubleshooting

### "Model file not found"

```bash
# Download the model
cd data/models/yolo
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8n.pt

# Or let ultralytics download it
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

### "CUDA out of memory"

```python
# Use smaller model
YOLO_MODEL_VERSION=yolov8n

# Or reduce batch size
# Or use CPU
YOLO_DEVICE=cpu
```

### "Slow detection on CPU"

```bash
# Use smaller model
ollama pull yolov8n.pt

# Resize images before detection
# Use GPU if available
```

### "No objects detected"

```python
# Lower confidence threshold
confidence = 0.3  # instead of 0.5

# Check image quality
# Ensure proper lighting and resolution
```

---

## 💰 Cost & Performance

### Hardware Requirements

| Model | Size | RAM | VRAM (GPU) | CPU Speed | GPU Speed |
|-------|------|-----|------------|-----------|-----------|
| YOLOv8n | 6.3MB | 2GB | 1GB | ~1000ms | ~50ms |
| YOLOv8s | 21.5MB | 4GB | 2GB | ~1500ms | ~100ms |
| YOLOv8m | 49.7MB | 8GB | 4GB | ~2000ms | ~150ms |
| YOLOv8x | 130.5MB | 16GB | 8GB | ~4000ms | ~300ms |

### Cost Analysis

**Option 1: Local (CPU)**
```
Hardware: Existing computer
Model: YOLOv8n (FREE)
Processing: 1000ms per image
Monthly cost: $0.00
```

**Option 2: Local (GPU)**
```
Hardware: NVIDIA GPU (one-time cost)
Model: YOLOv8s (FREE)
Processing: 100ms per image
Monthly cost: $0.00 (just electricity)
```

**Option 3: Cloud (AWS)**
```
EC2 g4dn.xlarge (1 GPU): $0.526/hour
Processing: 50ms per image (very fast)
Monthly cost: ~$378 (24/7) or pay-per-use
```

**Recommendation:** Start with local CPU, upgrade to GPU if needed!

---

## 📚 Best Practices

### 1. Confidence Threshold

```python
# Adjust based on use case:

# High precision (fewer false positives)
confidence = 0.7

# Balanced
confidence = 0.5

# High recall (catch everything)
confidence = 0.3
```

### 2. Image Quality

```python
# Optimal image specifications:
- Resolution: 640x640 to 1280x1280
- Format: JPEG, PNG
- Size: < 10MB
- Lighting: Good, consistent
```

### 3. Error Handling

```python
try:
    detections, time = yolo.detect(image_path)
except Exception as e:
    logger.error(f"Detection failed: {e}")
    # Fallback logic
```

### 4. Monitoring

```python
# Track key metrics:
- Processing time
- Objects detected per image
- Confidence distribution
- Error rate
```

---

## 🎯 Use Cases & Examples

### 1. Security Camera

```python
# Detect people in surveillance footage
detections = await service.detect_from_upload(
    image_bytes,
    "camera_feed.jpg",
    confidence=0.7
)

# Alert if person detected
people = [d for d in detections.detections if d['class'] == 'person']
if people:
    send_alert("Person detected!")
```

### 2. Inventory Management

```python
# Count products on shelves
detections = await service.detect_from_upload(image_bytes, "shelf.jpg")

# Count by category
products = {}
for det in detections.detections:
    product_type = det['class']
    products[product_type] = products.get(product_type, 0) + 1

print(f"Inventory: {products}")
```

### 3. Wildlife Monitoring

```python
# Detect animals in camera traps
animal_classes = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 
                  'elephant', 'bear', 'zebra', 'giraffe']

detections = await service.detect_from_upload(image_bytes, "camera_trap.jpg")

animals = [d for d in detections.detections if d['class'] in animal_classes]
if animals:
    log_wildlife_sighting(animals)
```

---

## 🚀 Summary

You've built a complete YOLO object detection system with:
- ✅ YOLOv8 integration
- ✅ Real-time object detection
- ✅ 80+ object classes
- ✅ Confidence filtering
- ✅ Bounding box coordinates
- ✅ Database storage
- ✅ REST API endpoints
- ✅ Batch processing
- ✅ Statistics tracking

**Total Cost: $0.00** with local inference! 🎉

---

## 🎓 Next Steps

1. **[[YOLO Video Processing]]** - Detect and track objects in videos ✨
2. **[[YOLO Custom Training]]** - Train YOLO on your own dataset ✨
3. **Real-time Streaming** - Process webcam feed
4. **Mobile Deployment** - Export to ONNX/TFLite
5. **[[YOLO RAG Integration]]** - Add AI descriptions to detections ✨
6. **Production Deploy** - See [[Docker Production Setup]]

---

## 📖 Related Guides

- **[[YOLO Video Processing]]** - Process videos with object detection ✨
- **[[YOLO Custom Training]]** - Train custom models for your objects ✨
- **[[YOLO RAG Integration]]** - Combine vision AI with language AI ✨
- [[Building a Chatbot]] - Add chat to vision system
- [[Adding RAG]] - Give context to detections
- [[Quick Start Tutorial]] - YOLO basics
- [[Provider Comparison]] - Choose hardware

---

**Congratulations!** You now have a production-ready computer vision system! 🚀🔍