# YOLO Video Processing Tutorial

Learn how to add video processing capabilities to your YOLO object detection system, including frame-by-frame analysis, object tracking, and video output generation.

---

## 🎯 What You'll Build

By the end of this tutorial, you'll have:

- ✅ **Video Upload & Processing** - Accept video files through API
- ✅ **Frame-by-Frame Detection** - Process each video frame
- ✅ **Object Tracking** - Track objects across frames with unique IDs
- ✅ **Annotated Video Output** - Generate videos with bounding boxes
- ✅ **Progress Tracking** - Monitor processing status in real-time
- ✅ **Video Analytics** - Get statistics and insights from videos

---

## 📋 Prerequisites

Before starting, make sure you have:

1. ✅ Completed the main [YOLO Detection Tutorial](YOLO-Detection.md)
2. ✅ YOLO model installed and working
3. ✅ OpenCV with video codec support
4. ✅ Sufficient storage for video files (videos can be large!)

---

## 🔧 Step 1: Install Additional Dependencies

### Update pyproject.toml

Add video processing libraries:

```toml
[tool.poetry.dependencies]
opencv-python = "^4.8.0"
opencv-contrib-python = "^4.8.0"  # For advanced tracking algorithms
ffmpeg-python = "^0.2.0"  # For video format conversion
moviepy = "^1.0.3"  # Optional: for advanced video editing
```

### Install Dependencies

```bash
poetry add opencv-python opencv-contrib-python ffmpeg-python
```

### Verify FFmpeg Installation

Video processing requires FFmpeg:

```bash
# Check if FFmpeg is installed
ffmpeg -version

# If not installed:
# Ubuntu/Debian:
sudo apt-get install ffmpeg

# macOS:
brew install ffmpeg

# Windows:
# Download from https://ffmpeg.org/download.html
```

---

## 📝 Step 2: Update Database Models

Add video-specific fields to the detection job model.

**File: `app/models/detection.py`**

```python
from sqlalchemy import Column, Integer, String, Float, DateTime, Text, Boolean
from sqlalchemy.dialects.postgresql import JSONB
from datetime import datetime
from app.core.database import Base


class DetectionJob(Base):
    __tablename__ = "detection_jobs"

    id = Column(Integer, primary_key=True, index=True)
    
    # File information
    file_path = Column(String, nullable=False)
    file_type = Column(String, nullable=False)  # 'image' or 'video'
    file_size = Column(Integer)  # in bytes
    
    # Video-specific fields
    is_video = Column(Boolean, default=False)
    video_duration = Column(Float)  # in seconds
    video_fps = Column(Float)  # frames per second
    total_frames = Column(Integer)
    processed_frames = Column(Integer, default=0)
    output_video_path = Column(String)  # path to annotated video
    
    # Detection results
    status = Column(String, default="pending")  # pending, processing, completed, failed
    model_version = Column(String, nullable=False)
    objects_detected = Column(Integer, default=0)
    detections = Column(JSONB)  # Store all detections
    
    # Tracking information (for videos)
    tracks = Column(JSONB)  # Store track IDs and their detections
    unique_objects = Column(Integer, default=0)  # Number of unique tracked objects
    
    # Performance metrics
    processing_time_ms = Column(Float)
    avg_processing_time_per_frame = Column(Float)
    
    # Error handling
    error_message = Column(Text)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime)
    completed_at = Column(DateTime)

    def __repr__(self):
        return f"<DetectionJob(id={self.id}, type={self.file_type}, status={self.status})>"
```

### Run Migration

```bash
# Create migration
poetry run alembic revision --autogenerate -m "add_video_fields_to_detection_job"

# Apply migration
poetry run alembic upgrade head
```

---

## 📝 Step 3: Create Video Processing Service

Create a dedicated service for video processing.

**File: `app/services/ai/video_processor.py`**

```python
import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Generator
import time
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class VideoProcessor:
    """
    Service for processing videos with YOLO object detection
    Handles frame extraction, detection, tracking, and output generation
    """
    
    def __init__(self, yolo_service):
        """
        Initialize video processor
        
        Args:
            yolo_service: Instance of YOLOService for object detection
        """
        self.yolo_service = yolo_service
        self.trackers = {}  # Store trackers for different tracking methods
        
    def get_video_info(self, video_path: str) -> Dict:
        """
        Extract video metadata
        
        Args:
            video_path: Path to video file
            
        Returns:
            Dictionary with video information
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        info = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "total_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            "duration": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS),
            "codec": int(cap.get(cv2.CAP_PROP_FOURCC))
        }
        
        cap.release()
        return info
    
    def extract_frames(
        self,
        video_path: str,
        sample_rate: int = 1
    ) -> Generator[Tuple[int, np.ndarray], None, None]:
        """
        Extract frames from video
        
        Args:
            video_path: Path to video file
            sample_rate: Process every Nth frame (1 = all frames)
            
        Yields:
            Tuple of (frame_number, frame_image)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
        
        frame_number = 0
        
        try:
            while True:
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                if frame_number % sample_rate == 0:
                    yield frame_number, frame
                
                frame_number += 1
        finally:
            cap.release()
    
    def process_video_simple(
        self,
        video_path: str,
        output_path: str,
        confidence: float = 0.5,
        sample_rate: int = 1,
        progress_callback: Optional[callable] = None
    ) -> Dict:
        """
        Process video with simple frame-by-frame detection (no tracking)
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video
            confidence: Detection confidence threshold
            sample_rate: Process every Nth frame
            progress_callback: Optional callback function(frame_num, total_frames)
            
        Returns:
            Dictionary with processing results and statistics
        """
        # Get video info
        video_info = self.get_video_info(video_path)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            video_info['fps'],
            (video_info['width'], video_info['height'])
        )
        
        all_detections = []
        start_time = time.time()
        frames_processed = 0
        
        try:
            for frame_num, frame in self.extract_frames(video_path, sample_rate):
                # Detect objects in frame
                detections = self.yolo_service.detect(frame, confidence=confidence)
                
                # Draw detections on frame
                annotated_frame = self.yolo_service.draw_detections(frame, detections)
                
                # Write annotated frame
                out.write(annotated_frame)
                
                # Store detections with frame number
                for detection in detections:
                    detection_with_frame = detection.to_dict()
                    detection_with_frame['frame'] = frame_num
                    all_detections.append(detection_with_frame)
                
                frames_processed += 1
                
                # Progress callback
                if progress_callback:
                    progress_callback(frame_num, video_info['total_frames'])
        
        finally:
            out.release()
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return {
            "total_frames": video_info['total_frames'],
            "frames_processed": frames_processed,
            "total_detections": len(all_detections),
            "avg_detections_per_frame": len(all_detections) / frames_processed if frames_processed > 0 else 0,
            "processing_time_ms": processing_time,
            "avg_time_per_frame": processing_time / frames_processed if frames_processed > 0 else 0,
            "detections": all_detections,
            "output_path": output_path
        }
    
    def process_video_with_tracking(
        self,
        video_path: str,
        output_path: str,
        confidence: float = 0.5,
        progress_callback: Optional[callable] = None
    ) -> Dict:
        """
        Process video with object tracking using YOLO's built-in tracker
        
        Args:
            video_path: Path to input video
            output_path: Path to save annotated video
            confidence: Detection confidence threshold
            progress_callback: Optional callback function(frame_num, total_frames)
            
        Returns:
            Dictionary with tracking results and statistics
        """
        # Get video info
        video_info = self.get_video_info(video_path)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            video_info['fps'],
            (video_info['width'], video_info['height'])
        )
        
        # Use YOLO's built-in tracking
        cap = cv2.VideoCapture(video_path)
        
        all_tracks = defaultdict(list)  # track_id -> list of detections
        frame_detections = []
        start_time = time.time()
        frame_num = 0
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Track objects (YOLO will maintain track IDs across frames)
                results = self.yolo_service.model.track(
                    frame,
                    conf=confidence,
                    persist=True,  # Persist tracks between frames
                    verbose=False
                )
                
                # Process results
                if len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    
                    for i, box in enumerate(boxes):
                        # Get bounding box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        conf = float(box.conf[0])
                        cls_id = int(box.cls[0])
                        
                        # Get track ID if available
                        track_id = int(box.id[0]) if box.id is not None else None
                        
                        detection = {
                            "frame": frame_num,
                            "track_id": track_id,
                            "class": self.yolo_service.model.names[cls_id],
                            "class_id": cls_id,
                            "confidence": conf,
                            "bbox": {
                                "x1": float(x1),
                                "y1": float(y1),
                                "x2": float(x2),
                                "y2": float(y2),
                                "width": float(x2 - x1),
                                "height": float(y2 - y1)
                            }
                        }
                        
                        frame_detections.append(detection)
                        
                        if track_id is not None:
                            all_tracks[track_id].append(detection)
                        
                        # Draw on frame
                        cv2.rectangle(
                            frame,
                            (int(x1), int(y1)),
                            (int(x2), int(y2)),
                            (0, 255, 0),
                            2
                        )
                        
                        # Draw label with track ID
                        label = f"ID:{track_id} {detection['class']} {conf:.2f}"
                        cv2.putText(
                            frame,
                            label,
                            (int(x1), int(y1) - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.5,
                            (0, 255, 0),
                            2
                        )
                
                # Write frame
                out.write(frame)
                
                frame_num += 1
                
                if progress_callback:
                    progress_callback(frame_num, video_info['total_frames'])
        
        finally:
            cap.release()
            out.release()
        
        processing_time = (time.time() - start_time) * 1000
        
        # Calculate tracking statistics
        track_durations = {
            track_id: len(detections)
            for track_id, detections in all_tracks.items()
        }
        
        return {
            "total_frames": frame_num,
            "total_detections": len(frame_detections),
            "unique_tracks": len(all_tracks),
            "avg_detections_per_frame": len(frame_detections) / frame_num if frame_num > 0 else 0,
            "processing_time_ms": processing_time,
            "avg_time_per_frame": processing_time / frame_num if frame_num > 0 else 0,
            "tracks": dict(all_tracks),
            "track_durations": track_durations,
            "detections": frame_detections,
            "output_path": output_path
        }
    
    def extract_key_frames(
        self,
        video_path: str,
        num_frames: int = 10
    ) -> List[Tuple[int, np.ndarray]]:
        """
        Extract evenly-spaced key frames from video
        
        Args:
            video_path: Path to video file
            num_frames: Number of frames to extract
            
        Returns:
            List of (frame_number, frame_image) tuples
        """
        video_info = self.get_video_info(video_path)
        total_frames = video_info['total_frames']
        
        # Calculate frame indices to extract
        if num_frames >= total_frames:
            frame_indices = list(range(total_frames))
        else:
            step = total_frames // num_frames
            frame_indices = [i * step for i in range(num_frames)]
        
        cap = cv2.VideoCapture(video_path)
        key_frames = []
        
        try:
            for frame_idx in frame_indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if ret:
                    key_frames.append((frame_idx, frame))
        finally:
            cap.release()
        
        return key_frames
    
    def create_summary_video(
        self,
        video_path: str,
        output_path: str,
        detections: List[Dict],
        confidence: float = 0.5
    ) -> str:
        """
        Create a shorter summary video showing only frames with detections
        
        Args:
            video_path: Path to input video
            output_path: Path to save summary video
            detections: List of detections with frame numbers
            confidence: Minimum confidence to include frame
            
        Returns:
            Path to summary video
        """
        # Find frames with significant detections
        frames_with_detections = set()
        for det in detections:
            if det['confidence'] >= confidence:
                frames_with_detections.add(det['frame'])
        
        if not frames_with_detections:
            raise ValueError("No frames with detections above confidence threshold")
        
        frames_with_detections = sorted(frames_with_detections)
        
        # Get video info
        video_info = self.get_video_info(video_path)
        
        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(
            output_path,
            fourcc,
            video_info['fps'],
            (video_info['width'], video_info['height'])
        )
        
        cap = cv2.VideoCapture(video_path)
        
        try:
            for frame_num in frames_with_detections:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                
                if ret:
                    # Get detections for this frame
                    frame_dets = [d for d in detections if d['frame'] == frame_num]
                    
                    # Draw detections
                    for det in frame_dets:
                        bbox = det['bbox']
                        x1, y1 = int(bbox['x1']), int(bbox['y1'])
                        x2, y2 = int(bbox['x2']), int(bbox['y2'])
                        
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        
                        label = f"{det['class']} {det['confidence']:.2f}"
                        cv2.putText(
                            frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
                        )
                    
                    out.write(frame)
        finally:
            cap.release()
            out.release()
        
        return output_path
```

---

## 📝 Step 4: Update Detection Service

Extend the detection service to handle videos.

**File: `app/services/ai/detection_service.py`**

```python
from sqlalchemy.orm import Session
from app.models.detection import DetectionJob
from app.services.ai.yolo_service import YOLOService
from app.services.ai.video_processor import VideoProcessor
from pathlib import Path
import time
from datetime import datetime
from typing import Optional, List
import logging

logger = logging.getLogger(__name__)


class DetectionService:
    """Service for managing detection jobs"""
    
    def __init__(self, db: Session):
        self.db = db
        self.yolo_service = YOLOService()
        self.video_processor = VideoProcessor(self.yolo_service)
    
    async def create_video_job(
        self,
        video_path: str,
        model_version: str = "yolov8n",
        use_tracking: bool = True
    ) -> DetectionJob:
        """
        Create a new video detection job
        
        Args:
            video_path: Path to video file
            model_version: YOLO model version to use
            use_tracking: Whether to use object tracking
            
        Returns:
            Created detection job
        """
        # Get video info
        video_info = self.video_processor.get_video_info(video_path)
        file_size = Path(video_path).stat().st_size
        
        # Create job
        job = DetectionJob(
            file_path=video_path,
            file_type="video",
            file_size=file_size,
            is_video=True,
            video_duration=video_info['duration'],
            video_fps=video_info['fps'],
            total_frames=video_info['total_frames'],
            model_version=model_version,
            status="pending"
        )
        
        self.db.add(job)
        self.db.commit()
        self.db.refresh(job)
        
        return job
    
    async def process_video_job(
        self,
        job_id: int,
        confidence: float = 0.5,
        use_tracking: bool = True,
        sample_rate: int = 1
    ) -> DetectionJob:
        """
        Process a video detection job
        
        Args:
            job_id: ID of the job to process
            confidence: Detection confidence threshold
            use_tracking: Whether to use object tracking
            sample_rate: Process every Nth frame (for simple detection)
            
        Returns:
            Updated detection job
        """
        job = self.db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
        
        if not job:
            raise ValueError(f"Job {job_id} not found")
        
        if not job.is_video:
            raise ValueError(f"Job {job_id} is not a video job")
        
        # Update status
        job.status = "processing"
        job.started_at = datetime.utcnow()
        self.db.commit()
        
        try:
            # Generate output path
            input_path = Path(job.file_path)
            output_path = input_path.parent / f"{input_path.stem}_annotated.mp4"
            
            # Progress callback
            def update_progress(frame_num: int, total_frames: int):
                job.processed_frames = frame_num
                if frame_num % 100 == 0:  # Update every 100 frames
                    self.db.commit()
            
            # Process video
            if use_tracking:
                result = self.video_processor.process_video_with_tracking(
                    video_path=job.file_path,
                    output_path=str(output_path),
                    confidence=confidence,
                    progress_callback=update_progress
                )
                
                job.tracks = result['tracks']
                job.unique_objects = result['unique_tracks']
            else:
                result = self.video_processor.process_video_simple(
                    video_path=job.file_path,
                    output_path=str(output_path),
                    confidence=confidence,
                    sample_rate=sample_rate,
                    progress_callback=update_progress
                )
            
            # Update job with results
            job.status = "completed"
            job.completed_at = datetime.utcnow()
            job.output_video_path = str(output_path)
            job.objects_detected = result['total_detections']
            job.detections = result['detections']
            job.processing_time_ms = result['processing_time_ms']
            job.avg_processing_time_per_frame = result['avg_time_per_frame']
            job.processed_frames = result['total_frames']
            
        except Exception as e:
            logger.error(f"Error processing video job {job_id}: {str(e)}")
            job.status = "failed"
            job.error_message = str(e)
            job.completed_at = datetime.utcnow()
        
        self.db.commit()
        self.db.refresh(job)
        
        return job
    
    async def get_video_analytics(self, job_id: int) -> dict:
        """
        Get detailed analytics for a processed video
        
        Args:
            job_id: ID of the video job
            
        Returns:
            Dictionary with video analytics
        """
        job = self.db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
        
        if not job or not job.is_video:
            raise ValueError(f"Video job {job_id} not found")
        
        if job.status != "completed":
            return {"error": "Job not completed yet"}
        
        # Analyze detections
        detections = job.detections or []
        
        # Count objects by class
        class_counts = {}
        for det in detections:
            cls = det['class']
            class_counts[cls] = class_counts.get(cls, 0) + 1
        
        # Calculate temporal distribution
        frames_with_detections = set(det['frame'] for det in detections)
        
        # Track statistics (if tracking was used)
        track_stats = {}
        if job.tracks:
            for track_id, track_detections in job.tracks.items():
                track_stats[track_id] = {
                    "duration_frames": len(track_detections),
                    "duration_seconds": len(track_detections) / job.video_fps,
                    "class": track_detections[0]['class'] if track_detections else None,
                    "avg_confidence": sum(d['confidence'] for d in track_detections) / len(track_detections)
                }
        
        return {
            "job_id": job.id,
            "video_duration": job.video_duration,
            "total_frames": job.total_frames,
            "frames_processed": job.processed_frames,
            "total_detections": job.objects_detected,
            "unique_objects": job.unique_objects,
            "class_distribution": class_counts,
            "frames_with_detections": len(frames_with_detections),
            "detection_density": len(frames_with_detections) / job.total_frames if job.total_frames > 0 else 0,
            "processing_time_ms": job.processing_time_ms,
            "avg_time_per_frame": job.avg_processing_time_per_frame,
            "fps_achieved": 1000 / job.avg_processing_time_per_frame if job.avg_processing_time_per_frame > 0 else 0,
            "track_statistics": track_stats
        }
```

---

## 📝 Step 5: Create API Endpoints

Add endpoints for video processing.

**File: `app/api/video_detection.py`**

```python
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, BackgroundTasks
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.services.ai.detection_service import DetectionService
from app.schemas.detection import VideoJobResponse, VideoAnalyticsResponse
from pathlib import Path
import shutil
from typing import Optional
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/video", tags=["video-detection"])


@router.post("/upload", response_model=VideoJobResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    confidence: float = 0.5,
    use_tracking: bool = True,
    sample_rate: int = 1,
    db: Session = Depends(get_db)
):
    """
    Upload and process a video file
    
    Args:
        file: Video file to process
        confidence: Detection confidence threshold (0.0-1.0)
        use_tracking: Use object tracking across frames
        sample_rate: Process every Nth frame (only for simple detection)
    
    Returns:
        Detection job information
    """
    # Validate file type
    allowed_extensions = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format. Allowed: {allowed_extensions}"
        )
    
    # Save uploaded file
    upload_dir = Path("./data/uploads/videos")
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    video_path = upload_dir / file.filename
    
    try:
        with video_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save video: {str(e)}")
    
    # Create job
    service = DetectionService(db)
    job = await service.create_video_job(
        video_path=str(video_path),
        model_version="yolov8n"
    )
    
    # Process in background
    background_tasks.add_task(
        service.process_video_job,
        job_id=job.id,
        confidence=confidence,
        use_tracking=use_tracking,
        sample_rate=sample_rate
    )
    
    return job


@router.get("/jobs/{job_id}", response_model=VideoJobResponse)
async def get_video_job(
    job_id: int,
    db: Session = Depends(get_db)
):
    """
    Get video job status and results
    
    Args:
        job_id: ID of the video job
        
    Returns:
        Video job information
    """
    service = DetectionService(db)
    job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    return job


@router.get("/jobs/{job_id}/analytics", response_model=VideoAnalyticsResponse)
async def get_video_analytics(
    job_id: int,
    db: Session = Depends(get_db)
):
    """
    Get detailed analytics for processed video
    
    Args:
        job_id: ID of the video job
        
    Returns:
        Detailed video analytics
    """
    service = DetectionService(db)
    
    try:
        analytics = await service.get_video_analytics(job_id)
        return analytics
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.get("/jobs/{job_id}/download")
async def download_processed_video(
    job_id: int,
    db: Session = Depends(get_db)
):
    """
    Download the processed video with annotations
    
    Args:
        job_id: ID of the video job
        
    Returns:
        Processed video file
    """
    job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.status != "completed":
        raise HTTPException(status_code=400, detail="Job not completed yet")
    
    if not job.output_video_path or not Path(job.output_video_path).exists():
        raise HTTPException(status_code=404, detail="Output video not found")
    
    return FileResponse(
        path=job.output_video_path,
        media_type="video/mp4",
        filename=f"detected_{Path(job.output_video_path).name}"
    )


@router.delete("/jobs/{job_id}")
async def delete_video_job(
    job_id: int,
    delete_files: bool = True,
    db: Session = Depends(get_db)
):
    """
    Delete a video job and optionally its files
    
    Args:
        job_id: ID of the video job to delete
        delete_files: Whether to delete associated video files
        
    Returns:
        Success message
    """
    job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
    
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Delete files if requested
    if delete_files:
        if job.file_path and Path(job.file_path).exists():
            Path(job.file_path).unlink()
        
        if job.output_video_path and Path(job.output_video_path).exists():
            Path(job.output_video_path).unlink()
    
    # Delete job from database
    db.delete(job)
    db.commit()
    
    return {"message": f"Job {job_id} deleted successfully"}
```

---

## 📝 Step 6: Create Response Schemas

Add schemas for video detection responses.

**File: `app/schemas/detection.py`**

```python
from pydantic import BaseModel, Field
from typing import Optional, List, Dict
from datetime import datetime


class VideoJobResponse(BaseModel):
    id: int
    file_path: str
    file_type: str
    file_size: Optional[int]
    is_video: bool
    video_duration: Optional[float]
    video_fps: Optional[float]
    total_frames: Optional[int]
    processed_frames: int
    output_video_path: Optional[str]
    status: str
    model_version: str
    objects_detected: int
    unique_objects: int
    processing_time_ms: Optional[float]
    avg_processing_time_per_frame: Optional[float]
    error_message: Optional[str]
    created_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    
    class Config:
        from_attributes = True


class VideoAnalyticsResponse(BaseModel):
    job_id: int
    video_duration: float
    total_frames: int
    frames_processed: int
    total_detections: int
    unique_objects: int
    class_distribution: Dict[str, int]
    frames_with_detections: int
    detection_density: float
    processing_time_ms: float
    avg_time_per_frame: float
    fps_achieved: float
    track_statistics: Dict[str, dict]
```

---

## 🧪 Step 7: Test Your Video Processing

### 1. Register the Router

**File: `app/main.py`**

```python
from app.api import video_detection

app.include_router(video_detection.router)
```

### 2. Start the Server

```bash
poetry run uvicorn app.main:app --reload
```

### 3. Test with Sample Video

Create a test script:

**File: `test_video_detection.py`**

```python
import requests
import time
from pathlib import Path


def test_video_upload():
    """Test video upload and processing"""
    
    # API endpoint
    url = "http://localhost:8000/api/video/upload"
    
    # Path to test video
    video_path = "path/to/your/test_video.mp4"
    
    if not Path(video_path).exists():
        print(f"❌ Video file not found: {video_path}")
        return
    
    # Upload video
    print("📤 Uploading video...")
    with open(video_path, "rb") as f:
        files = {"file": (Path(video_path).name, f, "video/mp4")}
        params = {
            "confidence": 0.5,
            "use_tracking": True
        }
        response = requests.post(url, files=files, params=params)
    
    if response.status_code != 200:
        print(f"❌ Upload failed: {response.text}")
        return
    
    job = response.json()
    job_id = job["id"]
    print(f"✅ Video uploaded! Job ID: {job_id}")
    print(f"   Status: {job['status']}")
    print(f"   Total frames: {job['total_frames']}")
    print(f"   Duration: {job['video_duration']:.2f}s")
    
    # Poll for completion
    print("\n⏳ Processing video...")
    while True:
        response = requests.get(f"http://localhost:8000/api/video/jobs/{job_id}")
        job = response.json()
        
        status = job["status"]
        processed = job["processed_frames"]
        total = job["total_frames"]
        
        if status == "completed":
            print(f"\n✅ Processing completed!")
            break
        elif status == "failed":
            print(f"\n❌ Processing failed: {job['error_message']}")
            return
        else:
            progress = (processed / total * 100) if total > 0 else 0
            print(f"   Progress: {processed}/{total} frames ({progress:.1f}%)", end="\r")
            time.sleep(2)
    
    # Get analytics
    print("\n📊 Getting analytics...")
    response = requests.get(f"http://localhost:8000/api/video/jobs/{job_id}/analytics")
    analytics = response.json()
    
    print(f"\n📈 Video Analytics:")
    print(f"   Total detections: {analytics['total_detections']}")
    print(f"   Unique objects: {analytics['unique_objects']}")
    print(f"   Detection density: {analytics['detection_density']:.2%}")
    print(f"   Processing time: {analytics['processing_time_ms']/1000:.2f}s")
    print(f"   FPS achieved: {analytics['fps_achieved']:.2f}")
    
    print(f"\n📦 Class Distribution:")
    for cls, count in analytics['class_distribution'].items():
        print(f"   {cls}: {count}")
    
    # Download processed video
    print(f"\n💾 Downloading processed video...")
    response = requests.get(
        f"http://localhost:8000/api/video/jobs/{job_id}/download",
        stream=True
    )
    
    if response.status_code == 200:
        output_path = f"output_video_{job_id}.mp4"
        with open(output_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"✅ Video saved to: {output_path}")
    else:
        print(f"❌ Download failed: {response.text}")


def test_batch_processing():
    """Test processing multiple videos"""
    
    video_dir = Path("path/to/videos")
    video_files = list(video_dir.glob("*.mp4"))
    
    if not video_files:
        print(f"❌ No videos found in {video_dir}")
        return
    
    print(f"📹 Found {len(video_files)} videos")
    
    job_ids = []
    
    # Upload all videos
    for video_path in video_files:
        print(f"📤 Uploading {video_path.name}...")
        
        with open(video_path, "rb") as f:
            files = {"file": (video_path.name, f, "video/mp4")}
            params = {"confidence": 0.5, "use_tracking": True}
            response = requests.post(
                "http://localhost:8000/api/video/upload",
                files=files,
                params=params
            )
        
        if response.status_code == 200:
            job_id = response.json()["id"]
            job_ids.append(job_id)
            print(f"   ✅ Job ID: {job_id}")
        else:
            print(f"   ❌ Failed: {response.text}")
    
    # Monitor all jobs
    print(f"\n⏳ Monitoring {len(job_ids)} jobs...")
    
    while job_ids:
        for job_id in job_ids[:]:
            response = requests.get(f"http://localhost:8000/api/video/jobs/{job_id}")
            job = response.json()
            
            if job["status"] == "completed":
                print(f"✅ Job {job_id} completed - {job['objects_detected']} objects detected")
                job_ids.remove(job_id)
            elif job["status"] == "failed":
                print(f"❌ Job {job_id} failed - {job['error_message']}")
                job_ids.remove(job_id)
        
        if job_ids:
            time.sleep(5)
    
    print("\n✅ All jobs completed!")


if __name__ == "__main__":
    print("🎬 YOLO Video Detection Test\n")
    print("=" * 50)
    
    # Test single video
    test_video_upload()
    
    # Uncomment to test batch processing
    # test_batch_processing()
```

### 4. Run the Tests

```bash
python test_video_detection.py
```

---

## 🎨 Step 8: Advanced Features

### Real-time Progress Updates with WebSockets

**File: `app/api/video_detection.py`** (add this endpoint)

```python
from fastapi import WebSocket, WebSocketDisconnect
from typing import Dict
import asyncio

# Store active connections
active_connections: Dict[int, WebSocket] = {}


@router.websocket("/ws/jobs/{job_id}")
async def websocket_job_progress(
    websocket: WebSocket,
    job_id: int,
    db: Session = Depends(get_db)
):
    """
    WebSocket endpoint for real-time job progress updates
    """
    await websocket.accept()
    active_connections[job_id] = websocket
    
    try:
        while True:
            # Get current job status
            job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
            
            if not job:
                await websocket.send_json({"error": "Job not found"})
                break
            
            # Send progress update
            progress_data = {
                "job_id": job.id,
                "status": job.status,
                "processed_frames": job.processed_frames,
                "total_frames": job.total_frames,
                "progress_percent": (job.processed_frames / job.total_frames * 100) if job.total_frames > 0 else 0,
                "objects_detected": job.objects_detected
            }
            
            await websocket.send_json(progress_data)
            
            # Break if job is completed or failed
            if job.status in ["completed", "failed"]:
                break
            
            await asyncio.sleep(1)
    
    except WebSocketDisconnect:
        if job_id in active_connections:
            del active_connections[job_id]
```

### Video Summarization

Create highlights from long videos:

```python
async def create_video_highlights(
    job_id: int,
    min_confidence: float = 0.7,
    db: Session = Depends(get_db)
):
    """
    Create a highlights video with only high-confidence detections
    """
    service = DetectionService(db)
    job = db.query(DetectionJob).filter(DetectionJob.id == job_id).first()
    
    if not job or job.status != "completed":
        raise HTTPException(status_code=400, detail="Job not ready for highlights")
    
    # Filter high-confidence detections
    high_conf_detections = [
        d for d in job.detections 
        if d['confidence'] >= min_confidence
    ]
    
    # Create summary video
    output_path = Path(job.output_video_path).parent / f"highlights_{job.id}.mp4"
    
    service.video_processor.create_summary_video(
        video_path=job.file_path,
        output_path=str(output_path),
        detections=high_conf_detections,
        confidence=min_confidence
    )
    
    return FileResponse(
        path=output_path,
        media_type="video/mp4",
        filename=f"highlights_{job.id}.mp4"
    )
```

---

## 💡 Step 9: Performance Optimization

### GPU Acceleration

Ensure GPU is used for faster processing:

```python
# In yolo_service.py
def __init__(self, model_path: str = "yolov8n.pt", device: str = "cuda"):
    """
    Initialize with GPU if available
    """
    import torch
    
    if device == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available, using CPU")
        device = "cpu"
    
    self._model = YOLO(model_path)
    self._model.to(device)
    logger.info(f"YOLO model loaded on {device}")
```

### Parallel Frame Processing

Process multiple frames in parallel:

```python
from concurrent.futures import ThreadPoolExecutor
import numpy as np


def process_video_parallel(
    self,
    video_path: str,
    output_path: str,
    confidence: float = 0.5,
    num_workers: int = 4
) -> Dict:
    """
    Process video with parallel frame processing
    """
    # Extract all frames first
    frames = []
    for frame_num, frame in self.extract_frames(video_path):
        frames.append((frame_num, frame))
    
    # Process frames in parallel
    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(
            lambda x: (x[0], self.yolo_service.detect(x[1], confidence)),
            frames
        ))
    
    # ... continue with writing output video
```

### Frame Skipping for Fast Preview

```python
def quick_preview(
    self,
    video_path: str,
    sample_every: int = 30  # Process 1 frame every second at 30fps
) -> Dict:
    """
    Quick preview by processing fewer frames
    """
    return self.process_video_simple(
        video_path=video_path,
        output_path=video_path.replace('.mp4', '_preview.mp4'),
        sample_rate=sample_every
    )
```

---

## 🐛 Troubleshooting

### "Codec not supported"

**Problem:** OpenCV can't write video with certain codecs.

**Solution:**
```python
# Try different codecs
fourcc_options = [
    cv2.VideoWriter_fourcc(*'mp4v'),  # MPEG-4
    cv2.VideoWriter_fourcc(*'x264'),  # H.264
    cv2.VideoWriter_fourcc(*'avc1'),  # H.264
]

for fourcc in fourcc_options:
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if out.isOpened():
        break
```

### "Out of memory" with large videos

**Problem:** Video too large to process in one go.

**Solution:**
```python
# Process video in chunks
chunk_size = 1000  # Process 1000 frames at a time

for chunk_start in range(0, total_frames, chunk_size):
    chunk_end = min(chunk_start + chunk_size, total_frames)
    # Process this chunk
```

### Slow processing on CPU

**Problem:** Video processing is too slow.

**Solutions:**
1. Use GPU: `device="cuda"`
2. Use smaller model: `yolov8n.pt` instead of `yolov8x.pt`
3. Increase sample rate: Process every 5th frame
4. Lower resolution: Resize frames before detection

---

## 💰 Cost & Performance

### Processing Times (Approximate)

| Hardware | Model | FPS | 1 min video |
|----------|-------|-----|-------------|
| CPU (Intel i7) | YOLOv8n | 5-10 | 3-6 min |
| CPU (Intel i7) | YOLOv8m | 2-4 | 7-15 min |
| GPU (RTX 3060) | YOLOv8n | 60-100 | 30-40 sec |
| GPU (RTX 3060) | YOLOv8m | 30-50 | 1-2 min |
| GPU (A100) | YOLOv8x | 100+ | 20-30 sec |

### Storage Requirements

- **Input video:** Varies (typically 10-100 MB per minute)
- **Output video:** ~Same as input (annotations add minimal size)
- **Database:** ~1 KB per detection

---

## 📚 Best Practices

### 1. Validate Videos Before Processing

```python
def validate_video(video_path: str) -> bool:
    """Check if video is valid and readable"""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        return False
    
    # Check if we can read at least one frame
    ret, frame = cap.read()
    cap.release()
    
    return ret
```

### 2. Set Reasonable Timeouts

```python
# Don't process videos longer than 10 minutes
MAX_VIDEO_DURATION = 600  # seconds

if video_info['duration'] > MAX_VIDEO_DURATION:
    raise ValueError(f"Video too long. Max: {MAX_VIDEO_DURATION}s")
```

### 3. Clean Up Old Files

```python
from datetime import timedelta

# Delete jobs older than 7 days
cutoff_date = datetime.utcnow() - timedelta(days=7)
old_jobs = db.query(DetectionJob).filter(
    DetectionJob.created_at < cutoff_date
).all()

for job in old_jobs:
    # Delete files and database record
    await delete_video_job(job.id, delete_files=True)
```

### 4. Monitor Resource Usage

```python
import psutil

def check_resources():
    """Check if system has enough resources"""
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage('/')
    
    if memory.percent > 90:
        raise RuntimeError("Insufficient memory")
    
    if disk.percent > 95:
        raise RuntimeError("Insufficient disk space")
```

---

## 🎯 Use Cases

### 1. Security Monitoring

Process security camera footage:

```python
# Detect people and vehicles
results = await process_video_job(
    job_id=job_id,
    confidence=0.6,
    use_tracking=True
)

# Alert on specific objects
for detection in results.detections:
    if detection['class'] in ['person', 'car'] and detection['confidence'] > 0.8:
        send_alert(detection)
```

### 2. Wildlife Monitoring

Track animals in wildlife videos:

```python
# Focus on animal classes
animal_classes = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']

# Filter detections
animal_detections = [
    d for d in detections 
    if d['class'] in animal_classes
]
```

### 3. Traffic Analysis

Analyze traffic patterns:

```python
# Count vehicles by type
analytics = await get_video_analytics(job_id)

vehicle_types = {
    'car': analytics['class_distribution'].get('car', 0),
    'truck': analytics['class_distribution'].get('truck', 0),
    'bus': analytics['class_distribution'].get('bus', 0),
    'motorcycle': analytics['class_distribution'].get('motorcycle', 0)
}

print(f"Total vehicles: {sum(vehicle_types.values())}")
```

---

## 🚀 Summary

You've successfully added video processing to your YOLO detection system! You can now:

✅ **Upload and process videos** with object detection  
✅ **Track objects** across frames with unique IDs  
✅ **Generate annotated videos** with bounding boxes  
✅ **Monitor progress** in real-time  
✅ **Get detailed analytics** about detected objects  
✅ **Download processed videos** through the API  

---

## 🎓 What's Next?

Continue with the remaining Next Steps:

2. **Custom Training** - Train YOLO on your own dataset
3. **Real-time Streaming** - Process webcam/RTSP feeds
4. **Mobile Deployment** - Export models for mobile
5. **Combine with RAG** - Add AI descriptions to detections

---

## 📖 Related Tutorials

- [YOLO Object Detection](YOLO-Detection.md) - Main YOLO tutorial
- [Docker Production Setup](Docker-Production-Setup.md) - Deploy to production
- [AI Service Integration](AI-Service-Integration.md) - Integrate with other AI services