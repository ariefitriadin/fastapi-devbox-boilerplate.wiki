# YOLO + RAG Integration Tutorial

Learn how to combine computer vision (YOLO) with language AI (RAG/LLMs) to create intelligent systems that can "see" and "describe" what they detect.

---

## 🎯 What You'll Build

By the end of this tutorial, you'll have:

- ✅ **Vision + Language AI** - Combine YOLO detection with LLM descriptions
- ✅ **Context-Aware Descriptions** - Use RAG to add domain knowledge
- ✅ **Interactive Chat** - Talk about detected objects
- ✅ **Image Captioning** - Generate natural language descriptions
- ✅ **Video Narration** - Stream descriptions of video content
- ✅ **Accessibility Features** - Describe scenes for visually impaired users
- ✅ **Smart Alerts** - Intelligent notifications based on detections

---

## 📋 Why Combine Vision + Language?

### The Power of Multi-Modal AI

**YOLO alone tells you:**
- "Detected: person, car, dog"
- Bounding box coordinates
- Confidence scores

**YOLO + RAG tells you:**
- "A person wearing a red jacket is walking their golden retriever near a blue sedan parked on the street"
- Context about what's happening
- Answers to questions about the scene
- Alerts based on specific scenarios

### Real-World Use Cases

1. **🦾 Accessibility**
   - Describe scenes for visually impaired users
   - Real-time navigation assistance
   - Document and sign reading

2. **🏪 Retail Analytics**
   - "Customer examining product A for 30 seconds"
   - "Shelf appears to be running low on item X"
   - Automated inventory insights

3. **🛡️ Security**
   - "Person entered restricted area at 2:30 PM"
   - "Unattended bag detected in lobby"
   - Context-aware alerting

4. **🏭 Manufacturing**
   - "Defect detected on product serial ABC123"
   - "Assembly step 3 completed successfully"
   - Quality control reporting

5. **🚗 Autonomous Systems**
   - "Pedestrian crossing from left"
   - "Stop sign ahead at 50 meters"
   - Decision-making support

---

## 📝 Prerequisites

Before starting, ensure you have:

1. ✅ Completed [[YOLO Detection]] tutorial
2. ✅ Completed [[Adding RAG]] tutorial
3. ✅ LLM service configured (Ollama, OpenAI, or Anthropic)
4. ✅ Vector database set up (optional, for RAG)
5. ✅ YOLO model installed and working

---

## 🏗️ Architecture Overview

```
┌─────────────┐
│   Image/    │
│   Video     │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│    YOLO     │ ──► Detections: [person, car, dog]
│  Detection  │     Coordinates: [(x1,y1,x2,y2), ...]
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Context    │ ──► Structured data about detections
│  Builder    │     Relationships, counts, positions
└──────┬──────┘
       │
       ▼
┌─────────────┐
│    RAG      │ ──► Domain knowledge retrieval
│  Database   │     Product info, safety rules, etc.
└──────┬──────┘
       │
       ▼
┌─────────────┐
│     LLM     │ ──► Natural language description
│ (Ollama etc)│     "A person walking their dog..."
└─────────────┘
```

---

## 🔧 Step 1: Create Vision Context Builder

First, we need to convert YOLO detections into structured context for the LLM.

**File: `app/services/ai/vision_context.py`**

```python
"""
Vision Context Builder - Convert YOLO detections to LLM-friendly context
"""

from typing import List, Dict, Any, Optional
from collections import Counter
import json


class VisionContext:
    """Build context from YOLO detections for LLM consumption"""
    
    def __init__(self, detections: List[Dict], image_width: int, image_height: int):
        """
        Initialize with detections
        
        Args:
            detections: List of YOLO detection dictionaries
            image_width: Width of the image
            image_height: Height of the image
        """
        self.detections = detections
        self.image_width = image_width
        self.image_height = image_height
    
    def get_object_counts(self) -> Dict[str, int]:
        """Count objects by class"""
        classes = [d['class'] for d in self.detections]
        return dict(Counter(classes))
    
    def get_spatial_description(self, detection: Dict) -> str:
        """
        Get spatial position description
        
        Returns: "center", "top-left", "bottom-right", etc.
        """
        bbox = detection['bbox']
        center_x = (bbox['x1'] + bbox['x2']) / 2
        center_y = (bbox['y1'] + bbox['y2']) / 2
        
        # Normalize to 0-1
        norm_x = center_x / self.image_width
        norm_y = center_y / self.image_height
        
        # Determine position
        h_pos = "left" if norm_x < 0.33 else "center" if norm_x < 0.66 else "right"
        v_pos = "top" if norm_y < 0.33 else "middle" if norm_y < 0.66 else "bottom"
        
        if h_pos == "center" and v_pos == "middle":
            return "center of image"
        elif h_pos == "center":
            return f"{v_pos} center"
        elif v_pos == "middle":
            return f"{h_pos} side"
        else:
            return f"{v_pos}-{h_pos}"
    
    def get_size_description(self, detection: Dict) -> str:
        """Get relative size description"""
        bbox = detection['bbox']
        area = bbox['width'] * bbox['height']
        image_area = self.image_width * self.image_height
        relative_size = area / image_area
        
        if relative_size > 0.3:
            return "large"
        elif relative_size > 0.1:
            return "medium-sized"
        else:
            return "small"
    
    def get_relationships(self) -> List[Dict]:
        """Find spatial relationships between objects"""
        relationships = []
        
        for i, det1 in enumerate(self.detections):
            for det2 in self.detections[i+1:]:
                rel = self._get_relationship(det1, det2)
                if rel:
                    relationships.append(rel)
        
        return relationships
    
    def _get_relationship(self, det1: Dict, det2: Dict) -> Optional[Dict]:
        """Determine relationship between two objects"""
        bbox1 = det1['bbox']
        bbox2 = det2['bbox']
        
        # Calculate centers
        center1_x = (bbox1['x1'] + bbox1['x2']) / 2
        center1_y = (bbox1['y1'] + bbox1['y2']) / 2
        center2_x = (bbox2['x1'] + bbox2['x2']) / 2
        center2_y = (bbox2['y1'] + bbox2['y2']) / 2
        
        # Determine relationship
        dx = center2_x - center1_x
        dy = center2_y - center1_y
        
        # Check if objects are close
        distance = (dx**2 + dy**2) ** 0.5
        if distance < self.image_width * 0.3:  # Within 30% of image width
            if abs(dx) > abs(dy):
                direction = "right of" if dx > 0 else "left of"
            else:
                direction = "below" if dy > 0 else "above"
            
            return {
                "object1": det1['class'],
                "object2": det2['class'],
                "relationship": direction
            }
        
        return None
    
    def build_structured_context(self) -> Dict[str, Any]:
        """Build comprehensive structured context"""
        return {
            "total_objects": len(self.detections),
            "object_counts": self.get_object_counts(),
            "objects": [
                {
                    "class": d['class'],
                    "confidence": d['confidence'],
                    "position": self.get_spatial_description(d),
                    "size": self.get_size_description(d),
                    "bbox": d['bbox']
                }
                for d in self.detections
            ],
            "relationships": self.get_relationships(),
            "image_dimensions": {
                "width": self.image_width,
                "height": self.image_height
            }
        }
    
    def build_text_context(self) -> str:
        """Build text description for LLM"""
        if not self.detections:
            return "No objects detected in the image."
        
        context_parts = []
        
        # Object counts
        counts = self.get_object_counts()
        count_desc = ", ".join([f"{count} {obj}{'s' if count > 1 else ''}" 
                                for obj, count in counts.items()])
        context_parts.append(f"Detected: {count_desc}")
        
        # Individual objects with positions
        for det in self.detections:
            obj_desc = (
                f"- {det['class'].capitalize()} "
                f"({self.get_size_description(det)}) "
                f"located in the {self.get_spatial_description(det)} "
                f"(confidence: {det['confidence']:.0%})"
            )
            context_parts.append(obj_desc)
        
        # Relationships
        relationships = self.get_relationships()
        if relationships:
            context_parts.append("\nSpatial relationships:")
            for rel in relationships[:5]:  # Limit to 5 relationships
                context_parts.append(
                    f"- {rel['object1']} is {rel['relationship']} {rel['object2']}"
                )
        
        return "\n".join(context_parts)
    
    def build_simple_description(self) -> str:
        """Build simple one-line description"""
        if not self.detections:
            return "Empty scene with no objects detected."
        
        counts = self.get_object_counts()
        
        if len(counts) == 1:
            obj, count = list(counts.items())[0]
            return f"Scene contains {count} {obj}{'s' if count > 1 else ''}."
        else:
            items = [f"{count} {obj}{'s' if count > 1 else ''}" 
                    for obj, count in list(counts.items())[:3]]
            
            if len(counts) > 3:
                return f"Scene contains {', '.join(items)}, and more."
            else:
                return f"Scene contains {', '.join(items)}."
```

---

## 🤖 Step 2: Create Vision-Language Service

Combine YOLO with LLM for intelligent descriptions.

**File: `app/services/ai/vision_language_service.py`**

```python
"""
Vision-Language Service - Integrate YOLO with LLMs for descriptions
"""

from typing import Dict, List, Optional, Any
import json
from app.services.ai.yolo_service import YOLOService
from app.services.ai.vision_context import VisionContext
from app.services.ai.llm.client import LLMClient
from app.core.config import settings
import logging

logger = logging.getLogger(__name__)


class VisionLanguageService:
    """Service for vision + language AI integration"""
    
    def __init__(
        self,
        yolo_service: Optional[YOLOService] = None,
        llm_client: Optional[LLMClient] = None
    ):
        """
        Initialize vision-language service
        
        Args:
            yolo_service: YOLO detection service
            llm_client: LLM client for text generation
        """
        self.yolo_service = yolo_service or YOLOService()
        self.llm_client = llm_client or LLMClient()
    
    def describe_image(
        self,
        image_path: str,
        style: str = "detailed",
        confidence: float = 0.5,
        include_context: bool = True
    ) -> Dict[str, Any]:
        """
        Detect objects and generate natural language description
        
        Args:
            image_path: Path to image
            style: Description style (simple, detailed, technical, creative)
            confidence: Detection confidence threshold
            include_context: Include structured context in response
            
        Returns:
            Dictionary with detections, description, and context
        """
        # Detect objects
        detections = self.yolo_service.detect(image_path, confidence=confidence)
        
        if not detections:
            return {
                "detections": [],
                "description": "No objects detected in the image.",
                "object_count": 0
            }
        
        # Build context
        import cv2
        img = cv2.imread(image_path)
        height, width = img.shape[:2]
        
        vision_context = VisionContext(
            detections=[d.to_dict() for d in detections],
            image_width=width,
            image_height=height
        )
        
        # Get structured context
        structured_context = vision_context.build_structured_context()
        text_context = vision_context.build_text_context()
        
        # Generate description using LLM
        description = self._generate_description(
            text_context,
            structured_context,
            style
        )
        
        result = {
            "detections": [d.to_dict() for d in detections],
            "description": description,
            "object_count": len(detections),
        }
        
        if include_context:
            result["context"] = structured_context
        
        return result
    
    def _generate_description(
        self,
        text_context: str,
        structured_context: Dict,
        style: str
    ) -> str:
        """Generate natural language description using LLM"""
        
        # Build prompt based on style
        system_prompts = {
            "simple": "You are a helpful assistant that describes images simply and clearly in one sentence.",
            "detailed": "You are a helpful assistant that provides detailed, natural descriptions of images.",
            "technical": "You are a technical analyst that provides precise, analytical descriptions of images.",
            "creative": "You are a creative writer that describes images in an engaging, vivid way.",
            "accessibility": "You are an accessibility assistant helping visually impaired users understand images. Be clear, detailed, and helpful."
        }
        
        user_prompts = {
            "simple": f"Describe this scene in one simple sentence:\n\n{text_context}",
            "detailed": f"Describe this scene in detail. Focus on what's happening, spatial relationships, and any notable details:\n\n{text_context}",
            "technical": f"Provide a technical analysis of this scene including object counts, positions, and confidence levels:\n\n{text_context}",
            "creative": f"Describe this scene in a creative, engaging way that brings it to life:\n\n{text_context}",
            "accessibility": f"Describe this scene for a visually impaired user. Include all important details about objects, their positions, and what might be happening:\n\n{text_context}"
        }
        
        system_prompt = system_prompts.get(style, system_prompts["detailed"])
        user_prompt = user_prompts.get(style, user_prompts["detailed"])
        
        try:
            response = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.7 if style == "creative" else 0.3
            )
            
            return response.strip()
        
        except Exception as e:
            logger.error(f"Error generating description: {e}")
            # Fallback to simple description
            return VisionContext(
                structured_context["objects"],
                structured_context["image_dimensions"]["width"],
                structured_context["image_dimensions"]["height"]
            ).build_simple_description()
    
    def answer_about_image(
        self,
        image_path: str,
        question: str,
        confidence: float = 0.5
    ) -> Dict[str, Any]:
        """
        Answer questions about an image
        
        Args:
            image_path: Path to image
            question: Question to answer
            confidence: Detection confidence threshold
            
        Returns:
            Dictionary with answer and supporting detections
        """
        # Detect objects
        detections = self.yolo_service.detect(image_path, confidence=confidence)
        
        # Build context
        import cv2
        img = cv2.imread(image_path)
        height, width = img.shape[:2]
        
        vision_context = VisionContext(
            detections=[d.to_dict() for d in detections],
            image_width=width,
            image_height=height
        )
        
        text_context = vision_context.build_text_context()
        structured_context = vision_context.build_structured_context()
        
        # Generate answer
        system_prompt = """You are a helpful assistant that answers questions about images based on object detection results. 
Be accurate and only mention objects that were actually detected. If you cannot answer based on the detections, say so."""
        
        user_prompt = f"""Based on these object detections, answer the following question:

Detections:
{text_context}

Question: {question}

Answer the question clearly and concisely based only on the detected objects."""
        
        try:
            answer = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1  # Low temperature for factual answers
            )
            
            return {
                "question": question,
                "answer": answer.strip(),
                "detections": [d.to_dict() for d in detections],
                "object_count": len(detections)
            }
        
        except Exception as e:
            logger.error(f"Error answering question: {e}")
            return {
                "question": question,
                "answer": "I encountered an error trying to answer this question.",
                "error": str(e)
            }
    
    def describe_video_frame(
        self,
        frame,
        frame_number: int,
        confidence: float = 0.5,
        style: str = "simple"
    ) -> Dict[str, Any]:
        """
        Describe a single video frame
        
        Args:
            frame: Video frame (numpy array)
            frame_number: Frame number
            confidence: Detection confidence threshold
            style: Description style
            
        Returns:
            Dictionary with frame description
        """
        # Detect objects in frame
        detections = self.yolo_service.detect(frame, confidence=confidence)
        
        if not detections:
            return {
                "frame": frame_number,
                "description": "No objects visible in this frame.",
                "object_count": 0
            }
        
        # Build context
        height, width = frame.shape[:2]
        vision_context = VisionContext(
            detections=[d.to_dict() for d in detections],
            image_width=width,
            image_height=height
        )
        
        text_context = vision_context.build_text_context()
        structured_context = vision_context.build_structured_context()
        
        # Generate description
        description = self._generate_description(
            text_context,
            structured_context,
            style
        )
        
        return {
            "frame": frame_number,
            "description": description,
            "object_count": len(detections),
            "detections": [d.to_dict() for d in detections]
        }
    
    def generate_alerts(
        self,
        detections: List[Dict],
        alert_rules: List[Dict]
    ) -> List[Dict]:
        """
        Generate intelligent alerts based on detections and rules
        
        Args:
            detections: List of detections
            alert_rules: List of alert rule dictionaries
            
        Returns:
            List of triggered alerts
        """
        alerts = []
        
        for rule in alert_rules:
            if self._check_rule(detections, rule):
                # Generate natural language alert using LLM
                alert_description = self._generate_alert_description(
                    detections,
                    rule
                )
                
                alerts.append({
                    "rule_name": rule.get("name", "Unnamed Rule"),
                    "severity": rule.get("severity", "info"),
                    "description": alert_description,
                    "timestamp": None,  # Add timestamp in caller
                    "relevant_detections": self._get_relevant_detections(
                        detections,
                        rule
                    )
                })
        
        return alerts
    
    def _check_rule(self, detections: List[Dict], rule: Dict) -> bool:
        """Check if alert rule is triggered"""
        rule_type = rule.get("type")
        
        if rule_type == "object_present":
            # Alert if specific object is detected
            target_objects = rule.get("objects", [])
            detected_classes = [d['class'] for d in detections]
            return any(obj in detected_classes for obj in target_objects)
        
        elif rule_type == "object_count":
            # Alert if object count exceeds threshold
            target_object = rule.get("object")
            threshold = rule.get("threshold", 1)
            count = sum(1 for d in detections if d['class'] == target_object)
            return count >= threshold
        
        elif rule_type == "area_intrusion":
            # Alert if object enters specific area
            area = rule.get("area")  # {"x1": ..., "y1": ..., "x2": ..., "y2": ...}
            target_objects = rule.get("objects", [])
            
            for det in detections:
                if det['class'] in target_objects:
                    bbox = det['bbox']
                    # Check if bbox overlaps with area
                    if self._boxes_overlap(bbox, area):
                        return True
        
        return False
    
    def _boxes_overlap(self, box1: Dict, box2: Dict) -> bool:
        """Check if two bounding boxes overlap"""
        return not (box1['x2'] < box2['x1'] or
                   box1['x1'] > box2['x2'] or
                   box1['y2'] < box2['y1'] or
                   box1['y1'] > box2['y2'])
    
    def _get_relevant_detections(
        self,
        detections: List[Dict],
        rule: Dict
    ) -> List[Dict]:
        """Get detections relevant to the alert rule"""
        rule_type = rule.get("type")
        
        if rule_type == "object_present":
            target_objects = rule.get("objects", [])
            return [d for d in detections if d['class'] in target_objects]
        
        elif rule_type == "object_count":
            target_object = rule.get("object")
            return [d for d in detections if d['class'] == target_object]
        
        return detections
    
    def _generate_alert_description(
        self,
        detections: List[Dict],
        rule: Dict
    ) -> str:
        """Generate natural language alert description"""
        relevant_dets = self._get_relevant_detections(detections, rule)
        
        context = f"Alert triggered: {rule.get('name')}\n"
        context += f"Detected: {', '.join([d['class'] for d in relevant_dets])}"
        
        try:
            response = self.llm_client.chat(
                messages=[
                    {
                        "role": "system",
                        "content": "Generate a clear, concise alert message based on object detections."
                    },
                    {
                        "role": "user",
                        "content": f"{context}\n\nGenerate a brief alert message (one sentence):"
                    }
                ],
                temperature=0.3,
                max_tokens=100
            )
            
            return response.strip()
        
        except Exception as e:
            logger.error(f"Error generating alert: {e}")
            return f"Alert: {rule.get('name')} - {len(relevant_dets)} objects detected"
```

---

## 📡 Step 3: Add RAG for Domain Knowledge

Enhance descriptions with domain-specific knowledge.

**File: `app/services/ai/vision_rag_service.py`**

```python
"""
Vision RAG Service - Add domain knowledge to vision descriptions
"""

from typing import List, Dict, Optional
from app.services.ai.vision_language_service import VisionLanguageService
from app.services.ai.rag.vector_store import VectorStore
import logging

logger = logging.getLogger(__name__)


class VisionRAGService(VisionLanguageService):
    """Enhanced vision-language service with RAG capabilities"""
    
    def __init__(
        self,
        yolo_service=None,
        llm_client=None,
        vector_store: Optional[VectorStore] = None
    ):
        """
        Initialize with RAG support
        
        Args:
            yolo_service: YOLO service
            llm_client: LLM client
            vector_store: Vector store for knowledge retrieval
        """
        super().__init__(yolo_service, llm_client)
        self.vector_store = vector_store
    
    def describe_with_context(
        self,
        image_path: str,
        domain: str = "general",
        confidence: float = 0.5,
        style: str = "detailed"
    ) -> Dict:
        """
        Describe image with domain-specific context from RAG
        
        Args:
            image_path: Path to image
            domain: Domain for context (retail, security, medical, etc.)
            confidence: Detection confidence threshold
            style: Description style
            
        Returns:
            Enhanced description with domain knowledge
        """
        # Get basic description
        result = self.describe_image(image_path, style, confidence, include_context=True)
        
        if not self.vector_store or not result.get("detections"):
            return result
        
        # Retrieve domain knowledge
        detected_objects = list(set([d['class'] for d in result['detections']]))
        domain_context = self._retrieve_domain_knowledge(detected_objects, domain)
        
        if domain_context:
            # Enhance description with domain knowledge
            enhanced_desc = self._enhance_with_knowledge(
                result['description'],
                domain_context,
                result['context']
            )
            result['description'] = enhanced_desc
            result['domain_context'] = domain_context
        
        return result
    
    def _retrieve_domain_knowledge(
        self,
        objects: List[str],
        domain: str
    ) -> List[Dict]:
        """Retrieve relevant domain knowledge"""
        if not self.vector_store:
            return []
        
        knowledge = []
        
        for obj in objects:
            query = f"{domain} {obj}"
            
            try:
                results = self.vector_store.search(
                    query=query,
                    limit=2,
                    filters={"domain": domain}
                )
                
                knowledge.extend(results)
            
            except Exception as e:
                logger.error(f"Error retrieving knowledge for {obj}: {e}")
        
        return knowledge
    
    def _enhance_with_knowledge(
        self,
        base_description: str,
        domain_context: List[Dict],
        structured_context: Dict
    ) -> str:
        """Enhance description with domain knowledge"""
        
        if not domain_context:
            return base_description
        
        # Format domain knowledge
        knowledge_text = "\n".join([
            f"- {item.get('content', '')}"
            for item in domain_context
        ])
        
        system_prompt = """You are enhancing an image description with domain-specific knowledge. 
Combine the base description with the additional context to create a more informative description. 
Keep it natural and conversational."""
        
        user_prompt = f"""Base description:
{base_description}

Additional domain knowledge:
{knowledge_text}

Enhance the description by incorporating relevant domain knowledge. Keep it concise but informative."""
        
        try:
            enhanced = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.5
            )
            
            return enhanced.strip()
        
        except Exception as e:
            logger.error(f"Error enhancing description: {e}")
            return base_description
    
    def answer_with_knowledge(
        self,
        image_path: str,
        question: str,
        domain: str = "general",
        confidence: float = 0.5
    ) -> Dict:
        """Answer questions with domain knowledge"""
        
        # Get basic answer
        result = self.answer_about_image(image_path, question, confidence)
        
        if not self.vector_store:
            return result
        
        # Retrieve relevant knowledge for the question
        try:
            knowledge = self.vector_store.search(
                query=question,
                limit=3,
                filters={"domain": domain}
            )
            
            if knowledge:
                # Re-generate answer with knowledge
                enhanced_answer = self._answer_with_context(
                    question,
                    result.get('detections', []),
                    knowledge
                )
                result['answer'] = enhanced_answer
                result['knowledge_used'] = knowledge
        
        except Exception as e:
            logger.error(f"Error retrieving knowledge: {e}")
        
        return result
    
    def _answer_with_context(
        self,
        question: str,
        detections: List[Dict],
        knowledge: List[Dict]
    ) -> str:
        """Generate answer using detections and knowledge"""
        
        detection_context = "\n".join([
            f"- {d['class']} (confidence: {d['confidence']:.0%})"
            for d in detections
        ])
        
        knowledge_context = "\n".join([
            f"- {item.get('content', '')}"
            for item in knowledge
        ])
        
        system_prompt = """You are answering questions about images using both object detection results and domain knowledge. 
Provide accurate, helpful answers based on the available information."""
        
        user_prompt = f"""Question: {question}

Detected objects:
{detection_context}

Relevant knowledge:
{knowledge_context}

Answer the question using both the detections and knowledge:"""
        
        try:
            answer = self.llm_client.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.2
            )
            
            return answer.strip()
        
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return "I encountered an error generating an answer."
```

---

## 🌐 Step 4: Create API Endpoints

**File: `app/api/vision_language.py`**

```python
"""
Vision + Language API endpoints
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Optional, List
from app.services.ai.vision_language_service import VisionLanguageService
from app.services.ai.vision_rag_service import VisionRAGService
from pathlib import Path
import tempfile
import logging

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/vision-language", tags=["vision-language"])


# Request/Response Models
class ImageDescribeRequest(BaseModel):
    style: str = "detailed"
    confidence: float = 0.5
    domain: Optional[str] = "general"
    use_rag: bool = False


class ImageQuestionRequest(BaseModel):
    question: str
    confidence: float = 0.5
    domain: Optional[str] = "general"
    use_rag: bool = False


class ImageDescribeResponse(BaseModel):
    description: str
    object_count: int
    detections: List[dict]
    context: Optional[dict] = None
    domain_context: Optional[List[dict]] = None


class ImageQuestionResponse(BaseModel):
    question: str
    answer: str
    object_count: int
    detections: List[dict]
    knowledge_used: Optional[List[dict]] = None


@router.post("/describe", response_model=ImageDescribeResponse)
async def describe_image(
    file: UploadFile = File(...),
    style: str = "detailed",
    confidence: float = 0.5,
    domain: str = "general",
    use_rag: bool = False
):
    """
    Generate natural language description of an image
    
    Args:
        file: Image file to analyze
        style: Description style (simple, detailed, technical, creative, accessibility)
        confidence: Detection confidence threshold
        domain: Domain for RAG context (retail, security, medical, etc.)
        use_rag: Whether to use RAG for enhanced descriptions
    
    Returns:
        Natural language description with detections
    """
    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        # Create service
        if use_rag:
            service = VisionRAGService()
            result = service.describe_with_context(
                tmp_path,
                domain=domain,
                confidence=confidence,
                style=style
            )
        else:
            service = VisionLanguageService()
            result = service.describe_image(
                tmp_path,
                style=style,
                confidence=confidence,
                include_context=True
            )
        
        return result
    
    finally:
        # Clean up temp file
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/question", response_model=ImageQuestionResponse)
async def answer_question(
    file: UploadFile = File(...),
    question: str = "What's in this image?",
    confidence: float = 0.5,
    domain: str = "general",
    use_rag: bool = False
):
    """
    Answer questions about an image
    
    Args:
        file: Image file to analyze
        question: Question to answer about the image
        confidence: Detection confidence threshold
        domain: Domain for RAG context
        use_rag: Whether to use RAG for knowledge-enhanced answers
    
    Returns:
        Answer with supporting detections
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        if use_rag:
            service = VisionRAGService()
            result = service.answer_with_knowledge(
                tmp_path,
                question=question,
                domain=domain,
                confidence=confidence
            )
        else:
            service = VisionLanguageService()
            result = service.answer_about_image(
                tmp_path,
                question=question,
                confidence=confidence
            )
        
        return result
    
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/describe-video")
async def describe_video(
    file: UploadFile = File(...),
    frame_interval: int = 30,
    confidence: float = 0.5,
    style: str = "simple"
):
    """
    Generate descriptions for video frames
    
    Args:
        file: Video file to analyze
        frame_interval: Process every Nth frame
        confidence: Detection confidence threshold
        style: Description style
    
    Returns:
        Frame-by-frame descriptions
    """
    import cv2
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        service = VisionLanguageService()
        
        cap = cv2.VideoCapture(tmp_path)
        descriptions = []
        frame_num = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_num % frame_interval == 0:
                desc = service.describe_video_frame(
                    frame,
                    frame_num,
                    confidence=confidence,
                    style=style
                )
                descriptions.append(desc)
            
            frame_num += 1
        
        cap.release()
        
        return {
            "total_frames": frame_num,
            "descriptions": descriptions,
            "frame_interval": frame_interval
        }
    
    finally:
        Path(tmp_path).unlink(missing_ok=True)


@router.post("/generate-alerts")
async def generate_alerts(
    file: UploadFile = File(...),
    confidence: float = 0.5,
    alert_rules: List[dict] = []
):
    """
    Generate intelligent alerts based on detections
    
    Args:
        file: Image file to analyze
        confidence: Detection confidence threshold
        alert_rules: List of alert rule configurations
    
    Returns:
        Triggered alerts with descriptions
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp_file:
        content = await file.read()
        tmp_file.write(content)
        tmp_path = tmp_file.name
    
    try:
        service = VisionLanguageService()
        
        # Detect objects
        detections = service.yolo_service.detect(tmp_path, confidence=confidence)
        detections_dict = [d.to_dict() for d in detections]
        
        # Generate alerts
        alerts = service.generate_alerts(detections_dict, alert_rules)
        
        return {
            "alerts": alerts,
            "detections": detections_dict,
            "alert_count": len(alerts)
        }
    
    finally:
        Path(tmp_path).unlink(missing_ok=True)
```

---

## 🧪 Step 5: Test Your Vision-Language System

### Example Test Scripts

**File: `examples/test_vision_language.py`**

```python
"""
Test Vision + Language Integration
"""

import requests
from pathlib import Path


def test_image_description():
    """Test image description endpoint"""
    print("\n" + "=" * 60)
    print("TEST 1: Image Description")
    print("=" * 60)
    
    url = "http://localhost:8000/api/vision-language/describe"
    
    # Test with different styles
    styles = ["simple", "detailed", "creative", "accessibility"]
    
    for style in styles:
        print(f"\n📝 Testing {style} style...")
        
        with open("test_image.jpg", "rb") as f:
            files = {"file": f}
            params = {"style": style, "confidence": 0.5}
            
            response = requests.post(url, files=files, params=params)
            
            if response.status_code == 200:
                result = response.json()
                print(f"✅ {style.capitalize()} description:")
                print(f"   {result['description']}")
                print(f"   Objects detected: {result['object_count']}")
            else:
                print(f"❌ Error: {response.status_code}")


def test_question_answering():
    """Test question answering about images"""
    print("\n" + "=" * 60)
    print("TEST 2: Question Answering")
    print("=" * 60)
    
    url = "http://localhost:8000/api/vision-language/question"
    
    questions = [
        "How many people are in the image?",
        "What color is the car?",
        "Where is the dog located?",
        "Is there a traffic light visible?",
        "What is the person doing?"
    ]
    
    for question in questions:
        print(f"\n❓ Question: {question}")
        
        with open("test_image.jpg", "rb") as f:
            files = {"file": f}
            params = {"question": question, "confidence": 0.5}
            
            response = requests.post(url, files=files, params=params)
            
            if response.status_code == 200:
                result = response.json()
                print(f"💬 Answer: {result['answer']}")
            else:
                print(f"❌ Error: {response.status_code}")


def test_video_description():
    """Test video frame description"""
    print("\n" + "=" * 60)
    print("TEST 3: Video Description")
    print("=" * 60)
    
    url = "http://localhost:8000/api/vision-language/describe-video"
    
    with open("test_video.mp4", "rb") as f:
        files = {"file": f}
        params = {
            "frame_interval": 30,
            "confidence": 0.5,
            "style": "simple"
        }
        
        print("📹 Processing video...")
        response = requests.post(url, files=files, params=params)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Processed {result['total_frames']} frames")
            print(f"📊 Generated {len(result['descriptions'])} descriptions")
            
            print("\n🎬 Sample descriptions:")
            for desc in result['descriptions'][:3]:
                print(f"   Frame {desc['frame']}: {desc['description']}")
        else:
            print(f"❌ Error: {response.status_code}")


def test_alerts():
    """Test alert generation"""
    print("\n" + "=" * 60)
    print("TEST 4: Alert Generation")
    print("=" * 60)
    
    url = "http://localhost:8000/api/vision-language/generate-alerts"
    
    # Define alert rules
    alert_rules = [
        {
            "name": "Person Detection",
            "type": "object_present",
            "objects": ["person"],
            "severity": "info"
        },
        {
            "name": "Multiple Vehicles",
            "type": "object_count",
            "object": "car",
            "threshold": 3,
            "severity": "warning"
        }
    ]
    
    with open("test_image.jpg", "rb") as f:
        files = {"file": f}
        data = {
            "confidence": 0.5,
            "alert_rules": alert_rules
        }
        
        response = requests.post(url, files=files, json=data)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Generated {result['alert_count']} alerts")
            
            for alert in result['alerts']:
                print(f"\n🚨 {alert['rule_name']} ({alert['severity']})")
                print(f"   {alert['description']}")
        else:
            print(f"❌ Error: {response.status_code}")


def test_rag_enhanced():
    """Test RAG-enhanced descriptions"""
    print("\n" + "=" * 60)
    print("TEST 5: RAG-Enhanced Descriptions")
    print("=" * 60)
    
    url = "http://localhost:8000/api/vision-language/describe"
    
    with open("test_image.jpg", "rb") as f:
        files = {"file": f}
        params = {
            "style": "detailed",
            "confidence": 0.5,
            "domain": "retail",
            "use_rag": True
        }
        
        print("🔍 Generating RAG-enhanced description...")
        response = requests.post(url, files=files, params=params)
        
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Description with domain knowledge:")
            print(f"   {result['description']}")
            
            if result.get('domain_context'):
                print(f"\n📚 Used {len(result['domain_context'])} knowledge items")
        else:
            print(f"❌ Error: {response.status_code}")


if __name__ == "__main__":
    print("🎯 VISION + LANGUAGE INTEGRATION TESTS")
    
    # Run tests
    test_image_description()
    test_question_answering()
    test_video_description()
    test_alerts()
    test_rag_enhanced()
    
    print("\n" + "=" * 60)
    print("✅ ALL TESTS COMPLETED")
    print("=" * 60)
```

---

## 🎨 Step 6: Build Interactive Chat Interface

Create a chatbot that can see and describe images.

**File: `examples/vision_chatbot.py`**

```python
"""
Interactive Vision Chatbot - Chat about images
"""

from app.services.ai.vision_language_service import VisionLanguageService
import sys


class VisionChatbot:
    """Chatbot that can see and discuss images"""
    
    def __init__(self):
        self.service = VisionLanguageService()
        self.current_image = None
        self.detections = None
        self.context = None
    
    def load_image(self, image_path: str):
        """Load and analyze an image"""
        print(f"📸 Analyzing image: {image_path}")
        
        result = self.service.describe_image(
            image_path,
            style="detailed",
            confidence=0.5,
            include_context=True
        )
        
        self.current_image = image_path
        self.detections = result['detections']
        self.context = result.get('context')
        
        print(f"\n🔍 I can see:")
        print(f"   {result['description']}")
        print(f"\n💬 Ask me anything about this image!")
    
    def chat(self):
        """Start interactive chat session"""
        print("\n" + "=" * 60)
        print("🤖 VISION CHATBOT")
        print("=" * 60)
        print("\nCommands:")
        print("  load <path>  - Load a new image")
        print("  describe     - Describe current image again")
        print("  quit         - Exit chatbot")
        print("\nOr just ask questions about the image!")
        print("=" * 60)
        
        while True:
            try:
                user_input = input("\nYou: ").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.lower() == "quit":
                    print("👋 Goodbye!")
                    break
                
                elif user_input.lower().startswith("load "):
                    image_path = user_input[5:].strip()
                    self.load_image(image_path)
                
                elif user_input.lower() == "describe":
                    if self.current_image:
                        result = self.service.describe_image(
                            self.current_image,
                            style="detailed",
                            confidence=0.5
                        )
                        print(f"\n🤖 Bot: {result['description']}")
                    else:
                        print("\n🤖 Bot: No image loaded. Use 'load <path>' first.")
                
                else:
                    # Answer question
                    if self.current_image:
                        result = self.service.answer_about_image(
                            self.current_image,
                            question=user_input,
                            confidence=0.5
                        )
                        print(f"\n🤖 Bot: {result['answer']}")
                    else:
                        print("\n🤖 Bot: Please load an image first using 'load <path>'")
            
            except KeyboardInterrupt:
                print("\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")


if __name__ == "__main__":
    chatbot = VisionChatbot()
    
    # Load initial image if provided
    if len(sys.argv) > 1:
        chatbot.load_image(sys.argv[1])
    
    chatbot.chat()
```

---

## 💡 Real-World Applications

### 1. Accessibility Assistant

```python
# accessibility_assistant.py
"""
Help visually impaired users understand their surroundings
"""

def describe_scene_for_accessibility(image_path):
    """Generate accessibility-focused description"""
    service = VisionLanguageService()
    
    result = service.describe_image(
        image_path,
        style="accessibility",
        confidence=0.4  # Lower threshold for more coverage
    )
    
    # Speak description (using text-to-speech)
    import pyttsx3
    engine = pyttsx3.init()
    engine.say(result['description'])
    engine.runAndWait()
    
    return result
```

### 2. Retail Analytics

```python
# retail_analytics.py
"""
Analyze retail spaces and customer behavior
"""

def analyze_retail_scene(image_path):
    """Analyze retail scene with domain knowledge"""
    service = VisionRAGService()
    
    result = service.describe_with_context(
        image_path,
        domain="retail",
        confidence=0.5
    )
    
    # Extract insights
    print("📊 Retail Analytics:")
    print(f"   {result['description']}")
    
    # Check for specific scenarios
    alerts = service.generate_alerts(
        result['detections'],
        alert_rules=[
            {
                "name": "Low Shelf Stock",
                "type": "object_count",
                "object": "product",
                "threshold": 3,
                "severity": "warning"
            }
        ]
    )
    
    return result, alerts
```

### 3. Security Monitoring

```python
# security_monitor.py
"""
Intelligent security monitoring with alerts
"""

def monitor_security_feed(video_path):
    """Monitor security feed with intelligent alerts"""
    import cv2
    
    service = VisionLanguageService()
    cap = cv2.VideoCapture(video_path)
    
    alert_rules = [
        {
            "name": "Unauthorized Person",
            "type": "area_intrusion",
            "objects": ["person"],
            "area": {"x1": 100, "y1": 100, "x2": 500, "y2": 400},
            "severity": "critical"
        },
        {
            "name": "Unattended Bag",
            "type": "object_present",
            "objects": ["backpack", "suitcase", "handbag"],
            "severity": "warning"
        }
    ]
    
    frame_num = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_num % 30 == 0:  # Check every second
            detections = service.yolo_service.detect(frame)
            detections_dict = [d.to_dict() for d in detections]
            
            alerts = service.generate_alerts(detections_dict, alert_rules)
            
            for alert in alerts:
                print(f"🚨 {alert['rule_name']}: {alert['description']}")
                # Send notification, log to database, etc.
        
        frame_num += 1
    
    cap.release()
```

---

## 🚀 Summary

Congratulations! You now have a powerful vision + language AI system that can:

✅ **Describe images** in natural language  
✅ **Answer questions** about visual content  
✅ **Generate video narrations** frame-by-frame  
✅ **Create intelligent alerts** based on detections  
✅ **Add domain knowledge** with RAG integration  
✅ **Build accessible** applications for visually impaired users  

---

## 🎓 Next Steps

Continue with remaining tutorials:

3. **Real-time Streaming** - Process webcam/RTSP feeds
4. **Mobile Deployment** - Export to ONNX/TFLite  
6. **Production Deploy** - See [[Docker Production Setup]]

---

## 📖 Related Tutorials

- [[YOLO Detection]] - Basic object detection
- [[YOLO Video Processing]] - Process videos  
- [[Adding RAG]] - RAG fundamentals
- [[Building a Chatbot]] - Chatbot basics

---

**You can now build AI systems that truly "see" and "understand"! 🤖👁️**