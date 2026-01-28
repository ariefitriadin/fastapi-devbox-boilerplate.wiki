# Cost Optimization Guide

Master the art of running LLM applications cost-effectively while maintaining quality and performance.

---

## 🎯 What You'll Learn

By the end of this guide, you'll know how to:

- ✅ **Understand Costs** - How LLM pricing works (tokens, models, providers)
- ✅ **Measure Usage** - Track and monitor your spending
- ✅ **Optimize Prompts** - Reduce tokens without sacrificing quality
- ✅ **Cache Intelligently** - Avoid redundant API calls
- ✅ **Choose Models Wisely** - Right model for the right task
- ✅ **Batch Processing** - Process multiple requests efficiently
- ✅ **Rate Limiting** - Control costs and prevent abuse
- ✅ **Local Alternatives** - When to use local models (Ollama)
- ✅ **Monitor & Alert** - Set budgets and get notified

---

## 💰 Part 1: Understanding LLM Costs

### How Pricing Works

LLMs charge based on **tokens** (not characters or words):

```
1 token ≈ 4 characters ≈ 0.75 words (English)

Example:
"Hello, world!" = 4 tokens
"The quick brown fox jumps" = 6 tokens
```

### Token Types

- **Input Tokens** - Your prompt
- **Output Tokens** - Model's response
- **Context Tokens** - Previous conversation history (in chat)

### Provider Pricing (as of 2024)

**OpenAI:**
```
GPT-4 Turbo:
- Input: $10 / 1M tokens
- Output: $30 / 1M tokens

GPT-3.5 Turbo:
- Input: $0.50 / 1M tokens
- Output: $1.50 / 1M tokens
```

**Anthropic Claude:**
```
Claude 3 Opus:
- Input: $15 / 1M tokens
- Output: $75 / 1M tokens

Claude 3 Sonnet:
- Input: $3 / 1M tokens
- Output: $15 / 1M tokens

Claude 3 Haiku:
- Input: $0.25 / 1M tokens
- Output: $1.25 / 1M tokens
```

**Ollama (Local):**
```
Hardware Costs:
- CPU only: $0 per token (slow)
- GPU (RTX 3060): ~$300 upfront, $0.10/hour electricity
- GPU (A100): Cloud rental ~$1-3/hour
```

### Cost Calculator

```python
def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    model: str = "gpt-3.5-turbo"
) -> float:
    """Calculate cost for API call"""
    
    pricing = {
        "gpt-4-turbo": {"input": 10, "output": 30},
        "gpt-3.5-turbo": {"input": 0.5, "output": 1.5},
        "claude-3-opus": {"input": 15, "output": 75},
        "claude-3-sonnet": {"input": 3, "output": 15},
        "claude-3-haiku": {"input": 0.25, "output": 1.25},
    }
    
    if model not in pricing:
        raise ValueError(f"Unknown model: {model}")
    
    prices = pricing[model]
    
    # Cost per million tokens
    input_cost = (input_tokens / 1_000_000) * prices["input"]
    output_cost = (output_tokens / 1_000_000) * prices["output"]
    
    return input_cost + output_cost


# Example
cost = calculate_cost(
    input_tokens=500,
    output_tokens=200,
    model="gpt-3.5-turbo"
)
print(f"Cost: ${cost:.6f}")  # $0.000550
```

---

## 📊 Part 2: Measuring and Monitoring

### Usage Tracking Service

**File: `app/services/usage_tracker.py`**

```python
"""
Usage Tracking Service - Monitor LLM API usage and costs
"""

from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)


class UsageTracker:
    """Track and analyze LLM usage"""
    
    def __init__(self):
        self.usage_log = []
        self.daily_totals = defaultdict(lambda: {
            "requests": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost": 0.0
        })
    
    def log_request(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        cost: float,
        user_id: Optional[str] = None,
        endpoint: Optional[str] = None
    ):
        """Log an API request"""
        
        entry = {
            "timestamp": datetime.utcnow(),
            "model": model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "cost": cost,
            "user_id": user_id,
            "endpoint": endpoint
        }
        
        self.usage_log.append(entry)
        
        # Update daily totals
        date_key = entry["timestamp"].date().isoformat()
        self.daily_totals[date_key]["requests"] += 1
        self.daily_totals[date_key]["input_tokens"] += input_tokens
        self.daily_totals[date_key]["output_tokens"] += output_tokens
        self.daily_totals[date_key]["cost"] += cost
        
        logger.info(
            f"LLM Request: {model} | Tokens: {input_tokens}→{output_tokens} | Cost: ${cost:.6f}"
        )
    
    def get_stats(
        self,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None
    ) -> Dict:
        """Get usage statistics for date range"""
        
        # Filter by date range
        if start_date is None:
            start_date = datetime.utcnow() - timedelta(days=30)
        if end_date is None:
            end_date = datetime.utcnow()
        
        filtered = [
            entry for entry in self.usage_log
            if start_date <= entry["timestamp"] <= end_date
        ]
        
        if not filtered:
            return {
                "total_requests": 0,
                "total_cost": 0.0,
                "total_tokens": 0
            }
        
        # Calculate totals
        total_cost = sum(e["cost"] for e in filtered)
        total_tokens = sum(e["total_tokens"] for e in filtered)
        
        # Model breakdown
        model_stats = defaultdict(lambda: {"requests": 0, "cost": 0.0, "tokens": 0})
        for entry in filtered:
            model = entry["model"]
            model_stats[model]["requests"] += 1
            model_stats[model]["cost"] += entry["cost"]
            model_stats[model]["tokens"] += entry["total_tokens"]
        
        # User breakdown
        user_stats = defaultdict(lambda: {"requests": 0, "cost": 0.0})
        for entry in filtered:
            if entry["user_id"]:
                user_stats[entry["user_id"]]["requests"] += 1
                user_stats[entry["user_id"]]["cost"] += entry["cost"]
        
        return {
            "period": {
                "start": start_date.isoformat(),
                "end": end_date.isoformat()
            },
            "total_requests": len(filtered),
            "total_cost": total_cost,
            "total_tokens": total_tokens,
            "avg_cost_per_request": total_cost / len(filtered),
            "avg_tokens_per_request": total_tokens / len(filtered),
            "by_model": dict(model_stats),
            "by_user": dict(user_stats),
            "daily_totals": dict(self.daily_totals)
        }
    
    def get_top_users(self, limit: int = 10) -> List[Dict]:
        """Get top users by cost"""
        
        user_costs = defaultdict(float)
        for entry in self.usage_log:
            if entry["user_id"]:
                user_costs[entry["user_id"]] += entry["cost"]
        
        sorted_users = sorted(
            user_costs.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return [
            {"user_id": user, "cost": cost}
            for user, cost in sorted_users[:limit]
        ]
    
    def check_budget(self, daily_budget: float) -> Dict:
        """Check if current daily usage exceeds budget"""
        
        today = datetime.utcnow().date().isoformat()
        today_usage = self.daily_totals[today]
        
        return {
            "budget": daily_budget,
            "spent": today_usage["cost"],
            "remaining": daily_budget - today_usage["cost"],
            "percentage_used": (today_usage["cost"] / daily_budget) * 100,
            "over_budget": today_usage["cost"] > daily_budget
        }


# Global instance
usage_tracker = UsageTracker()
```

### Monitoring Dashboard API

**File: `app/api/monitoring.py`**

```python
"""
Cost Monitoring API Endpoints
"""

from fastapi import APIRouter, HTTPException
from datetime import datetime, timedelta
from app.services.usage_tracker import usage_tracker

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])


@router.get("/usage")
async def get_usage(days: int = 30):
    """Get usage statistics"""
    
    start_date = datetime.utcnow() - timedelta(days=days)
    stats = usage_tracker.get_stats(start_date=start_date)
    
    return stats


@router.get("/budget")
async def check_budget(daily_budget: float = 10.0):
    """Check daily budget status"""
    
    budget_status = usage_tracker.check_budget(daily_budget)
    
    return budget_status


@router.get("/top-users")
async def get_top_users(limit: int = 10):
    """Get top users by cost"""
    
    top_users = usage_tracker.get_top_users(limit)
    
    return {"top_users": top_users}
```

---

## 🎯 Part 3: Token Optimization

### Technique 1: Prompt Compression

```python
def compress_prompt(prompt: str) -> str:
    """Compress prompt while maintaining meaning"""
    
    # Remove unnecessary whitespace
    compressed = " ".join(prompt.split())
    
    # Remove filler words (carefully!)
    filler_words = ["please", "kindly", "very", "really", "just"]
    words = compressed.split()
    compressed = " ".join(w for w in words if w.lower() not in filler_words)
    
    # Use abbreviations (context-dependent)
    replacements = {
        "for example": "e.g.",
        "that is": "i.e.",
        "and so forth": "etc.",
        "approximately": "~",
    }
    
    for long, short in replacements.items():
        compressed = compressed.replace(long, short)
    
    return compressed


# Example
original = "Please, could you very kindly summarize this for example"
compressed = compress_prompt(original)
print(f"Original: {original} ({len(original)} chars)")
print(f"Compressed: {compressed} ({len(compressed)} chars)")
# Saves ~30% tokens
```

### Technique 2: Smart Context Management

```python
class ContextManager:
    """Manage conversation context efficiently"""
    
    def __init__(self, max_tokens: int = 2000):
        self.max_tokens = max_tokens
        self.messages = []
    
    def add_message(self, role: str, content: str):
        """Add message to context"""
        self.messages.append({"role": role, "content": content})
    
    def get_context(self, strategy: str = "sliding_window") -> list:
        """Get optimized context based on strategy"""
        
        if strategy == "sliding_window":
            return self._sliding_window()
        elif strategy == "summarize_old":
            return self._summarize_old()
        elif strategy == "keep_important":
            return self._keep_important()
        else:
            return self.messages
    
    def _sliding_window(self, window_size: int = 5) -> list:
        """Keep only recent N messages"""
        return self.messages[-window_size:]
    
    def _summarize_old(self) -> list:
        """Summarize old messages, keep recent ones"""
        
        if len(self.messages) <= 10:
            return self.messages
        
        # Keep first (system) and last 5 messages
        system_msg = self.messages[0] if self.messages[0]["role"] == "system" else None
        recent_msgs = self.messages[-5:]
        old_msgs = self.messages[1:-5] if system_msg else self.messages[:-5]
        
        # Create summary of old messages
        old_text = "\n".join([f"{m['role']}: {m['content']}" for m in old_msgs])
        summary = f"Previous conversation summary: {old_text[:200]}..."
        
        result = []
        if system_msg:
            result.append(system_msg)
        result.append({"role": "system", "content": summary})
        result.extend(recent_msgs)
        
        return result
    
    def _keep_important(self) -> list:
        """Keep messages with important keywords"""
        
        important_keywords = ["error", "urgent", "important", "critical"]
        
        important = []
        for msg in self.messages:
            if any(kw in msg["content"].lower() for kw in important_keywords):
                important.append(msg)
        
        # Always include recent messages
        recent = self.messages[-3:]
        
        # Combine and deduplicate
        combined = important + [m for m in recent if m not in important]
        
        return combined
```

### Technique 3: Response Length Control

```python
def optimize_response_length(prompt: str, max_tokens: int = 150) -> str:
    """Add explicit length constraints"""
    
    length_instructions = {
        50: "Respond in 1-2 sentences.",
        100: "Respond in 2-3 sentences.",
        150: "Respond in 1 paragraph.",
        300: "Respond in 2-3 paragraphs.",
        500: "Provide a detailed response."
    }
    
    # Find appropriate instruction
    instruction = length_instructions.get(
        min(length_instructions.keys(), key=lambda x: abs(x - max_tokens)),
        "Be concise."
    )
    
    return f"{prompt}\n\n{instruction}"


# Example
prompt = "Explain quantum computing"
optimized = optimize_response_length(prompt, max_tokens=100)
print(optimized)
# Saves 50%+ tokens on output
```

---

## 💾 Part 4: Intelligent Caching

### Response Cache

**File: `app/services/cache_service.py`**

```python
"""
Response Caching Service - Cache LLM responses
"""

import hashlib
import json
from typing import Any, Optional
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)


class ResponseCache:
    """Cache LLM responses to avoid redundant API calls"""
    
    def __init__(self, ttl_hours: int = 24):
        self.cache = {}
        self.ttl = timedelta(hours=ttl_hours)
        self.hits = 0
        self.misses = 0
    
    def _make_key(self, prompt: str, model: str, temperature: float) -> str:
        """Create cache key from request parameters"""
        
        # Create deterministic key
        data = {
            "prompt": prompt.strip(),
            "model": model,
            "temperature": temperature
        }
        
        serialized = json.dumps(data, sort_keys=True)
        return hashlib.sha256(serialized.encode()).hexdigest()
    
    def get(
        self,
        prompt: str,
        model: str,
        temperature: float = 0.7
    ) -> Optional[str]:
        """Get cached response if available"""
        
        # Don't cache high-temperature requests (non-deterministic)
        if temperature > 0.3:
            return None
        
        key = self._make_key(prompt, model, temperature)
        
        if key in self.cache:
            entry = self.cache[key]
            
            # Check if expired
            if datetime.utcnow() - entry["timestamp"] > self.ttl:
                del self.cache[key]
                self.misses += 1
                return None
            
            self.hits += 1
            logger.info(f"Cache HIT: {key[:8]}... (saved API call)")
            return entry["response"]
        
        self.misses += 1
        return None
    
    def set(
        self,
        prompt: str,
        model: str,
        temperature: float,
        response: str
    ):
        """Cache response"""
        
        if temperature > 0.3:
            return  # Don't cache non-deterministic
        
        key = self._make_key(prompt, model, temperature)
        
        self.cache[key] = {
            "response": response,
            "timestamp": datetime.utcnow()
        }
        
        logger.info(f"Cache SET: {key[:8]}...")
    
    def clear(self):
        """Clear all cached responses"""
        self.cache.clear()
        logger.info("Cache cleared")
    
    def get_stats(self) -> dict:
        """Get cache statistics"""
        
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "cached_entries": len(self.cache),
            "estimated_savings": f"${(self.hits * 0.001):.2f}"  # Rough estimate
        }


# Global instance
response_cache = ResponseCache(ttl_hours=24)
```

### Semantic Caching

```python
class SemanticCache:
    """Cache based on semantic similarity, not exact match"""
    
    def __init__(self, similarity_threshold: float = 0.95):
        self.cache = []  # List of (embedding, response) tuples
        self.threshold = similarity_threshold
    
    def get(self, prompt: str, embedder) -> Optional[str]:
        """Get response if semantically similar prompt exists"""
        
        # Get embedding for current prompt
        current_embedding = embedder.embed(prompt)
        
        # Find most similar cached prompt
        best_match = None
        best_similarity = 0
        
        for cached_embedding, response, timestamp in self.cache:
            similarity = self._cosine_similarity(current_embedding, cached_embedding)
            
            if similarity > best_similarity and similarity >= self.threshold:
                best_similarity = similarity
                best_match = response
        
        if best_match:
            logger.info(f"Semantic cache HIT (similarity: {best_similarity:.2f})")
        
        return best_match
    
    def set(self, prompt: str, response: str, embedder):
        """Cache response with embedding"""
        
        embedding = embedder.embed(prompt)
        self.cache.append((embedding, response, datetime.utcnow()))
        
        # Limit cache size
        if len(self.cache) > 1000:
            self.cache.pop(0)
    
    def _cosine_similarity(self, a, b) -> float:
        """Calculate cosine similarity between vectors"""
        import numpy as np
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
```

---

## 🎲 Part 5: Model Selection Strategy

### Model Router

```python
class ModelRouter:
    """Route requests to appropriate model based on complexity"""
    
    def __init__(self):
        self.models = {
            "simple": {
                "name": "gpt-3.5-turbo",
                "cost_per_1k": 0.002,
                "max_tokens": 4096
            },
            "medium": {
                "name": "gpt-4-turbo",
                "cost_per_1k": 0.01,
                "max_tokens": 128000
            },
            "complex": {
                "name": "gpt-4",
                "cost_per_1k": 0.03,
                "max_tokens": 8192
            },
            "local": {
                "name": "llama2",
                "cost_per_1k": 0.0,
                "max_tokens": 4096
            }
        }
    
    def route(self, prompt: str, task_type: str = "auto") -> str:
        """Select best model for the task"""
        
        if task_type == "auto":
            task_type = self._classify_task(prompt)
        
        # Simple tasks -> cheap models
        if task_type in ["classification", "extraction", "simple_qa"]:
            return self.models["simple"]["name"]
        
        # Medium complexity -> balanced model
        elif task_type in ["summarization", "translation", "code_review"]:
            return self.models["medium"]["name"]
        
        # Complex tasks -> powerful model
        elif task_type in ["reasoning", "creative_writing", "complex_analysis"]:
            return self.models["complex"]["name"]
        
        # Default to simple
        return self.models["simple"]["name"]
    
    def _classify_task(self, prompt: str) -> str:
        """Classify task complexity from prompt"""
        
        # Simple heuristics
        prompt_lower = prompt.lower()
        
        # Classification/extraction keywords
        if any(word in prompt_lower for word in ["classify", "extract", "categorize", "label"]):
            return "classification"
        
        # Simple Q&A
        if len(prompt.split()) < 50 and "?" in prompt:
            return "simple_qa"
        
        # Reasoning keywords
        if any(word in prompt_lower for word in ["explain why", "analyze", "reason", "prove"]):
            return "reasoning"
        
        # Creative keywords
        if any(word in prompt_lower for word in ["write", "create", "generate story"]):
            return "creative_writing"
        
        # Default to medium
        return "summarization"
    
    def estimate_cost(self, prompt: str, model_name: str, output_tokens: int = 500) -> float:
        """Estimate cost for request"""
        
        input_tokens = len(prompt.split()) * 1.3  # Rough estimate
        
        model = next((m for m in self.models.values() if m["name"] == model_name), None)
        if not model:
            return 0.0
        
        total_tokens = input_tokens + output_tokens
        return (total_tokens / 1000) * model["cost_per_1k"]
```

### Model Comparison

```
Task: Classify customer sentiment

Option 1: GPT-4
- Cost: $0.030 per 1K tokens
- Accuracy: 95%
- Speed: 2s

Option 2: GPT-3.5-turbo
- Cost: $0.002 per 1K tokens  ← 15x cheaper
- Accuracy: 92%
- Speed: 0.5s

Option 3: Ollama (local)
- Cost: $0.000
- Accuracy: 85%
- Speed: 3s (CPU) or 0.3s (GPU)

Decision: Use GPT-3.5-turbo for production (best balance)
```

---

## 🔄 Part 6: Batch Processing

### Batch Processor

```python
class BatchProcessor:
    """Process multiple requests efficiently"""
    
    def __init__(self, batch_size: int = 10, delay_seconds: float = 1.0):
        self.batch_size = batch_size
        self.delay = delay_seconds
        self.queue = []
    
    async def add_to_batch(self, request: dict) -> str:
        """Add request to batch queue"""
        
        self.queue.append(request)
        
        # Process when batch is full
        if len(self.queue) >= self.batch_size:
            return await self.process_batch()
        
        return "queued"
    
    async def process_batch(self) -> list:
        """Process accumulated requests"""
        
        if not self.queue:
            return []
        
        # Combine prompts efficiently
        combined_prompt = self._combine_prompts(self.queue)
        
        # Single API call
        response = await llm_client.chat(combined_prompt)
        
        # Parse and distribute responses
        results = self._parse_batch_response(response, len(self.queue))
        
        # Clear queue
        self.queue.clear()
        
        logger.info(f"Processed batch of {len(results)} requests")
        
        return results
    
    def _combine_prompts(self, requests: list) -> str:
        """Combine multiple requests into one prompt"""
        
        combined = "Process these requests:\n\n"
        
        for i, req in enumerate(requests, 1):
            combined += f"Request {i}:\n{req['prompt']}\n\n"
        
        combined += "Respond in this format:\n"
        combined += "Request 1: [response]\n"
        combined += "Request 2: [response]\n"
        combined += "etc."
        
        return combined
    
    def _parse_batch_response(self, response: str, count: int) -> list:
        """Parse batch response into individual results"""
        
        results = []
        lines = response.split("\n")
        
        current = ""
        for line in lines:
            if line.startswith("Request "):
                if current:
                    results.append(current.strip())
                current = line.split(":", 1)[1] if ":" in line else ""
            else:
                current += "\n" + line
        
        if current:
            results.append(current.strip())
        
        return results
```

---

## 🚦 Part 7: Rate Limiting

### Rate Limiter

```python
from datetime import datetime, timedelta
from collections import defaultdict


class RateLimiter:
    """Limit API calls per user/endpoint"""
    
    def __init__(self):
        self.requests = defaultdict(list)
        self.limits = {
            "per_minute": 10,
            "per_hour": 100,
            "per_day": 1000
        }
    
    def check_limit(self, user_id: str) -> tuple[bool, str]:
        """Check if user has exceeded rate limit"""
        
        now = datetime.utcnow()
        user_requests = self.requests[user_id]
        
        # Remove old requests
        user_requests[:] = [
            req for req in user_requests
            if now - req < timedelta(days=1)
        ]
        
        # Check limits
        minute_ago = now - timedelta(minutes=1)
        hour_ago = now - timedelta(hours=1)
        day_ago = now - timedelta(days=1)
        
        recent_minute = sum(1 for req in user_requests if req > minute_ago)
        recent_hour = sum(1 for req in user_requests if req > hour_ago)
        recent_day = sum(1 for req in user_requests if req > day_ago)
        
        if recent_minute >= self.limits["per_minute"]:
            return False, f"Rate limit: {self.limits['per_minute']} requests per minute"
        
        if recent_hour >= self.limits["per_hour"]:
            return False, f"Rate limit: {self.limits['per_hour']} requests per hour"
        
        if recent_day >= self.limits["per_day"]:
            return False, f"Rate limit: {self.limits['per_day']} requests per day"
        
        return True, "OK"
    
    def record_request(self, user_id: str):
        """Record a request"""
        self.requests[user_id].append(datetime.utcnow())
```

---

## 🏠 Part 8: When to Use Local Models

### Decision Matrix

```python
def should_use_local_model(task: dict) -> bool:
    """Decide if local model is appropriate"""
    
    # Use local if:
    use_local = (
        # Simple task
        task.get("complexity") == "simple"
        
        # Privacy sensitive
        or task.get("contains_pii") is True
        
        # High volume
        or task.get("requests_per_day", 0) > 10000
        
        # Offline capability needed
        or task.get("requires_offline") is True
        
        # Low latency critical
        or task.get("max_latency_ms", float('inf')) < 100
    )
    
    # Don't use local if:
    avoid_local = (
        # Complex reasoning needed
        task.get("requires_reasoning") is True
        
        # Need latest information
        or task.get("needs_current_info") is True
        
        # No GPU available
        or not has_gpu()
    )
    
    return use_local and not avoid_local


def has_gpu() -> bool:
    """Check if GPU is available"""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False
```

### Cost Comparison

```python
def compare_costs(requests_per_day: int, avg_tokens_per_request: int):
    """Compare cloud vs local costs"""
    
    # Cloud costs (GPT-3.5-turbo)
    cloud_cost_per_token = 0.002 / 1000  # $0.002 per 1K tokens
    monthly_requests = requests_per_day * 30
    monthly_tokens = monthly_requests * avg_tokens_per_request
    monthly_cloud_cost = monthly_tokens * cloud_cost_per_token
    
    # Local costs
    gpu_rental_hourly = 1.5  # A100 rental
    hours_per_month = 730
    monthly_local_cost = gpu_rental_hourly * hours_per_month
    
    # Or hardware purchase
    gpu_purchase_cost = 5000  # RTX 4090
    electricity_monthly = 50
    amortized_monthly = (gpu_purchase_cost / 36) + electricity_monthly  # 3 year amortization
    
    return {
        "monthly_requests": monthly_requests,
        "cloud_cost": monthly_cloud_cost,
        "local_rental_cost": monthly_local_cost,
        "local_owned_cost": amortized_monthly,
        "breakeven_requests": monthly_local_cost / cloud_cost_per_token / avg_tokens_per_request
    }


# Example
result = compare_costs(requests_per_day=10000, avg_tokens_per_request=500)
print(f"Cloud: ${result['cloud_cost']:.2f}/month")
print(f"Local (rental): ${result['local_rental_cost']:.2f}/month")
print(f"Local (owned): ${result['local_owned_cost']:.2f}/month")
```

---

## 🚨 Part 9: Budget Alerts

### Alert System

```python
class BudgetAlertSystem:
    """Monitor and alert on budget thresholds"""
    
    def __init__(self, daily_budget: float = 10.0, monthly_budget: float = 300.0):
        self.daily_budget = daily_budget
        self.monthly_budget = monthly_budget
        self.alerts_sent = []
    
    def check_and_alert(self, current_spend: float, period: str = "daily") -> Optional[dict]:
        """Check budget and send alert if threshold exceeded"""
        
        budget = self.daily_budget if period == "daily" else self.monthly_budget
        percentage = (current_spend / budget) * 100
        
        # Alert thresholds
        thresholds = [50, 75, 90, 100]
        
        for threshold in thresholds:
            if percentage >= threshold:
                alert_key = f"{period}_{threshold}"
                
                # Don't send duplicate alerts
                if alert_key not in self.alerts_sent:
                    self.alerts_sent.append(alert_key)
                    
                    return {
                        "level": self._get_alert_level(threshold),
                        "message": f"{period.capitalize()} budget at {percentage:.1f}% (${current_spend:.2f} / ${budget:.2f})",
                        "threshold": threshold,
                        "action_required": percentage >= 100
                    }
        
        return None
    
    def _get_alert_level(self, threshold: int) -> str:
        """Get alert level based on threshold"""
        if threshold >= 100:
            return "critical"
        elif threshold >= 90:
            return "warning"
        elif threshold >= 75:
            return "info"
        else:
            return "notice"
    
    def send_alert(self, alert: dict):
        """Send alert (email, Slack, etc.)"""
        
        # Log
        logger.warning(f"BUDGET ALERT [{alert['level']}]: {alert['message']}")
        
        # TODO: Send email, Slack notification, etc.
        # self.send_email(alert)
        # self.send_slack(alert)


# Global instance
budget_alerts = BudgetAlertSystem()
```

---

## 📈 Part 10: Cost Optimization Strategies

### Strategy 1: Cascade Approach

```python
async def cascade_llm_call(prompt: str, max_cost: float = 0.01) -> str:
    """Try cheap models first, upgrade if needed"""
    
    models = [
        ("gpt-3.5-turbo", 0.002),
        ("gpt-4-turbo", 0.01),
        ("gpt-4", 0.03)
    ]
    
    for model, cost_per_1k in models:
        if cost_per_1k > max_cost:
            continue
        
        try:
            response = await llm_client.chat(prompt, model=model)
            
            # Check quality
            if is_good_quality(response):
                return response
        
        except Exception as e:
            logger.warning(f"Model {model} failed: {e}")
            continue
    
    raise Exception("All models failed or too expensive")


def is_good_quality(response: str) -> bool:
    """Quick quality check"""
    return (
        len(response) > 10
        and not response.startswith("I don't know")
        and not response.startswith("Error")
    )
```

### Strategy 2: Prompt Iteration with Cost Limit

```python
async def optimize_with_budget(
    task: str,
    budget: float = 0.05,
    max_iterations: int = 3
) -> dict:
    """Iteratively improve response within budget"""
    
    spent = 0.0
    best_response = None
    best_quality = 0.0
    
    for i in range(max_iterations):
        if spent >= budget:
            break
        
        # Use cheaper model for iterations
        model = "gpt-3.5-turbo" if i < 2 else "gpt-4-turbo"
        
        # Generate response
        response = await llm_client.chat(task, model=model)
        cost = calculate_cost_for_response(response, model)
        spent += cost
        
        # Evaluate quality
        quality = evaluate_response_quality(response, task)
        
        if quality > best_quality:
            best_quality = quality
            best_response = response
        
        # Stop if good enough
        if quality > 0.9:
            break
    
    return {
        "response": best_response,
        "quality": best_quality,
        "cost": spent,
        "iterations": i + 1
    }
```

### Strategy 3: Selective Context Inclusion

```python
def optimize_context(context: str, question: str, max_tokens: int = 1000) -> str:
    """Include only relevant parts of context"""
    
    # Split context into chunks
    chunks = context.split("\n\n")
    
    # Score relevance of each chunk
    scored_chunks = []
    for chunk in chunks:
        relevance = calculate_relevance(chunk, question)
        scored_chunks.append((chunk, relevance))
    
    # Sort by relevance
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
    # Include chunks until token limit
    selected = []
    token_count = 0
    
    for chunk, score in scored_chunks:
        chunk_tokens = len(chunk.split()) * 1.3
        if token_count + chunk_tokens > max_tokens:
            break
        selected.append(chunk)
        token_count += chunk_tokens
    
    return "\n\n".join(selected)


def calculate_relevance(chunk: str, question: str) -> float:
    """Calculate relevance score (0-1)"""
    # Simple keyword matching (use embeddings for better results)
    question_words = set(question.lower().split())
    chunk_words = set(chunk.lower().split())
    overlap = len(question_words & chunk_words)
    return overlap / len(question_words) if question_words else 0
```

---

## 📊 Part 11: Best Practices Summary

### Do's ✅

1. **Monitor Everything**
   ```python
   # Track every API call
   usage_tracker.log_request(model, input_tokens, output_tokens, cost)
   ```

2. **Set Budgets**
   ```python
   # Daily and monthly limits
   if usage_tracker.check_budget(daily_budget=10.0)["over_budget"]:
       raise BudgetExceededException()
   ```

3. **Cache Aggressively**
   ```python
   # Check cache first
   cached = response_cache.get(prompt, model, temperature)
   if cached:
       return cached
   ```

4. **Use Right Model for Task**
   ```python
   # Simple tasks = cheap models
   model = "gpt-3.5-turbo" if task_complexity == "simple" else "gpt-4"
   ```

5. **Compress Prompts**
   ```python
   # Remove unnecessary words
   prompt = compress_prompt(original_prompt)
   ```

### Don'ts ❌

1. **Don't Use GPT-4 for Everything**
   - GPT-3.5 is 15x cheaper
   - Use GPT-4 only for complex tasks

2. **Don't Send Full Context Every Time**
   - Implement sliding window
   - Summarize old messages

3. **Don't Ignore Caching**
   - 30-50% requests can be cached
   - Huge cost savings

4. **Don't Forget Length Limits**
   ```python
   # Always specify max tokens
   response = llm_client.chat(prompt, max_tokens=150)
   ```

5. **Don't Process One-by-One**
   - Batch similar requests
   - Process in parallel when possible

---

## 💡 Real-World Cost Savings

### Case Study 1: Customer Support Bot

**Before Optimization:**
- Model: GPT-4
- Avg tokens per request: 2000
- Requests per day: 1000
- **Cost: $60/day = $1,800/month**

**After Optimization:**
- Model: GPT-3.5-turbo (90% of requests)
- Cache hit rate: 40%
- Avg tokens: 1200 (compressed prompts)
- Requests per day: 1000
- **Cost: $4/day = $120/month**

**Savings: 93% ($1,680/month)**

### Case Study 2: Content Generation

**Before:**
- Generated 500 blog summaries/day
- GPT-4, no caching
- **Cost: $45/day**

**After:**
- Semantic caching (35% hit rate)
- GPT-3.5 for first draft, GPT-4 for refinement
- Batch processing (10 at a time)
- **Cost: $8/day**

**Savings: 82% ($37/day)**

---

## 🎯 Quick Reference

### Cost Optimization Checklist

- [ ] Enable usage tracking
- [ ] Implement response caching
- [ ] Set budget alerts
- [ ] Use model router (right model for task)
- [ ] Compress prompts (remove filler)
- [ ] Limit response length
- [ ] Implement context management
- [ ] Batch similar requests
- [ ] Add rate limiting
- [ ] Consider local models for high-volume
- [ ] Monitor and optimize regularly

### Token Estimation

```python
def estimate_tokens(text: str) -> int:
    """Quick token estimation"""
    # 1 token ≈ 4 characters
    return len(text) // 4

# More accurate (requires tiktoken)
import tiktoken

def count_tokens(text: str, model: str = "gpt-3.5-turbo") -> int:
    encoding = tiktoken.encoding_for_model(model)
    return len(encoding.encode(text))
```

### Cost Calculation

```python
def quick_cost_estimate(prompt: str, expected_output: str, model: str) -> float:
    """Quick cost estimate"""
    
    pricing = {
        "gpt-3.5-turbo": 0.002,
        "gpt-4-turbo": 0.01,
        "gpt-4": 0.03
    }
    
    input_tokens = estimate_tokens(prompt)
    output_tokens = estimate_tokens(expected_output)
    total_tokens = input_tokens + output_tokens
    
    return (total_tokens / 1000) * pricing.get(model, 0.01)
```

---

## 🚀 Summary

You now know how to run cost-effective LLM applications! Key takeaways:

✅ **Understand costs** - Token-based pricing, provider differences  
✅ **Track everything** - Monitor usage, set budgets, get alerts  
✅ **Optimize prompts** - Compress, limit length, manage context  
✅ **Cache intelligently** - Exact and semantic caching  
✅ **Choose wisely** - Right model for each task  
✅ **Batch processing** - Process multiple requests efficiently  
✅ **Rate limiting** - Prevent abuse and runaway costs  
✅ **Consider local** - Ollama for high-volume, simple tasks  

**Typical savings: 70-90% with proper optimization!**

---

## 📖 Related Guides

- [[Prompt Engineering]] - Write efficient prompts
- [[Ollama Complete Guide]] - Run models locally
- [[Provider Comparison]] - Choose the right provider
- [[Custom Providers]] - Integrate local models

---

## 📚 Additional Resources

- **OpenAI Pricing**: https://openai.com/pricing
- **Anthropic Pricing**: https://www.anthropic.com/pricing
- **Token Counter**: https://platform.openai.com/tokenizer
- **Cost Calculator**: Build your own with the examples above

---

**Run your LLM applications efficiently and cost-effectively! 💰🚀**
