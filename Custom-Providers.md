# Custom Providers

Complete guide to implementing your own custom LLM providers and extending the AI abstraction layer.

---

## 🎯 What You'll Build

A custom provider implementation with:
- ✅ Support for any LLM API (Hugging Face, Cohere, local models, etc.)
- ✅ Full integration with existing abstraction layer
- ✅ Proper error handling and retries
- ✅ Cost tracking and usage metrics
- ✅ Streaming support
- ✅ Type safety and validation
- ✅ Testing framework

**Total Time:** 60-90 minutes  
**Difficulty:** Advanced  
**Prerequisites:** Understanding of [[Provider Comparison]] and Python async

---

## 📋 Table of Contents

1. [Understanding the Provider Architecture](#step-1-understanding-the-provider-architecture)
2. [Creating a Custom Provider](#step-2-creating-a-custom-provider)
3. [Implementing Core Methods](#step-3-implementing-core-methods)
4. [Adding Cost Tracking](#step-4-adding-cost-tracking)
5. [Streaming Support](#step-5-streaming-support)
6. [Error Handling](#step-6-error-handling)
7. [Testing Your Provider](#step-7-testing-your-provider)
8. [Real-World Examples](#step-8-real-world-examples)

---

## 📝 Step 1: Understanding the Provider Architecture

### The Base Provider Interface

All providers inherit from `BaseLLMProvider`:

```python
from abc import ABC, abstractmethod
from typing import List, Optional, AsyncIterator

class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers"""
    
    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return provider name"""
        pass
    
    @property
    @abstractmethod
    def default_model(self) -> str:
        """Return default model name"""
        pass
    
    @abstractmethod
    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """Generate completion"""
        pass
    
    @abstractmethod
    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """Multi-turn chat"""
        pass
    
    @abstractmethod
    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """Stream completion tokens"""
        pass
    
    @abstractmethod
    def calculate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        model: str
    ) -> float:
        """Calculate cost in USD"""
        pass
```

### Key Concepts

1. **Async by Default** - All methods are async for non-blocking I/O
2. **Standardized Response** - Return `LLMResponse` with usage metrics
3. **Cost Tracking** - Implement `calculate_cost()` for transparency
4. **Streaming** - Support real-time token streaming
5. **Type Safety** - Use type hints for IDE support

---

## 📝 Step 2: Creating a Custom Provider

Let's create a **Hugging Face Inference API** provider as an example.

### Add Configuration

**File:** `app/core/ai_config.py`

```python
class AISettings(BaseSettings):
    # ... existing settings ...
    
    # Hugging Face Configuration
    huggingface_api_key: Optional[str] = None
    huggingface_model: str = "meta-llama/Llama-2-7b-chat-hf"
    huggingface_endpoint: str = "https://api-inference.huggingface.co/models"
```

### Create Provider File

**File:** `app/services/ai/llm/providers/huggingface_provider.py`

```python
"""
Hugging Face Inference API Provider
"""
import time
import logging
from typing import AsyncIterator, List, Optional
import httpx

from app.core.ai_config import AISettings
from .base import BaseLLMProvider, LLMMessage, LLMResponse, LLMUsageMetrics

logger = logging.getLogger(__name__)


class HuggingFaceProvider(BaseLLMProvider):
    """
    Hugging Face Inference API Provider
    
    Supports:
    - Llama 2
    - Mistral
    - Falcon
    - And 100,000+ other models
    
    Pricing: FREE for rate-limited inference, or pay for dedicated endpoints
    """
    
    # Pricing for dedicated endpoints (per hour)
    PRICING = {
        "small": 0.06,   # CPU
        "medium": 0.20,  # GPU small
        "large": 1.30,   # GPU large
    }
    
    def __init__(self, settings: AISettings):
        super().__init__(settings)
        
        if not settings.huggingface_api_key:
            raise ValueError(
                "HUGGINGFACE_API_KEY not found. "
                "Get one at: https://huggingface.co/settings/tokens"
            )
        
        self.api_key = settings.huggingface_api_key
        self.base_url = settings.huggingface_endpoint
        self.model = settings.huggingface_model
        
        # Create HTTP client with auth
        self.client = httpx.AsyncClient(
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            },
            timeout=120.0
        )
        
        logger.info(f"HuggingFace provider initialized: {self.model}")
    
    @property
    def provider_name(self) -> str:
        return "huggingface"
    
    @property
    def default_model(self) -> str:
        return self.model
    
    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Generate completion using Hugging Face Inference API
        
        Example:
            provider = HuggingFaceProvider(settings)
            response = await provider.generate(
                "Explain quantum computing",
                temperature=0.7,
                max_tokens=200
            )
            print(response.content)
        """
        start_time = time.time()
        model = model or self.default_model
        temperature = temperature or 0.7
        max_tokens = max_tokens or 500
        
        # Build full prompt with system prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt} [/INST]"
        
        # Build request payload
        payload = {
            "inputs": full_prompt,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": max_tokens,
                "return_full_text": False,
                "do_sample": True,
            }
        }
        
        # Add any extra parameters
        payload["parameters"].update(kwargs)
        
        try:
            # Call Hugging Face API
            url = f"{self.base_url}/{model}"
            response = await self.client.post(url, json=payload)
            response.raise_for_status()
            data = response.json()
            
            # Extract generated text
            if isinstance(data, list) and len(data) > 0:
                content = data[0].get("generated_text", "")
            else:
                content = data.get("generated_text", "")
            
            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            
            # Estimate tokens (HF doesn't return exact counts)
            prompt_tokens = self._estimate_tokens(full_prompt)
            completion_tokens = self._estimate_tokens(content)
            total_tokens = prompt_tokens + completion_tokens
            
            # Calculate cost (free for rate-limited, estimate for dedicated)
            cost = self.calculate_cost(prompt_tokens, completion_tokens, model)
            
            usage = LLMUsageMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                cost_usd=cost,
                latency_ms=latency_ms,
                model=model,
                provider=self.provider_name
            )
            
            self._track_usage(usage)
            
            return LLMResponse(
                content=content,
                model=model,
                provider=self.provider_name,
                usage=usage,
                metadata=data if isinstance(data, dict) else {}
            )
        
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 503:
                raise RuntimeError(
                    "Model is loading. This can take a few minutes for first request."
                )
            logger.error(f"HuggingFace HTTP error: {e}")
            raise RuntimeError(f"HuggingFace request failed: {e.response.text}")
        
        except Exception as e:
            logger.error(f"HuggingFace error: {e}")
            raise RuntimeError(f"HuggingFace request failed: {str(e)}")
    
    async def chat(
        self,
        messages: List[LLMMessage],
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        """
        Multi-turn chat using Llama 2 chat format
        """
        # Convert messages to Llama 2 format
        formatted_prompt = self._format_chat_messages(messages)
        
        # Use generate with formatted prompt
        return await self.generate(
            formatted_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )
    
    async def stream(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> AsyncIterator[str]:
        """
        Stream tokens from Hugging Face (if supported)
        
        Note: Streaming support varies by model
        """
        model = model or self.default_model
        temperature = temperature or 0.7
        max_tokens = max_tokens or 500
        
        # Build prompt
        full_prompt = prompt
        if system_prompt:
            full_prompt = f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt} [/INST]"
        
        payload = {
            "inputs": full_prompt,
            "parameters": {
                "temperature": temperature,
                "max_new_tokens": max_tokens,
                "return_full_text": False,
                "do_sample": True,
            },
            "stream": True
        }
        
        try:
            url = f"{self.base_url}/{model}"
            
            async with self.client.stream("POST", url, json=payload) as response:
                response.raise_for_status()
                
                async for line in response.aiter_lines():
                    if line.strip():
                        # Parse SSE format
                        if line.startswith("data:"):
                            import json
                            data = json.loads(line[5:])
                            if "token" in data:
                                yield data["token"]["text"]
        
        except Exception as e:
            logger.error(f"HuggingFace stream error: {e}")
            raise RuntimeError(f"Streaming failed: {str(e)}")
    
    def calculate_cost(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        model: str
    ) -> float:
        """
        Calculate cost for Hugging Face
        
        Free tier: $0.00
        Dedicated endpoints: Charged per hour, not per token
        """
        # For free inference API
        return 0.0
        
        # For dedicated endpoints, would calculate based on hours used
        # This is simplified - actual billing is more complex
    
    def _estimate_tokens(self, text: str) -> int:
        """Estimate token count (1 token ≈ 4 characters)"""
        return len(text) // 4
    
    def _format_chat_messages(self, messages: List[LLMMessage]) -> str:
        """
        Format messages in Llama 2 chat format
        
        Format:
        <s>[INST] <<SYS>>
        {system_message}
        <</SYS>>
        
        {user_message_1} [/INST] {model_reply_1} </s><s>[INST] {user_message_2} [/INST]
        """
        formatted = ""
        system_msg = ""
        
        for msg in messages:
            if msg.role == "system":
                system_msg = msg.content
            elif msg.role == "user":
                if not formatted and system_msg:
                    formatted += f"<s>[INST] <<SYS>>\n{system_msg}\n<</SYS>>\n\n{msg.content} [/INST]"
                else:
                    if formatted:
                        formatted += f" </s><s>[INST] {msg.content} [/INST]"
                    else:
                        formatted += f"<s>[INST] {msg.content} [/INST]"
            elif msg.role == "assistant":
                formatted += f" {msg.content}"
        
        return formatted
    
    async def __aenter__(self):
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.client.aclose()
```

---

## 📝 Step 3: Implementing Core Methods

### Key Method: `generate()`

This is the most important method. Key implementation points:

1. **Timing** - Track latency for monitoring
2. **Error Handling** - Gracefully handle API failures
3. **Token Estimation** - Estimate if API doesn't provide counts
4. **Cost Calculation** - Track usage costs
5. **Metadata** - Store extra info for debugging

```python
async def generate(self, prompt: str, **kwargs) -> LLMResponse:
    start_time = time.time()
    
    try:
        # 1. Call your API
        response = await self._call_api(prompt, **kwargs)
        
        # 2. Extract content
        content = self._extract_content(response)
        
        # 3. Calculate metrics
        latency_ms = (time.time() - start_time) * 1000
        prompt_tokens, completion_tokens = self._count_tokens(prompt, content)
        cost = self.calculate_cost(prompt_tokens, completion_tokens, model)
        
        # 4. Build usage metrics
        usage = LLMUsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            model=model,
            provider=self.provider_name
        )
        
        # 5. Track usage
        self._track_usage(usage)
        
        # 6. Return response
        return LLMResponse(
            content=content,
            model=model,
            provider=self.provider_name,
            usage=usage
        )
    
    except Exception as e:
        logger.error(f"Error in {self.provider_name}: {e}")
        raise
```

### Key Method: `chat()`

Convert chat messages to your provider's format:

```python
async def chat(
    self,
    messages: List[LLMMessage],
    **kwargs
) -> LLMResponse:
    # Option 1: If your API supports native chat format
    formatted_messages = [msg.to_dict() for msg in messages]
    response = await self._call_chat_api(formatted_messages, **kwargs)
    
    # Option 2: If you need to convert to single prompt
    prompt = self._format_messages_to_prompt(messages)
    return await self.generate(prompt, **kwargs)
```

---

## 📝 Step 4: Adding Cost Tracking

### Implement `calculate_cost()`

```python
def calculate_cost(
    self,
    prompt_tokens: int,
    completion_tokens: int,
    model: str
) -> float:
    """
    Calculate cost based on your provider's pricing
    
    Returns cost in USD
    """
    # Define pricing per 1M tokens
    PRICING = {
        "model-small": {
            "input": 0.50,   # $0.50 per 1M input tokens
            "output": 1.50   # $1.50 per 1M output tokens
        },
        "model-large": {
            "input": 2.00,
            "output": 6.00
        }
    }
    
    # Get pricing for model (with fallback)
    pricing = PRICING.get(model, PRICING["model-small"])
    
    # Calculate cost
    input_cost = (prompt_tokens / 1_000_000) * pricing["input"]
    output_cost = (completion_tokens / 1_000_000) * pricing["output"]
    
    return input_cost + output_cost
```

### Token Estimation

If your API doesn't return token counts:

```python
def _estimate_tokens(self, text: str) -> int:
    """
    Estimate token count
    
    Methods:
    1. Simple: 1 token ≈ 4 characters (rough)
    2. Word-based: 1 token ≈ 0.75 words (better)
    3. Accurate: Use tiktoken library (best)
    """
    # Method 1: Simple
    return len(text) // 4
    
    # Method 2: Word-based
    # return int(len(text.split()) * 0.75)
    
    # Method 3: Accurate (requires tiktoken)
    # import tiktoken
    # encoding = tiktoken.get_encoding("cl100k_base")
    # return len(encoding.encode(text))
```

---

## 📝 Step 5: Streaming Support

### Implement `stream()` Method

```python
async def stream(
    self,
    prompt: str,
    **kwargs
) -> AsyncIterator[str]:
    """
    Stream tokens as they arrive
    
    Yields individual tokens or chunks
    """
    # Build request with stream=True
    payload = self._build_payload(prompt, **kwargs)
    payload["stream"] = True
    
    try:
        # Use httpx streaming
        async with self.client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            
            # Iterate over response lines
            async for line in response.aiter_lines():
                if not line.strip():
                    continue
                
                # Parse Server-Sent Events (SSE) format
                if line.startswith("data: "):
                    data_str = line[6:]
                    
                    # Check for stream end
                    if data_str == "[DONE]":
                        break
                    
                    # Parse JSON
                    import json
                    data = json.loads(data_str)
                    
                    # Extract token (format varies by provider)
                    token = data.get("token", {}).get("text", "")
                    if token:
                        yield token
    
    except Exception as e:
        logger.error(f"Streaming error: {e}")
        raise RuntimeError(f"Stream failed: {str(e)}")
```

### Alternative: Convert Non-Streaming to Streaming

```python
async def stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
    """Simulate streaming by chunking response"""
    response = await self.generate(prompt, **kwargs)
    
    # Yield word by word
    words = response.content.split()
    for word in words:
        yield word + " "
        await asyncio.sleep(0.05)  # Simulate typing delay
```

---

## 📝 Step 6: Error Handling

### Implement Retries with Tenacity

```python
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type
)
import httpx

class CustomProvider(BaseLLMProvider):
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        reraise=True
    )
    async def _call_api(self, prompt: str, **kwargs):
        """API call with automatic retry on failure"""
        response = await self.client.post(url, json=payload)
        response.raise_for_status()
        return response.json()
```

### Handle Specific Errors

```python
async def generate(self, prompt: str, **kwargs) -> LLMResponse:
    try:
        return await self._generate_internal(prompt, **kwargs)
    
    except httpx.HTTPStatusError as e:
        status = e.response.status_code
        
        if status == 429:
            raise RuntimeError("Rate limit exceeded. Please try again later.")
        elif status == 401:
            raise RuntimeError("Invalid API key. Check your credentials.")
        elif status == 503:
            raise RuntimeError("Service temporarily unavailable. Model may be loading.")
        else:
            raise RuntimeError(f"API error {status}: {e.response.text}")
    
    except httpx.TimeoutException:
        raise RuntimeError("Request timed out. Try reducing max_tokens.")
    
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise RuntimeError(f"Provider error: {str(e)}")
```

---

## 📝 Step 7: Testing Your Provider

### Unit Tests

**File:** `tests/test_custom_provider.py`

```python
import pytest
from app.services.ai.llm.providers.huggingface_provider import HuggingFaceProvider
from app.services.ai.llm.providers.base import LLMMessage
from app.core.ai_config import AISettings

@pytest.fixture
def provider():
    settings = AISettings(
        huggingface_api_key="hf_test_key",
        huggingface_model="test-model"
    )
    return HuggingFaceProvider(settings)

@pytest.mark.asyncio
async def test_generate(provider):
    """Test basic generation"""
    response = await provider.generate("Hello, world!")
    
    assert response.content
    assert response.provider == "huggingface"
    assert response.usage.total_tokens > 0
    assert response.usage.cost_usd >= 0

@pytest.mark.asyncio
async def test_chat(provider):
    """Test chat functionality"""
    messages = [
        LLMMessage(role="user", content="What is AI?"),
    ]
    
    response = await provider.chat(messages)
    
    assert response.content
    assert "AI" in response.content or "artificial" in response.content.lower()

@pytest.mark.asyncio
async def test_stream(provider):
    """Test streaming"""
    tokens = []
    
    async for token in provider.stream("Count to 5"):
        tokens.append(token)
    
    assert len(tokens) > 0

def test_cost_calculation(provider):
    """Test cost calculation"""
    cost = provider.calculate_cost(
        prompt_tokens=1000,
        completion_tokens=500,
        model="test-model"
    )
    
    assert cost >= 0
    assert isinstance(cost, float)

def test_token_estimation(provider):
    """Test token estimation"""
    text = "Hello, world!"
    tokens = provider._estimate_tokens(text)
    
    assert tokens > 0
    assert isinstance(tokens, int)
```

### Integration Tests

```python
@pytest.mark.integration
@pytest.mark.asyncio
async def test_real_api_call():
    """Test with real API (requires API key)"""
    import os
    
    if not os.getenv("HUGGINGFACE_API_KEY"):
        pytest.skip("No API key available")
    
    settings = AISettings()
    provider = HuggingFaceProvider(settings)
    
    response = await provider.generate(
        "What is 2+2?",
        max_tokens=50
    )
    
    assert response.content
    assert response.usage.latency_ms > 0
```

### Manual Testing

```python
# test_provider_manual.py
import asyncio
from app.services.ai.llm.providers.huggingface_provider import HuggingFaceProvider
from app.core.ai_config import ai_settings

async def main():
    provider = HuggingFaceProvider(ai_settings)
    
    print("Testing generation...")
    response = await provider.generate(
        "Explain Python in one sentence",
        temperature=0.7,
        max_tokens=100
    )
    
    print(f"Response: {response.content}")
    print(f"Tokens: {response.usage.total_tokens}")
    print(f"Cost: ${response.usage.cost_usd:.4f}")
    print(f"Latency: {response.usage.latency_ms:.0f}ms")

if __name__ == "__main__":
    asyncio.run(main())
```

---

## 📝 Step 8: Real-World Examples

### Example 1: Cohere Provider

```python
"""Cohere AI Provider"""
import cohere
from cohere.error import CohereAPIError

class CohereProvider(BaseLLMProvider):
    
    PRICING = {
        "command": {"input": 1.00, "output": 2.00},
        "command-light": {"input": 0.30, "output": 0.60},
    }
    
    def __init__(self, settings: AISettings):
        super().__init__(settings)
        self.client = cohere.AsyncClient(settings.cohere_api_key)
        self.model = settings.cohere_model
    
    @property
    def provider_name(self) -> str:
        return "cohere"
    
    @property
    def default_model(self) -> str:
        return self.model
    
    async def generate(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()
        model = model or self.default_model
        
        try:
            response = await self.client.generate(
                prompt=prompt,
                model=model,
                temperature=temperature or 0.7,
                max_tokens=max_tokens or 500
            )
            
            content = response.generations[0].text
            latency_ms = (time.time() - start_time) * 1000
            
            # Cohere provides token counts
            prompt_tokens = response.meta.get("billed_units", {}).get("input_tokens", 0)
            completion_tokens = response.meta.get("billed_units", {}).get("output_tokens", 0)
            
            cost = self.calculate_cost(prompt_tokens, completion_tokens, model)
            
            usage = LLMUsageMetrics(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                cost_usd=cost,
                latency_ms=latency_ms,
                model=model,
                provider=self.provider_name
            )
            
            return LLMResponse(
                content=content,
                model=model,
                provider=self.provider_name,
                usage=usage
            )
        
        except CohereAPIError as e:
            raise RuntimeError(f"Cohere API error: {str(e)}")
    
    async def chat(self, messages: List[LLMMessage], **kwargs) -> LLMResponse:
        # Convert to Cohere chat format
        chat_history = []
        current_message = ""
        
        for msg in messages:
            if msg.role == "user":
                current_message = msg.content
            elif msg.role == "assistant":
                chat_history.append({
                    "user_name": "User",
                    "text": current_message
                })
                chat_history.append({
                    "user_name": "Chatbot",
                    "text": msg.content
                })
        
        response = await self.client.chat(
            message=current_message,
            chat_history=chat_history,
            **kwargs
        )
        
        # Convert to standard format
        return LLMResponse(
            content=response.text,
            model=response.model,
            provider=self.provider_name,
            usage=self._extract_usage(response)
        )
```

### Example 2: Local Model with Transformers

```python
"""Local transformer model provider"""
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class LocalTransformerProvider(BaseLLMProvider):
    
    def __init__(self, settings: AISettings):
        super().__init__(settings)
        
        model_name = settings.local_model_name
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loaded {model_name} on {self.device}")
    
    @property
    def provider_name(self) -> str:
        return "local-transformer"
    
    @property
    def default_model(self) -> str:
        return "local"
    
    async def generate(
        self,
        prompt: str,
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        **kwargs
    ) -> LLMResponse:
        start_time = time.time()
        
        # Tokenize input
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens or 500,
                temperature=temperature or 0.7,
                do_sample=True,
                **kwargs
            )
        
        # Decode output
        generated_text = self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Count tokens
        prompt_tokens = len(inputs.input_ids[0])
        completion_tokens = len(outputs[0]) - prompt_tokens
        
        usage = LLMUsageMetrics(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            cost_usd=0.0,  # Local models are free
            latency_ms=latency_ms,
            model="local",
            provider=self.provider_name
        )
        
        self._track_usage(usage)
        
        return LLMResponse(
            content=generated_text,
            model="local",
            provider=self.provider_name,
            usage=usage
        )
    
    async def stream(self, prompt: str, **kwargs) -> AsyncIterator[str]:
        """Streaming not implemented for local model"""
        response = await self.generate(prompt, **kwargs)
        # Simulate streaming by yielding words
        for word in response.content.split():
            yield word + " "
    
    def calculate_cost(self, prompt_tokens: int, completion_tokens: int, model: str) -> float:
        """Local models are free"""
        return 0.0
```

---

## 📝 Step 9: Register Your Provider

### Update Factory

**File:** `app/services/ai/factory.py`

```python
from app.core.ai_config import LLMProvider

# Add to enum
class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    HUGGINGFACE = "huggingface"  # ← Add this

# Update factory
def create_llm_client(self, provider: Optional[LLMProvider] = None):
    provider = provider or self.settings.default_llm_provider
    
    if provider == LLMProvider.HUGGINGFACE:
        from .llm.providers.huggingface_provider import HuggingFaceProvider
        client = HuggingFaceProvider(self.settings)
    # ... existing providers
    
    return client
```

---

## 🎯 Summary

You've learned how to:

✅ **Understand** the provider architecture  
✅ **Implement** all required abstract methods  
✅ **Add** cost tracking and metrics  
✅ **Support** streaming responses  
✅ **Handle** errors gracefully  
✅ **Test** your provider thoroughly  
✅ **Register** with the factory  

**Now you can integrate ANY LLM API!**

---

## 📚 Common Provider Templates

### REST API Provider Template
- Hugging Face Inference API ✅ (shown above)
- Cohere ✅ (shown above)
- Replicate
- AI21 Labs
- Goose AI

### Local Model Template
- Transformers ✅ (shown above)
- llama.cpp
- GGUF models
- ONNX models

### Enterprise API Template
- Azure OpenAI
- AWS Bedrock
- Google Vertex AI
- IBM Watson

---

## 🔗 Related Guides

- [[Provider Comparison]] - Compare existing providers
- [[Ollama Complete Guide]] - Local LLM setup
- [[Building a Chatbot]] - Use your custom provider

---

**You can now integrate ANY LLM provider!** 🚀