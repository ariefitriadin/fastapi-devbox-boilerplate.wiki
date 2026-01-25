# Building a Chatbot

Step-by-step tutorial to build a multi-turn conversational chatbot with FastAPI and AI.

---

## 🎯 What You'll Build

A production-ready chatbot with:
- ✅ Multi-turn conversations with context
- ✅ Conversation history storage
- ✅ Streaming responses for real-time UX
- ✅ Cost tracking per conversation
- ✅ Multiple personality modes
- ✅ REST API endpoints

**Total Time:** 30-45 minutes  
**Difficulty:** Intermediate  
**Cost:** $0.00 with Ollama

---

## 📋 Prerequisites

Before starting, ensure you have:
- ✅ FastAPI AI Boilerplate installed
- ✅ Ollama running with a model (e.g., `llama3.1:8b`)
- ✅ Basic understanding of Python and async/await
- ✅ Familiarity with FastAPI

See [[Installation Guide]] if you haven't set up yet.

---

## 🏗️ Architecture Overview

```
User Request
    ↓
FastAPI Endpoint (/chat)
    ↓
Chat Service (manages context)
    ↓
LLM Provider (Ollama/OpenAI)
    ↓
Database (stores history)
    ↓
Response (with context)
```

---

## 📝 Step 1: Create Database Models

Create a model to store conversation history.

**File:** `app/models/conversation.py`

```python
from datetime import datetime
from sqlalchemy import Column, Integer, String, Text, DateTime, Float, ForeignKey
from sqlalchemy.orm import relationship
from app.core.database import Base


class Conversation(Base):
    """Conversation session"""
    __tablename__ = "conversations"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True)  # For multi-user support
    title = Column(String, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    total_cost = Column(Float, default=0.0)
    total_tokens = Column(Integer, default=0)
    
    # Relationship to messages
    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    """Individual chat message"""
    __tablename__ = "messages"
    
    id = Column(Integer, primary_key=True, index=True)
    conversation_id = Column(Integer, ForeignKey("conversations.id"))
    role = Column(String)  # system, user, assistant
    content = Column(Text)
    tokens = Column(Integer, nullable=True)
    cost = Column(Float, default=0.0)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship
    conversation = relationship("Conversation", back_populates="messages")
```

**Create migration:**

```bash
# Generate migration
poetry run alembic revision --autogenerate -m "Add conversation models"

# Apply migration
poetry run alembic upgrade head
```

---

## 📝 Step 2: Create Pydantic Schemas

**File:** `app/schemas/chat.py`

```python
from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class MessageBase(BaseModel):
    role: str = Field(..., description="Message role: system, user, or assistant")
    content: str = Field(..., description="Message content")


class MessageCreate(MessageBase):
    pass


class MessageResponse(MessageBase):
    id: int
    conversation_id: int
    tokens: Optional[int]
    cost: float
    created_at: datetime
    
    class Config:
        from_attributes = True


class ConversationCreate(BaseModel):
    title: Optional[str] = Field(None, description="Conversation title")
    user_id: str = Field(..., description="User identifier")
    system_prompt: Optional[str] = Field(
        "You are a helpful AI assistant",
        description="System prompt to guide behavior"
    )


class ConversationResponse(BaseModel):
    id: int
    user_id: str
    title: Optional[str]
    created_at: datetime
    updated_at: datetime
    total_cost: float
    total_tokens: int
    messages: List[MessageResponse]
    
    class Config:
        from_attributes = True


class ChatRequest(BaseModel):
    conversation_id: Optional[int] = Field(
        None,
        description="Existing conversation ID (omit to start new)"
    )
    user_id: str = Field(..., description="User identifier")
    message: str = Field(..., min_length=1, description="User message")
    provider: Optional[str] = Field(None, description="Override LLM provider")
    temperature: Optional[float] = Field(0.7, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(500, gt=0, le=4000)


class ChatResponse(BaseModel):
    conversation_id: int
    message: MessageResponse
    total_cost: float
    total_tokens: int
```

---

## 📝 Step 3: Create Chat Service

**File:** `app/services/chat_service.py`

```python
from typing import List, Optional
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.models.conversation import Conversation, Message
from app.services.ai import get_ai_factory
from app.services.ai.llm.providers import LLMMessage
from app.core.ai_config import LLMProvider


class ChatService:
    """Service for managing chatbot conversations"""
    
    def __init__(self, db: AsyncSession):
        self.db = db
        self.ai_factory = get_ai_factory()
    
    async def create_conversation(
        self,
        user_id: str,
        title: Optional[str] = None,
        system_prompt: Optional[str] = None
    ) -> Conversation:
        """Create a new conversation"""
        conversation = Conversation(
            user_id=user_id,
            title=title or "New Conversation"
        )
        
        self.db.add(conversation)
        await self.db.flush()
        
        # Add system message if provided
        if system_prompt:
            system_msg = Message(
                conversation_id=conversation.id,
                role="system",
                content=system_prompt,
                tokens=0,
                cost=0.0
            )
            self.db.add(system_msg)
        
        await self.db.commit()
        await self.db.refresh(conversation)
        
        return conversation
    
    async def get_conversation(
        self,
        conversation_id: int,
        user_id: str
    ) -> Optional[Conversation]:
        """Get conversation with messages"""
        query = select(Conversation).where(
            Conversation.id == conversation_id,
            Conversation.user_id == user_id
        ).options(selectinload(Conversation.messages))
        
        result = await self.db.execute(query)
        return result.scalar_one_or_none()
    
    async def get_user_conversations(
        self,
        user_id: str,
        limit: int = 20
    ) -> List[Conversation]:
        """Get all conversations for a user"""
        query = select(Conversation).where(
            Conversation.user_id == user_id
        ).order_by(Conversation.updated_at.desc()).limit(limit)
        
        result = await self.db.execute(query)
        return result.scalars().all()
    
    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        tokens: int = 0,
        cost: float = 0.0
    ) -> Message:
        """Add a message to conversation"""
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            tokens=tokens,
            cost=cost
        )
        
        self.db.add(message)
        await self.db.commit()
        await self.db.refresh(message)
        
        return message
    
    async def chat(
        self,
        conversation_id: Optional[int],
        user_id: str,
        user_message: str,
        provider: Optional[LLMProvider] = None,
        temperature: float = 0.7,
        max_tokens: int = 500
    ) -> tuple[Conversation, Message]:
        """
        Send a message and get AI response
        
        Returns: (conversation, assistant_message)
        """
        # Get or create conversation
        if conversation_id:
            conversation = await self.get_conversation(conversation_id, user_id)
            if not conversation:
                raise ValueError("Conversation not found")
        else:
            conversation = await self.create_conversation(user_id)
        
        # Add user message
        user_msg = await self.add_message(
            conversation_id=conversation.id,
            role="user",
            content=user_message
        )
        
        # Build message history for context
        messages = [
            LLMMessage(role=msg.role, content=msg.content)
            for msg in conversation.messages
            if msg.role in ["system", "user", "assistant"]
        ]
        
        # Get LLM response
        llm = self.ai_factory.create_llm_client(provider=provider)
        response = await llm.chat(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        
        # Add assistant message
        assistant_msg = await self.add_message(
            conversation_id=conversation.id,
            role="assistant",
            content=response.content,
            tokens=response.usage.total_tokens,
            cost=response.usage.cost_usd
        )
        
        # Update conversation totals
        conversation.total_cost += response.usage.cost_usd
        conversation.total_tokens += response.usage.total_tokens
        await self.db.commit()
        
        return conversation, assistant_msg
    
    async def delete_conversation(
        self,
        conversation_id: int,
        user_id: str
    ) -> bool:
        """Delete a conversation"""
        conversation = await self.get_conversation(conversation_id, user_id)
        if not conversation:
            return False
        
        await self.db.delete(conversation)
        await self.db.commit()
        return True
```

---

## 📝 Step 4: Create API Endpoints

**File:** `app/api/v1/endpoints/chat.py`

```python
from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.database import get_db
from app.schemas.chat import (
    ChatRequest,
    ChatResponse,
    ConversationCreate,
    ConversationResponse,
    MessageResponse
)
from app.services.chat_service import ChatService
from app.core.ai_config import LLMProvider

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("/", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Send a message and get AI response
    
    **Start new conversation:**
    ```json
    {
        "user_id": "user123",
        "message": "Hello! Who are you?"
    }
    ```
    
    **Continue existing conversation:**
    ```json
    {
        "conversation_id": 1,
        "user_id": "user123",
        "message": "Tell me more"
    }
    ```
    """
    service = ChatService(db)
    
    # Parse provider if specified
    provider = None
    if request.provider:
        try:
            provider = LLMProvider(request.provider)
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid provider: {request.provider}"
            )
    
    try:
        conversation, assistant_msg = await service.chat(
            conversation_id=request.conversation_id,
            user_id=request.user_id,
            user_message=request.message,
            provider=provider,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        
        return ChatResponse(
            conversation_id=conversation.id,
            message=MessageResponse.from_orm(assistant_msg),
            total_cost=conversation.total_cost,
            total_tokens=conversation.total_tokens
        )
    
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(e)
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat error: {str(e)}"
        )


@router.post("/conversations", response_model=ConversationResponse)
async def create_conversation(
    request: ConversationCreate,
    db: AsyncSession = Depends(get_db)
):
    """Create a new conversation with custom settings"""
    service = ChatService(db)
    
    conversation = await service.create_conversation(
        user_id=request.user_id,
        title=request.title,
        system_prompt=request.system_prompt
    )
    
    return ConversationResponse.from_orm(conversation)


@router.get("/conversations/{conversation_id}", response_model=ConversationResponse)
async def get_conversation(
    conversation_id: int,
    user_id: str,
    db: AsyncSession = Depends(get_db)
):
    """Get conversation history"""
    service = ChatService(db)
    
    conversation = await service.get_conversation(conversation_id, user_id)
    if not conversation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found"
        )
    
    return ConversationResponse.from_orm(conversation)


@router.get("/conversations", response_model=List[ConversationResponse])
async def list_conversations(
    user_id: str,
    limit: int = 20,
    db: AsyncSession = Depends(get_db)
):
    """List all conversations for a user"""
    service = ChatService(db)
    conversations = await service.get_user_conversations(user_id, limit)
    return [ConversationResponse.from_orm(c) for c in conversations]


@router.delete("/conversations/{conversation_id}")
async def delete_conversation(
    conversation_id: int,
    user_id: str,
    db: AsyncSession = Depends(get_db)
):
    """Delete a conversation"""
    service = ChatService(db)
    
    deleted = await service.delete_conversation(conversation_id, user_id)
    if not deleted:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found"
        )
    
    return {"message": "Conversation deleted"}
```

**Register the router in `app/main.py`:**

```python
from app.api.v1.endpoints import chat

app.include_router(chat.router, prefix="/api/v1")
```

---

## 🧪 Step 5: Test Your Chatbot

### Start the Server

```bash
poetry run uvicorn app.main:app --reload --port 8000
```

### Test via cURL

**Start a new conversation:**

```bash
curl -X POST "http://localhost:8000/api/v1/chat/" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "message": "Hello! What can you help me with?",
    "temperature": 0.7,
    "max_tokens": 200
  }'
```

**Response:**
```json
{
  "conversation_id": 1,
  "message": {
    "id": 2,
    "conversation_id": 1,
    "role": "assistant",
    "content": "Hello! I'm an AI assistant...",
    "tokens": 45,
    "cost": 0.0,
    "created_at": "2024-01-20T10:30:00"
  },
  "total_cost": 0.0,
  "total_tokens": 45
}
```

**Continue the conversation:**

```bash
curl -X POST "http://localhost:8000/api/v1/chat/" \
  -H "Content-Type: application/json" \
  -d '{
    "conversation_id": 1,
    "user_id": "user123",
    "message": "Can you explain Python decorators?"
  }'
```

**Get conversation history:**

```bash
curl "http://localhost:8000/api/v1/chat/conversations/1?user_id=user123"
```

### Test via Swagger UI

1. Open http://localhost:8000/docs
2. Find `POST /api/v1/chat/`
3. Click "Try it out"
4. Enter request body and execute

---

## 🎨 Step 6: Add Personality Modes

Create different chatbot personalities.

**File:** `app/services/chat_personalities.py`

```python
PERSONALITIES = {
    "helpful": {
        "name": "Helpful Assistant",
        "system_prompt": "You are a helpful, friendly AI assistant. Provide clear and concise answers."
    },
    "teacher": {
        "name": "Patient Teacher",
        "system_prompt": "You are a patient teacher. Explain concepts clearly with examples and analogies. Ask if the student understands."
    },
    "coder": {
        "name": "Code Expert",
        "system_prompt": "You are an expert programmer. Provide code examples, best practices, and explain technical concepts clearly."
    },
    "creative": {
        "name": "Creative Writer",
        "system_prompt": "You are a creative writer. Use vivid language, metaphors, and storytelling to explain concepts."
    },
    "professional": {
        "name": "Professional Consultant",
        "system_prompt": "You are a professional business consultant. Provide structured, analytical responses with actionable insights."
    }
}


def get_personality(name: str) -> dict:
    """Get personality configuration"""
    return PERSONALITIES.get(name, PERSONALITIES["helpful"])
```

**Update schema:**

```python
class ChatRequest(BaseModel):
    # ... existing fields ...
    personality: Optional[str] = Field("helpful", description="Chatbot personality")
```

**Use in endpoint:**

```python
from app.services.chat_personalities import get_personality

# In send_message endpoint:
personality = get_personality(request.personality)

conversation, assistant_msg = await service.chat(
    # ... existing params ...
    system_prompt=personality["system_prompt"]
)
```

---

## 🚀 Step 7: Add Streaming Support

For real-time streaming responses.

**File:** `app/api/v1/endpoints/chat.py` (add this endpoint)

```python
from fastapi.responses import StreamingResponse
import json

@router.post("/stream")
async def stream_chat(
    request: ChatRequest,
    db: AsyncSession = Depends(get_db)
):
    """
    Stream chat response in real-time
    
    Use Server-Sent Events (SSE) format
    """
    service = ChatService(db)
    
    async def generate():
        # Get or create conversation
        if request.conversation_id:
            conversation = await service.get_conversation(
                request.conversation_id,
                request.user_id
            )
        else:
            conversation = await service.create_conversation(request.user_id)
        
        # Add user message
        await service.add_message(
            conversation_id=conversation.id,
            role="user",
            content=request.message
        )
        
        # Build message history
        from app.services.ai.llm.providers import LLMMessage
        messages = [
            LLMMessage(role=msg.role, content=msg.content)
            for msg in conversation.messages
        ]
        
        # Stream LLM response
        llm = service.ai_factory.create_llm_client()
        full_response = ""
        
        async for token in llm.stream(
            request.message,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        ):
            full_response += token
            yield f"data: {json.dumps({'token': token})}\n\n"
        
        # Save complete response
        await service.add_message(
            conversation_id=conversation.id,
            role="assistant",
            content=full_response
        )
        
        yield f"data: {json.dumps({'done': True})}\n\n"
    
    return StreamingResponse(
        generate(),
        media_type="text/event-stream"
    )
```

**Test streaming:**

```bash
curl -N "http://localhost:8000/api/v1/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": "user123",
    "message": "Write a short story"
  }'
```

---

## 📊 Step 8: Add Cost Tracking Dashboard

**Add endpoint to get user statistics:**

```python
@router.get("/stats/{user_id}")
async def get_user_stats(
    user_id: str,
    db: AsyncSession = Depends(get_db)
):
    """Get user conversation statistics"""
    from sqlalchemy import func
    
    # Total conversations
    total_convs = await db.execute(
        select(func.count(Conversation.id)).where(
            Conversation.user_id == user_id
        )
    )
    
    # Total cost
    total_cost = await db.execute(
        select(func.sum(Conversation.total_cost)).where(
            Conversation.user_id == user_id
        )
    )
    
    # Total tokens
    total_tokens = await db.execute(
        select(func.sum(Conversation.total_tokens)).where(
            Conversation.user_id == user_id
        )
    )
    
    return {
        "user_id": user_id,
        "total_conversations": total_convs.scalar() or 0,
        "total_cost_usd": total_cost.scalar() or 0.0,
        "total_tokens": total_tokens.scalar() or 0,
        "cost_per_conversation": (
            (total_cost.scalar() or 0.0) / (total_convs.scalar() or 1)
        )
    }
```

---

## ✅ Complete Example

**Full conversation flow:**

```python
import requests

BASE_URL = "http://localhost:8000/api/v1/chat"
USER_ID = "demo_user"

# 1. Create conversation with custom personality
response = requests.post(
    f"{BASE_URL}/conversations",
    json={
        "user_id": USER_ID,
        "title": "Learning Python",
        "system_prompt": "You are a patient Python teacher."
    }
)
conv_id = response.json()["id"]

# 2. Send first message
response = requests.post(
    f"{BASE_URL}/",
    json={
        "conversation_id": conv_id,
        "user_id": USER_ID,
        "message": "What are decorators in Python?"
    }
)
print(response.json()["message"]["content"])

# 3. Follow-up question
response = requests.post(
    f"{BASE_URL}/",
    json={
        "conversation_id": conv_id,
        "user_id": USER_ID,
        "message": "Can you show me an example?"
    }
)
print(response.json()["message"]["content"])

# 4. Get full history
response = requests.get(
    f"{BASE_URL}/conversations/{conv_id}",
    params={"user_id": USER_ID}
)
history = response.json()
print(f"Total cost: ${history['total_cost']:.4f}")
print(f"Total tokens: {history['total_tokens']}")

# 5. Get user stats
response = requests.get(f"{BASE_URL}/stats/{USER_ID}")
print(response.json())
```

---

## 🎯 Next Steps

Enhance your chatbot with:

1. **Add Authentication** - Use JWT tokens for user management
2. **Add Rate Limiting** - Prevent abuse with request limits
3. **Add Message Search** - Full-text search in conversations
4. **Add File Upload** - Let users upload documents to discuss
5. **Add Voice** - Text-to-speech for responses
6. **Add Analytics** - Track popular questions and topics

---

## 📚 Related Guides

- [[Ollama Complete Guide]] - Optimize local LLM performance
- [[Provider Comparison]] - Choose the best LLM for your chatbot
- [[Cost Optimization]] - Reduce API costs
- [[Adding RAG]] - Give your chatbot knowledge base access

---

## 🐛 Common Issues

**"Conversation not found"**
- Ensure user_id matches the conversation owner
- Check conversation_id is correct

**"Slow responses"**
- Use smaller model (mistral:7b)
- Reduce max_tokens
- Limit conversation history depth

**"Out of memory"**
- Clear old conversations
- Limit message history to last 10 messages
- Use pagination for conversation list

---

**Congratulations!** You've built a production-ready chatbot! 🎉