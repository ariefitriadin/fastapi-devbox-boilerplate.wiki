# Quick Start Tutorial

Get your first AI-powered endpoint running in 10 minutes!

---

## 🎯 What You'll Build

A simple AI endpoint that:
- ✅ Generates text using FREE local LLM (Ollama)
- ✅ Tracks cost and token usage
- ✅ Returns JSON responses
- ✅ Takes ~10 minutes to complete

**Prerequisites:** You've completed the [[Installation Guide]]

---

## 📝 Step 1: Verify Ollama is Running (2 minutes)

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# Expected: JSON response with model list

# If not running, start it:
ollama serve
```

**Verify model is available:**

```bash
ollama list

# You should see:
# NAME              ID              SIZE
# llama3.1:8b       abc123...       4.7 GB
```

If model is missing:
```bash
ollama pull llama3.1:8b
```

---

## 📝 Step 2: Start Your FastAPI Server (1 minute)

```bash
# Make sure you're in devbox shell
devbox shell

# Start PostgreSQL
pg_ctl -D $PGDATA -o "-k $PGHOST -p 5433" start

# Start FastAPI server
poetry run uvicorn app.main:app --reload --port 8000

# Expected output:
# INFO:     Uvicorn running on http://127.0.0.1:8000
# INFO:     Application startup complete.
```

Keep this terminal open!

---

## 📝 Step 3: Test Health Check (1 minute)

Open a new terminal and test:

```bash
curl http://localhost:8000/health

# Expected response:
# {
#   "status": "online",
#   "database": "connected",
#   "environment": "devbox",
#   "version": "0.1.0"
# }
```

✅ If you see this, your server is ready!

---

## 📝 Step 4: Your First AI Request (2 minutes)

### Option A: Using cURL

```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain what FastAPI is in one sentence",
    "temperature": 0.7,
    "max_tokens": 100
  }'
```

**Expected Response:**
```json
{
  "content": "FastAPI is a modern, high-performance web framework for building APIs with Python...",
  "model": "llama3.1:8b",
  "provider": "ollama",
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 35,
    "total_tokens": 47,
    "cost_usd": 0.0,
    "latency_ms": 1234,
    "model": "llama3.1:8b",
    "provider": "ollama"
  }
}
```

### Option B: Using Swagger UI (Recommended for Beginners)

1. Open your browser: http://localhost:8000/docs
2. You'll see the Swagger UI interface
3. Find **POST /api/v1/ai/generate**
4. Click **"Try it out"**
5. Paste this in the request body:

```json
{
  "prompt": "Explain what FastAPI is in one sentence",
  "temperature": 0.7,
  "max_tokens": 100
}
```

6. Click **"Execute"**
7. See the response below!

🎉 **Congratulations!** You just made your first AI API call with $0.00 cost!

---

## 📝 Step 5: Try Different Prompts (2 minutes)

### Creative Writing
```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a haiku about coding",
    "temperature": 0.9,
    "max_tokens": 50
  }'
```

### Code Generation
```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a Python function to reverse a string",
    "temperature": 0.3,
    "max_tokens": 200
  }'
```

### Question Answering
```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is the capital of France?",
    "temperature": 0.1,
    "max_tokens": 50
  }'
```

---

## 📝 Step 6: Understanding the Response (1 minute)

Every response includes:

```json
{
  "content": "The AI's response text",
  "model": "llama3.1:8b",
  "provider": "ollama",
  "usage": {
    "prompt_tokens": 12,        // Your input size
    "completion_tokens": 35,    // AI response size
    "total_tokens": 47,         // Total tokens used
    "cost_usd": 0.0,           // Always $0.00 with Ollama!
    "latency_ms": 1234,        // Response time in milliseconds
    "model": "llama3.1:8b",
    "provider": "ollama"
  }
}
```

**Key Metrics:**
- 📊 **Tokens**: Count of words/pieces (more tokens = longer text)
- 💰 **Cost**: Always $0.00 with Ollama
- ⏱️ **Latency**: How long the AI took to respond
- 🤖 **Model**: Which AI model was used

---

## 📝 Step 7: Adjust Parameters (1 minute)

### Temperature (Creativity)

```bash
# Low temperature (0.1) = Focused, consistent
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is 2+2?",
    "temperature": 0.1
  }'

# High temperature (0.9) = Creative, varied
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Write a creative story opening",
    "temperature": 0.9
  }'
```

### Max Tokens (Response Length)

```bash
# Short response
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain AI",
    "max_tokens": 50
  }'

# Longer response
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain AI in detail",
    "max_tokens": 500
  }'
```

---

## 📝 Step 8: Using in Python Code (2 minutes)

Create a file `test_ai.py`:

```python
import asyncio
from app.services.ai import get_ai_factory
from app.core.ai_config import LLMProvider

async def main():
    # Get the AI factory
    factory = get_ai_factory()
    
    # Create Ollama client (FREE!)
    llm = factory.create_llm_client(provider=LLMProvider.OLLAMA)
    
    # Generate a response
    response = await llm.generate(
        "Explain machine learning in simple terms",
        temperature=0.7,
        max_tokens=200
    )
    
    # Print results
    print(f"Response: {response.content}\n")
    print(f"Tokens: {response.usage.total_tokens}")
    print(f"Cost: ${response.usage.cost_usd:.4f}")
    print(f"Time: {response.usage.latency_ms:.0f}ms")

# Run it
if __name__ == "__main__":
    asyncio.run(main())
```

Run it:
```bash
poetry run python test_ai.py
```

---

## 🎯 What You Learned

✅ How to start Ollama and FastAPI server  
✅ How to make AI API calls  
✅ How to adjust temperature and max_tokens  
✅ How to read response metrics  
✅ How to use the AI service in Python code  

**Total Cost: $0.00** 🎉

---

## 🚀 Next Steps

Now that you have the basics, try:

### 1. **Multi-turn Conversations**
Learn to build chatbots: [[Building a Chatbot]]

### 2. **Compare Providers**
See how Ollama stacks up: [[Provider Comparison]]

### 3. **Optimize Performance**
Get faster responses: [[Ollama Complete Guide]]

### 4. **Add Production Provider**
Switch to OpenAI when ready:

```bash
# Add to .env
echo "OPENAI_API_KEY=sk-proj-..." >> .env
echo "OPENAI_MODEL=gpt-4o-mini" >> .env

# No code changes needed!
DEFAULT_LLM_PROVIDER=openai
```

---

## 🐛 Troubleshooting

### "Cannot connect to Ollama"
```bash
# Start Ollama
ollama serve

# Verify it's running
curl http://localhost:11434/api/tags
```

### "Model not found"
```bash
# Pull the model
ollama pull llama3.1:8b

# Verify
ollama list
```

### "Connection refused" on port 8000
```bash
# Check if server is running
curl http://localhost:8000/health

# If not, start it:
poetry run uvicorn app.main:app --reload --port 8000
```

### Slow Responses
- Use a smaller model: `ollama pull mistral:7b`
- Update .env: `OLLAMA_MODEL=mistral:7b`
- Reduce max_tokens in your requests

---

## 📖 API Endpoints Reference

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/api/v1/ai/generate` | POST | Generate text from prompt |
| `/api/v1/ai/chat` | POST | Multi-turn conversation |
| `/api/v1/ai/providers` | GET | List available providers |
| `/api/v1/ai/health` | GET | Check AI service status |
| `/health` | GET | System health check |

---

## 💡 Tips

**Development:**
- ✅ Use Ollama (FREE) for unlimited testing
- ✅ Keep max_tokens low (50-200) for faster responses
- ✅ Use temperature 0.1-0.3 for factual content
- ✅ Use temperature 0.7-0.9 for creative content

**Production:**
- ✅ Switch to OpenAI/Anthropic for best quality
- ✅ Monitor costs with built-in tracking
- ✅ Implement caching for common queries
- ✅ Use error handling and retries

---

## 🎉 Success!

You've successfully:
- ✅ Made your first AI API call
- ✅ Learned to adjust parameters
- ✅ Used the AI service in Python
- ✅ Spent exactly $0.00

**Ready for more?** Check out [[Building a Chatbot]] for a complete 30-minute tutorial!

---

## 🔗 Related Pages

- [[Installation Guide]] - Full setup instructions
- [[Ollama Complete Guide]] - Everything about Ollama
- [[Building a Chatbot]] - 30-minute tutorial
- [[Provider Comparison]] - Ollama vs OpenAI vs Anthropic

---

**Questions?** Check the [[FAQ]] or [[Troubleshooting]] pages!