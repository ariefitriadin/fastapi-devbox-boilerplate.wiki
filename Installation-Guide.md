# Installation Guide

Complete guide to installing and setting up the FastAPI AI Boilerplate.

---

## 📋 Prerequisites

### Required Software
- **Python 3.13+** - [Download](https://www.python.org/downloads/)
- **Devbox** - Nix-based development environment
- **Git** - Version control

### Optional (for AI features)
- **Ollama** - FREE local LLM inference (highly recommended)
- **Redis** - Caching (for production)
- **Docker** - Containerization (for deployment)

---

## 🚀 Installation Steps

### Step 1: Install Ollama (Recommended)

Ollama provides FREE local LLM inference, perfect for development with zero cost.

#### macOS
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

#### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

#### Windows
1. Download installer: https://ollama.com/download
2. Run the installer
3. Ollama will run in the background automatically

#### Verify Installation
```bash
ollama --version
# Expected: ollama version 0.x.x
```

---

### Step 2: Start Ollama & Pull Model

```bash
# Start Ollama server (keep this running in a terminal)
ollama serve

# In a NEW terminal, pull Llama 3.1 model (4.7GB download)
ollama pull llama3.1:8b

# Verify model is downloaded
ollama list
# Expected output:
# NAME              ID              SIZE      MODIFIED
# llama3.1:8b       42182419e950    4.7 GB    X minutes ago

# Test the model
ollama run llama3.1:8b "Hello, tell me a joke"
```

#### Available Models

| Model | Size | Best For | Speed |
|-------|------|----------|-------|
| `llama3.1:8b` | 4.7GB | **General use** (Recommended) | Fast |
| `mistral:7b` | 4.1GB | Faster responses | Very Fast |
| `gemma2:9b` | 5.4GB | Google's model | Fast |
| `codellama:7b` | 3.8GB | Code generation | Fast |
| `llama3.1:70b` | 40GB | Maximum quality (needs GPU) | Slow |

**Tip:** Start with `llama3.1:8b` for the best balance of quality and speed.

---

### Step 3: Clone Repository

```bash
# Clone the repo
git clone https://github.com/ariefitriadin/fastapi-devbox-boilerplate.git
cd fastapi-devbox-boilerplate

# Switch to AI branch
git checkout project-ai
```

---

### Step 4: Setup Environment

```bash
# Enter devbox shell
devbox shell

# Wait for initial setup (first time takes 5-10 minutes)
# Type 'y' if prompted to overwrite .venv

# Copy environment template
cp env.ai.template .env
```

**Edit `.env` file:**

```bash
# Minimal configuration for Ollama (FREE)
DEFAULT_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b

# Database (adjust username to your system user)
DATABASE_URL=postgresql+asyncpg://yourusername@:5433/postgres?host=/path/to/.devbox/virtenv/postgresql
```

**Replace:**
- `yourusername` with your actual system username
- `/path/to/` with your actual project path

---

### Step 5: Install Python Dependencies

```bash
# Still inside devbox shell
poetry install

# This will install:
# - FastAPI, SQLAlchemy, Alembic
# - OpenAI, Anthropic, Ollama clients
# - YOLO, Redis, Celery (ready for future use)
# Wait 5-10 minutes for completion
```

---

### Step 6: Initialize Database

```bash
# Create PostgreSQL data directories
mkdir -p $PGHOST && mkdir -p $PGDATA

# Initialize database
initdb -D $PGDATA

# Start PostgreSQL
pg_ctl -D $PGDATA -o "-k $PGHOST -p 5433" start

# Run migrations
poetry run alembic upgrade head
```

**Verify Database:**
```bash
# Check Postgres status
pg_ctl -D $PGDATA status
# Expected: server is running
```

---

### Step 7: Start the API Server

```bash
# Start FastAPI development server
poetry run uvicorn app.main:app --reload --port 8000

# You should see:
# INFO:     Uvicorn running on http://127.0.0.1:8000
# INFO:     Application startup complete.
```

---

### Step 8: Test Installation

#### Option A: Run Test Suite
```bash
# In a new terminal (inside devbox shell)
poetry run python examples/test_ollama.py

# Expected output:
# 🦙 OLLAMA PROVIDER TESTS
# ============================================================
# TEST 1: Simple Text Generation
# ✅ PASSED
# ... (7 tests total)
```

#### Option B: Test via Browser
1. Open: http://localhost:8000/docs
2. You'll see Swagger UI with API endpoints
3. Try `POST /api/v1/ai/generate`:
   ```json
   {
     "prompt": "Explain Python in one sentence",
     "temperature": 0.7,
     "max_tokens": 100
   }
   ```
4. Click "Execute"
5. You should get a response with cost: $0.00

#### Option C: Test via cURL
```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is FastAPI?",
    "temperature": 0.7,
    "max_tokens": 200
  }'
```

---

## ✅ Verify Installation

### Check Health Endpoints

```bash
# System health
curl http://localhost:8000/health

# Expected:
# {
#   "status": "online",
#   "database": "connected",
#   "environment": "devbox",
#   "version": "0.1.0"
# }

# AI health
curl http://localhost:8000/api/v1/ai/health

# Expected:
# {
#   "status": "healthy",
#   "default_provider": "ollama",
#   "available_providers": ["ollama"],
#   "default_provider_status": "connected"
# }
```

### Check Available Providers

```bash
curl http://localhost:8000/api/v1/ai/providers
```

---

## 🎯 Installation Complete!

You now have:
- ✅ Ollama running with Llama 3.1 model
- ✅ PostgreSQL database connected
- ✅ FastAPI server running
- ✅ AI endpoints ready to use
- ✅ Zero-cost development environment

**Total Development Cost: $0.00** 🎉

---

## 🔄 Daily Workflow

After initial installation, here's what you need to start each day:

```bash
# 1. Enter devbox shell
devbox shell

# 2. Start Ollama (if not running)
ollama serve  # In separate terminal

# 3. Start PostgreSQL
pg_ctl -D $PGDATA -o "-k $PGHOST -p 5433" start

# 4. Start API server
poetry run uvicorn app.main:app --reload --port 8000
```

---

## 🆘 Troubleshooting

### "Cannot connect to Ollama"

```bash
# Check if Ollama is running
curl http://localhost:11434/api/tags

# If fails, start Ollama
ollama serve
```

### "Model not found"

```bash
# Check available models
ollama list

# Pull the model if missing
ollama pull llama3.1:8b
```

### "Database connection error"

```bash
# Check Postgres status
pg_ctl -D $PGDATA status

# If not running, start it
pg_ctl -D $PGDATA -o "-k $PGHOST -p 5433" start

# Verify DATABASE_URL in .env has correct socket path
```

### "Import errors" in Python

```bash
# Make sure you're in devbox shell
devbox shell

# Reinstall dependencies
poetry install

# Clear cache if issues persist
poetry cache clear . --all
rm -rf .venv
poetry install
```

### Slow Responses

- Use smaller model: `ollama pull mistral:7b`
- Update `.env`: `OLLAMA_MODEL=mistral:7b`
- Reduce `max_tokens` in requests
- Close other applications to free RAM

---

## 📚 Next Steps

After successful installation:

1. **Learn the Basics** - Read [[Quick Start Tutorial]]
2. **Build Your First AI App** - Follow [[Building a Chatbot]]
3. **Explore Providers** - Check [[Provider Comparison]]
4. **Add Production Providers** - Setup [[OpenAI Best Practices]] or [[Anthropic Claude Guide]]
5. **Deploy** - See [[Docker Production Setup]]

---

## 💰 Adding Production Providers (Optional)

### OpenAI Setup
```bash
# Get API key: https://platform.openai.com/api-keys

# Add to .env
echo "OPENAI_API_KEY=sk-proj-..." >> .env
echo "OPENAI_MODEL=gpt-4o-mini" >> .env

# Test
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "test", "provider": "openai"}'
```

### Anthropic Setup
```bash
# Get API key: https://console.anthropic.com/

# Add to .env
echo "ANTHROPIC_API_KEY=sk-ant-..." >> .env
echo "ANTHROPIC_MODEL=claude-3-5-sonnet-20240620" >> .env

# Test
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{"prompt": "test", "provider": "anthropic"}'
```

---

## 🎓 Resources

- **Main README**: [../blob/project-ai/README.md](../blob/project-ai/README.md)
- **Quick Start**: [../blob/project-ai/QUICKSTART.md](../blob/project-ai/QUICKSTART.md)
- **Setup Checklist**: [../blob/project-ai/docs/SETUP_CHECKLIST.md](../blob/project-ai/docs/SETUP_CHECKLIST.md)
- **API Documentation**: http://localhost:8000/docs (when running)
- **Ollama Models**: https://ollama.com/library

---

**Installation Complete!** 🚀 Ready to build AI-powered applications!