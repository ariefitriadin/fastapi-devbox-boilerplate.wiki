# Ollama Complete Guide

Your comprehensive guide to using Ollama for FREE local LLM inference.

---

## 🎯 What is Ollama?

**Ollama** is a free, open-source tool that lets you run Large Language Models (LLMs) locally on your computer.

### Why Use Ollama?

| Feature | Ollama | Cloud APIs (OpenAI/Anthropic) |
|---------|--------|-------------------------------|
| **Cost** | FREE | $0.15 - $75 per 1M tokens |
| **Privacy** | 100% local | Data sent to cloud |
| **Rate Limits** | None | Yes (varies by tier) |
| **Internet Required** | No (after download) | Yes |
| **Speed** | Depends on hardware | Generally fast |
| **Quality** | Very good | Excellent |

**Best Use Case:** Development, testing, privacy-sensitive apps, learning

---

## 📥 Installation

### macOS
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Linux
```bash
curl -fsSL https://ollama.com/install.sh | sh
```

### Windows
1. Download installer: https://ollama.com/download
2. Run the `.exe` file
3. Ollama will start automatically in the background

### Verify Installation
```bash
ollama --version
# Expected: ollama version 0.x.x
```

---

## 🚀 Quick Start

### 1. Start Ollama Server
```bash
# Start the server (keep this terminal open)
ollama serve

# On Windows, Ollama runs automatically as a service
```

### 2. Pull a Model
```bash
# In a NEW terminal
ollama pull llama3.1:8b

# Wait for download (4.7GB)
# Progress will show: ████████████████ 100%
```

### 3. Test the Model
```bash
# Interactive chat
ollama run llama3.1:8b

# Single query
ollama run llama3.1:8b "Explain Python in one sentence"

# Exit interactive mode: /bye
```

---

## 🧠 Available Models

### Popular Models

#### Llama 3.1 (Meta)
```bash
# 8 billion parameters - RECOMMENDED
ollama pull llama3.1:8b
# Size: 4.7GB | Quality: Excellent | Speed: Fast

# 70 billion parameters - Best quality
ollama pull llama3.1:70b
# Size: 40GB | Quality: Superior | Speed: Slow (needs GPU)
```

#### Mistral (Mistral AI)
```bash
# 7 billion parameters - Fast & efficient
ollama pull mistral:7b
# Size: 4.1GB | Quality: Very good | Speed: Very fast

# Mistral with tools support
ollama pull mistral:latest
```

#### Gemma (Google)
```bash
# 9 billion parameters
ollama pull gemma2:9b
# Size: 5.4GB | Quality: Excellent | Speed: Fast
```

#### Code Llama (Meta)
```bash
# Optimized for code generation
ollama pull codellama:7b
# Size: 3.8GB | Quality: Good for code | Speed: Fast
```

#### Phi (Microsoft)
```bash
# Small but capable
ollama pull phi3:mini
# Size: 2.3GB | Quality: Good | Speed: Very fast
```

### Model Comparison

| Model | Size | RAM Needed | Speed | Quality | Best For |
|-------|------|------------|-------|---------|----------|
| `llama3.1:8b` | 4.7GB | 8GB+ | Fast | ⭐⭐⭐⭐⭐ | **General use** |
| `mistral:7b` | 4.1GB | 8GB+ | Very Fast | ⭐⭐⭐⭐ | Quick responses |
| `gemma2:9b` | 5.4GB | 10GB+ | Fast | ⭐⭐⭐⭐⭐ | Complex tasks |
| `codellama:7b` | 3.8GB | 8GB+ | Fast | ⭐⭐⭐⭐ | Code generation |
| `llama3.1:70b` | 40GB | 64GB+ | Slow | ⭐⭐⭐⭐⭐ | Maximum quality |
| `phi3:mini` | 2.3GB | 4GB+ | Very Fast | ⭐⭐⭐ | Low-resource PCs |

---

## 📋 Essential Commands

### Model Management
```bash
# List installed models
ollama list

# Pull a model
ollama pull llama3.1:8b

# Remove a model
ollama rm llama3.1:8b

# Show model info
ollama show llama3.1:8b

# Copy a model (create alias)
ollama cp llama3.1:8b my-custom-model
```

### Running Models
```bash
# Interactive chat
ollama run llama3.1:8b

# Single query
ollama run llama3.1:8b "What is AI?"

# With options
ollama run llama3.1:8b --verbose

# Load model into memory (faster subsequent requests)
ollama run llama3.1:8b ""
```

### Server Management
```bash
# Start server
ollama serve

# Check if server is running
curl http://localhost:11434/api/tags

# View server logs (Linux/Mac)
tail -f ~/.ollama/logs/server.log
```

---

## 🔧 Configuration

### Change Default Port
```bash
# Linux/Mac
OLLAMA_HOST=0.0.0.0:11435 ollama serve

# Windows (PowerShell)
$env:OLLAMA_HOST="0.0.0.0:11435"
ollama serve
```

### Set Model Storage Location
```bash
# Linux/Mac
export OLLAMA_MODELS="/path/to/models"
ollama serve

# Windows
$env:OLLAMA_MODELS="C:\path\to\models"
```

### GPU Configuration
```bash
# Use specific GPU
CUDA_VISIBLE_DEVICES=0 ollama serve

# Disable GPU (use CPU only)
OLLAMA_NUM_GPU=0 ollama serve
```

### Memory Settings
```bash
# Set context window size (default: 2048)
ollama run llama3.1:8b --ctx-size 4096

# Set number of threads
ollama run llama3.1:8b --num-thread 8
```

---

## 🐍 Using Ollama with Python

### Install Ollama Python Client
```bash
pip install ollama
```

### Basic Usage
```python
import ollama

# Simple generation
response = ollama.generate(
    model='llama3.1:8b',
    prompt='Explain quantum computing in simple terms'
)
print(response['response'])
```

### Streaming
```python
import ollama

stream = ollama.generate(
    model='llama3.1:8b',
    prompt='Write a story about AI',
    stream=True
)

for chunk in stream:
    print(chunk['response'], end='', flush=True)
```

### Chat (Multi-turn)
```python
import ollama

messages = [
    {'role': 'system', 'content': 'You are a helpful assistant'},
    {'role': 'user', 'content': 'What is Python?'},
    {'role': 'assistant', 'content': 'Python is a programming language...'},
    {'role': 'user', 'content': 'Tell me more'}
]

response = ollama.chat(model='llama3.1:8b', messages=messages)
print(response['message']['content'])
```

### With Temperature and Max Tokens
```python
response = ollama.generate(
    model='llama3.1:8b',
    prompt='Explain AI',
    options={
        'temperature': 0.7,
        'num_predict': 100,  # max tokens
        'top_p': 0.9,
        'top_k': 40
    }
)
```

---

## 🔥 Integration with FastAPI Boilerplate

### Using Ollama in Your App
```python
from app.services.ai import get_ai_factory
from app.core.ai_config import LLMProvider

# Get factory
factory = get_ai_factory()

# Create Ollama client
llm = factory.create_llm_client(provider=LLMProvider.OLLAMA)

# Generate text
response = await llm.generate("Explain FastAPI")
print(response.content)
print(f"Cost: ${response.usage.cost_usd:.4f}")  # Always $0.00!
```

### Configure in .env
```bash
DEFAULT_LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3.1:8b
```

### REST API Call
```bash
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is machine learning?",
    "provider": "ollama",
    "temperature": 0.7,
    "max_tokens": 200
  }'
```

---

## 🎯 Model Selection Guide

### For General Use
```bash
ollama pull llama3.1:8b
# Best balance of quality, speed, and resource usage
```

### For Code Generation
```bash
ollama pull codellama:7b
# Optimized for programming tasks
```

### For Fast Responses
```bash
ollama pull mistral:7b
# Slightly less capable but much faster
```

### For Maximum Quality
```bash
ollama pull llama3.1:70b
# Requires powerful GPU (16GB+ VRAM) or 64GB+ RAM
```

### For Low-Resource Systems
```bash
ollama pull phi3:mini
# Works on 4GB RAM systems
```

---

## ⚡ Performance Optimization

### GPU Acceleration
Ollama automatically uses GPU if available (NVIDIA CUDA, AMD ROCm, or Apple Metal).

**Check GPU usage:**
```bash
# NVIDIA
nvidia-smi

# Apple Silicon (M1/M2)
# Automatic - uses Metal

# AMD
# Automatic - uses ROCm
```

### Speed Tips
1. **Use smaller models** - `mistral:7b` instead of `llama3.1:70b`
2. **Reduce context window** - Use `--ctx-size 2048` instead of 4096
3. **Keep model loaded** - Run `ollama run model ""` to preload
4. **Use SSD** - Store models on SSD, not HDD
5. **Close other apps** - Free up RAM and GPU memory

### Memory Management
```bash
# Unload model from memory
ollama stop llama3.1:8b

# Unload all models
ollama stop --all

# Set GPU layers (for large models on limited VRAM)
ollama run llama3.1:70b --num-gpu 32
```

---

## 🛠️ Troubleshooting

### "Cannot connect to Ollama"
```bash
# Check if running
curl http://localhost:11434/api/tags

# If not, start it
ollama serve

# Check firewall settings (allow port 11434)
```

### "Model not found"
```bash
# List available models
ollama list

# Pull the model
ollama pull llama3.1:8b

# Verify it's there
ollama list
```

### Slow Performance
```bash
# Use smaller model
ollama pull mistral:7b

# Reduce context window
ollama run llama3.1:8b --ctx-size 2048

# Check system resources
htop  # Linux/Mac
# Task Manager on Windows

# Use GPU if available
nvidia-smi  # Check GPU usage
```

### Out of Memory
```bash
# Use smaller model
ollama pull phi3:mini

# Reduce GPU layers
ollama run llama3.1:70b --num-gpu 16

# Close other applications
# Free up RAM
```

### Port Already in Use
```bash
# Use different port
OLLAMA_HOST=0.0.0.0:11435 ollama serve

# Update .env
OLLAMA_BASE_URL=http://localhost:11435
```

---

## 🌐 API Reference

### Generate Endpoint
```bash
curl http://localhost:11434/api/generate -d '{
  "model": "llama3.1:8b",
  "prompt": "What is AI?",
  "stream": false
}'
```

### Chat Endpoint
```bash
curl http://localhost:11434/api/chat -d '{
  "model": "llama3.1:8b",
  "messages": [
    {"role": "user", "content": "Hello"}
  ]
}'
```

### List Models
```bash
curl http://localhost:11434/api/tags
```

### Show Model Info
```bash
curl http://localhost:11434/api/show -d '{
  "name": "llama3.1:8b"
}'
```

---

## 📊 Cost Comparison

### Ollama vs Cloud APIs

**Example:** 1 million tokens (roughly 750,000 words)

| Provider | Input Cost | Output Cost | Total Cost |
|----------|-----------|-------------|------------|
| **Ollama** | $0.00 | $0.00 | **$0.00** |
| OpenAI (gpt-4o-mini) | $0.15 | $0.60 | $0.75 |
| OpenAI (gpt-4o) | $5.00 | $15.00 | $20.00 |
| Anthropic (Claude Haiku) | $0.25 | $1.25 | $1.50 |
| Anthropic (Claude Sonnet) | $3.00 | $15.00 | $18.00 |

**Annual Savings (moderate use):**
- 100M tokens/year with Ollama: **$0**
- Same with gpt-4o-mini: **$75**
- Same with gpt-4o: **$2,000**
- Same with Claude Sonnet: **$1,800**

---

## 🎓 Advanced Usage

### Custom Model Files
Create a custom model with specific parameters:

```bash
# Create Modelfile
cat > Modelfile << EOF
FROM llama3.1:8b
PARAMETER temperature 0.8
PARAMETER top_p 0.9
SYSTEM You are a helpful coding assistant specialized in Python.
EOF

# Create custom model
ollama create my-python-assistant -f Modelfile

# Use it
ollama run my-python-assistant "How do I use FastAPI?"
```

### Run Multiple Models
```bash
# Terminal 1
ollama run llama3.1:8b

# Terminal 2
ollama run mistral:7b

# Both models loaded in memory simultaneously
```

### Batch Processing
```python
import ollama

prompts = [
    "Explain AI",
    "Explain ML",
    "Explain DL"
]

for prompt in prompts:
    response = ollama.generate(model='llama3.1:8b', prompt=prompt)
    print(f"Q: {prompt}")
    print(f"A: {response['response']}\n")
```

---

## 🔗 Resources

- **Official Website:** https://ollama.com
- **Model Library:** https://ollama.com/library
- **GitHub:** https://github.com/ollama/ollama
- **Python Client:** https://github.com/ollama/ollama-python
- **Discord Community:** https://discord.gg/ollama

---

## 💡 Tips & Best Practices

1. **Start small** - Begin with `llama3.1:8b`, upgrade later if needed
2. **Keep Ollama running** - Preload models for faster responses
3. **Use GPU** - Dramatically faster inference
4. **Monitor resources** - Watch RAM/VRAM usage
5. **Update regularly** - `ollama pull <model>` to get latest versions
6. **Test locally** - Perfect for development before using paid APIs
7. **Combine approaches** - Ollama for dev, OpenAI for production

---

## 🎉 Next Steps

- [[Installation Guide]] - Full setup instructions
- [[Building a Chatbot]] - Create your first AI app
- [[Provider Comparison]] - Ollama vs OpenAI vs Anthropic
- [[Quick Start Tutorial]] - Build your first endpoint

---

**Happy coding with FREE local AI!** 🚀