# FastAPI AI Boilerplate Wiki

Welcome to the comprehensive guide for building AI applications with FastAPI!

## 📚 Wiki Navigation

```
Wiki Home
├── 📖 Getting Started
│   ├── Home
│   ├── Installation Guide ✅
│   └── Quick Start Tutorial ✅
├── 🎓 Tutorials
│   ├── Building a Chatbot ✅
│   ├── Adding RAG ✅
│   └── YOLO Detection ✅
├── 🧠 Providers
│   ├── Ollama Complete Guide ✅
│   ├── OpenAI Best Practices
│   ├── Anthropic Claude Guide
│   └── Provider Comparison ✅
├── 🚢 Deployment
│   ├── Docker Production Setup ✅
│   ├── AWS Deployment
│   ├── GCP Deployment
│   └── Azure Deployment
└── 🔧 Advanced
    ├── Custom Providers ✅
    ├── Prompt Engineering ✅
    └── Cost Optimization ✅
```

**✅ = Page created** | **Pages in progress...**

---

## 🚀 Quick Links

### Getting Started
- [[Installation Guide]] - Set up in 5 minutes  
- [[Quick Start Tutorial]] - Your first AI endpoint
- [[Common Issues]] - Troubleshooting FAQ

### 🎓 Tutorials
- [[Building a Chatbot]] - Multi-turn conversations
- [[Adding RAG]] - Vector search & semantic search
- [[YOLO Detection]] - Object detection pipeline
- [[Cost Optimization]] - Save money on API calls

### 🧠 Provider Guides
- [[Ollama Complete Guide]] - FREE local LLM (recommended for dev)
- [[OpenAI Best Practices]] - GPT-4, GPT-4o-mini setup
- [[Anthropic Claude Guide]] - Claude 3.5 configuration
- [[Provider Comparison]] - Which provider to choose?

### 🚢 Deployment
- [[Docker Production Setup]]
- [[AWS Deployment Guide]]
- [[GCP Deployment Guide]]
- [[Azure Deployment Guide]]

### 🔧 Advanced Topics
- [[Custom Provider Implementation]]
- [[Prompt Engineering Best Practices]]
- [[Multi-Model Orchestration]]
- [[Semantic Caching Strategy]]

---

## 📖 Documentation Structure

- **[Main README](../blob/project-ai/README.md)** - Overview & quick start
- **[Quick Start](../blob/project-ai/QUICKSTART.md)** - 5-minute setup guide
- **[Setup Checklist](../blob/project-ai/docs/SETUP_CHECKLIST.md)** - Step-by-step
- **[Implementation Details](../blob/project-ai/docs/IMPLEMENTATION.md)** - Architecture
- **[API Docs](http://localhost:8000/docs)** - Swagger UI (when running)

---

## 🤝 Contributing to Wiki

Anyone with write access can edit these pages. Feel free to:
- ✍️ Fix typos and improve clarity
- 📝 Add code examples
- 📸 Add screenshots and diagrams  
- 🆕 Create new tutorial pages

To create a new page, simply create a link like `[[New Page Name]]` and click it!

---

## 💡 Example Usage

### Generate Text (Ollama - FREE)
```python
from app.services.ai import get_ai_factory
from app.core.ai_config import LLMProvider

factory = get_ai_factory()
llm = factory.create_llm_client(provider=LLMProvider.OLLAMA)

response = await llm.generate("Explain quantum computing")
print(response.content)
print(f"Cost: ${response.usage.cost_usd:.4f}")  # $0.00!
```

## REST API Call

```sh
curl -X POST "http://localhost:8000/api/v1/ai/generate" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain FastAPI in simple terms",
    "temperature": 0.7,
    "max_tokens": 200
  }'
```

## ❓ Need Help?

- 🐛 **Found a bug?** [Open an issue](../../issues)
- 💬 **Have questions?** Check the [[FAQ]] or [[Troubleshooting]] pages
- 💡 **Want a feature?** [[Request it here]]

