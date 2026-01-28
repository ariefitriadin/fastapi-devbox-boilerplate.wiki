# Prompt Engineering Guide

Master the art and science of crafting effective prompts to get the best results from Large Language Models (LLMs).

---

## 🎯 What You'll Learn

By the end of this guide, you'll master:

- ✅ **Core Principles** - Understanding how LLMs process prompts
- ✅ **Prompt Techniques** - Zero-shot, few-shot, chain-of-thought, and more
- ✅ **System Design** - Architecting prompts for production systems
- ✅ **Context Management** - Optimizing context windows and token usage
- ✅ **Testing & Evaluation** - Measuring prompt effectiveness
- ✅ **Provider-Specific** - Best practices for OpenAI, Anthropic, Ollama
- ✅ **Advanced Patterns** - Self-consistency, tree-of-thought, agents
- ✅ **Anti-Patterns** - Common mistakes to avoid

---

## 📋 Why Prompt Engineering Matters

### The Prompt is the Interface

In traditional programming, you write explicit code. With LLMs, **the prompt IS your code**. A well-crafted prompt can:

- **10x performance** - Same model, dramatically better results
- **Save costs** - Fewer retries, shorter conversations
- **Improve reliability** - Consistent, predictable outputs
- **Enable complexity** - Solve problems that seem impossible

### Example: The Power of a Good Prompt

**❌ Bad Prompt:**
```
Analyze this data
```

**✅ Good Prompt:**
```
You are a data analyst. Analyze the following sales data and provide:
1. Key trends (3-5 bullet points)
2. Notable anomalies with explanations
3. Actionable recommendations

Data: [data here]

Format your response as JSON with keys: trends, anomalies, recommendations.
```

**Result:** The good prompt is clear, specific, structured, and gets 10x better results.

---

## 🧠 Part 1: Core Principles

### Principle 1: Clarity & Specificity

**Rule:** Be explicit about what you want. LLMs can't read your mind.

```python
# ❌ Vague
prompt = "Tell me about Python"

# ✅ Specific
prompt = """
Explain Python's list comprehensions to a beginner programmer.
Include:
- What they are and why they're useful
- 3 simple examples with explanations
- Common pitfalls to avoid
Keep it under 300 words.
"""
```

### Principle 2: Context is King

**Rule:** Provide relevant context. More context = better understanding.

```python
# ❌ No context
prompt = "Is this email spam?"

# ✅ With context
prompt = """
You are an email security analyst. Analyze if this email is spam.

Context:
- Sender: unknown@random-domain.xyz
- Subject: "URGENT: Claim your prize NOW!!!"
- Has suspicious links
- Poor grammar

Email content:
[email here]

Respond with: SPAM or LEGITIMATE, followed by brief reasoning.
"""
```

### Principle 3: Structure & Format

**Rule:** Guide the output format for consistent, parseable results.

```python
# ❌ Unstructured
prompt = "Analyze this customer review"

# ✅ Structured
prompt = """
Analyze this product review and respond in JSON format:

{
  "sentiment": "positive|negative|neutral",
  "score": 1-10,
  "key_points": ["point1", "point2", "point3"],
  "concerns": ["concern1", "concern2"],
  "recommendation": "approve|reject|review"
}

Review: [review text here]
"""
```

### Principle 4: Examples (Few-Shot Learning)

**Rule:** Show examples of desired input/output patterns.

```python
# Few-shot classification
prompt = """
Classify customer messages by intent.

Examples:
Message: "I want to return my order"
Intent: return_request

Message: "When will my package arrive?"
Intent: delivery_inquiry

Message: "The product is broken"
Intent: quality_complaint

Now classify:
Message: "Can I change my shipping address?"
Intent: 
"""
```

### Principle 5: Role Assignment

**Rule:** Assign a role/persona to the LLM for better responses.

```python
# ✅ With role
system_prompt = """
You are a senior software architect with 15 years of experience 
in distributed systems. You provide practical, production-ready 
advice focused on scalability, reliability, and maintainability.
"""

user_prompt = "How should I design a user authentication system?"
```

---

## 🛠️ Part 2: Essential Techniques

### Technique 1: Zero-Shot Prompting

Direct instruction without examples.

```python
def zero_shot_prompt(task: str, input_data: str) -> str:
    """Generate zero-shot prompt"""
    return f"""
Task: {task}

Input: {input_data}

Output:
"""

# Example
prompt = zero_shot_prompt(
    task="Translate the following text to French",
    input_data="Hello, how are you?"
)
```

**Best for:** Simple, well-defined tasks.

### Technique 2: Few-Shot Prompting

Provide examples to guide the model.

```python
def few_shot_prompt(examples: list, new_input: str) -> str:
    """Generate few-shot prompt with examples"""
    
    prompt_parts = ["Learn from these examples:\n"]
    
    for i, ex in enumerate(examples, 1):
        prompt_parts.append(f"\nExample {i}:")
        prompt_parts.append(f"Input: {ex['input']}")
        prompt_parts.append(f"Output: {ex['output']}")
    
    prompt_parts.append(f"\nNow process this:\nInput: {new_input}\nOutput:")
    
    return "\n".join(prompt_parts)

# Example
examples = [
    {"input": "The movie was great!", "output": "positive"},
    {"input": "Terrible experience.", "output": "negative"},
    {"input": "It was okay.", "output": "neutral"}
]

prompt = few_shot_prompt(examples, "Best film ever!")
```

**Best for:** Pattern learning, classification, formatting tasks.

### Technique 3: Chain-of-Thought (CoT)

Guide the model to reason step-by-step.

```python
def chain_of_thought_prompt(question: str) -> str:
    """Generate CoT prompt"""
    return f"""
{question}

Let's solve this step by step:
1. First, I'll identify what information is given
2. Then, I'll determine what needs to be calculated
3. Finally, I'll perform the calculation and verify

Step 1:
"""

# Example
prompt = chain_of_thought_prompt(
    "If a train travels 120 miles in 2 hours, how long will it take to travel 300 miles?"
)
```

**Best for:** Math, logic, complex reasoning tasks.

### Technique 4: Self-Consistency

Generate multiple reasoning paths and pick the most consistent answer.

```python
async def self_consistency_prompt(
    question: str,
    num_samples: int = 5
) -> dict:
    """Generate multiple CoT responses and pick most common answer"""
    
    prompt = f"""
{question}

Think through this step-by-step and provide your final answer.
"""
    
    # Generate multiple responses
    responses = []
    for _ in range(num_samples):
        response = await llm_client.chat(prompt, temperature=0.7)
        responses.append(response)
    
    # Extract and vote on answers
    answers = [extract_final_answer(r) for r in responses]
    most_common = max(set(answers), key=answers.count)
    
    return {
        "answer": most_common,
        "confidence": answers.count(most_common) / len(answers),
        "all_responses": responses
    }
```

**Best for:** High-stakes decisions, math problems, fact verification.

### Technique 5: ReAct (Reasoning + Acting)

Combine reasoning with actions (tool use).

```python
def react_prompt(task: str, tools: list) -> str:
    """Generate ReAct prompt"""
    
    tools_desc = "\n".join([f"- {t['name']}: {t['description']}" for t in tools])
    
    return f"""
You have access to the following tools:
{tools_desc}

To use a tool, respond with:
Thought: [your reasoning]
Action: [tool_name]
Action Input: [input for tool]

After receiving the observation, continue reasoning or provide final answer.

Task: {task}

Thought:
"""

# Example
tools = [
    {"name": "search", "description": "Search the web"},
    {"name": "calculator", "description": "Perform calculations"},
    {"name": "database", "description": "Query database"}
]

prompt = react_prompt("What's the population of Tokyo and how does it compare to NYC?", tools)
```

**Best for:** Tasks requiring external information, multi-step workflows.

---

## 📐 Part 3: Prompt Templates

### Template System

Create reusable prompt templates with variables.

**File: `app/core/prompts/templates.py`**

```python
"""
Prompt Template System
"""

from typing import Dict, Any, Optional
from string import Template


class PromptTemplate:
    """Reusable prompt template with variables"""
    
    def __init__(
        self,
        template: str,
        name: str = "",
        description: str = "",
        variables: Optional[list] = None
    ):
        """
        Initialize prompt template
        
        Args:
            template: Template string with $variables
            name: Template name
            description: What this template does
            variables: List of required variable names
        """
        self.template = Template(template)
        self.name = name
        self.description = description
        self.variables = variables or []
    
    def format(self, **kwargs) -> str:
        """Format template with variables"""
        
        # Check for missing required variables
        missing = [v for v in self.variables if v not in kwargs]
        if missing:
            raise ValueError(f"Missing required variables: {missing}")
        
        return self.template.safe_substitute(**kwargs)
    
    def __repr__(self):
        return f"PromptTemplate(name='{self.name}', variables={self.variables})"


# Pre-defined templates
SUMMARIZATION_TEMPLATE = PromptTemplate(
    name="summarization",
    description="Summarize text with specific focus",
    template="""
Summarize the following text focusing on $focus_area.

Requirements:
- Length: $max_length words
- Style: $style
- Audience: $audience

Text:
$text

Summary:
""",
    variables=["text", "focus_area", "max_length", "style", "audience"]
)


CLASSIFICATION_TEMPLATE = PromptTemplate(
    name="classification",
    description="Classify text into categories",
    template="""
Classify the following $item_type into one of these categories:
$categories

$item_type to classify:
$text

Category:
""",
    variables=["item_type", "categories", "text"]
)


EXTRACTION_TEMPLATE = PromptTemplate(
    name="extraction",
    description="Extract structured information from text",
    template="""
Extract the following information from the text:
$fields_to_extract

Text:
$text

Respond in JSON format:
{
$json_schema
}

Extracted information:
""",
    variables=["fields_to_extract", "text", "json_schema"]
)


QA_TEMPLATE = PromptTemplate(
    name="qa",
    description="Answer questions based on context",
    template="""
Answer the question based on the following context.
If the answer cannot be found in the context, say "I don't know."

Context:
$context

Question: $question

Answer:
""",
    variables=["context", "question"]
)


CODE_GENERATION_TEMPLATE = PromptTemplate(
    name="code_generation",
    description="Generate code with specifications",
    template="""
Generate $language code for the following task:

Task: $task

Requirements:
$requirements

Include:
- Clear comments
- Error handling
- Type hints (if applicable)

Code:
""",
    variables=["language", "task", "requirements"]
)
```

### Using Templates

```python
# Example usage
from app.core.prompts.templates import SUMMARIZATION_TEMPLATE, QA_TEMPLATE

# Summarization
summary_prompt = SUMMARIZATION_TEMPLATE.format(
    text="Long article text here...",
    focus_area="key findings and conclusions",
    max_length=200,
    style="professional",
    audience="technical stakeholders"
)

# Q&A
qa_prompt = QA_TEMPLATE.format(
    context="FastAPI is a modern Python web framework...",
    question="What is FastAPI?"
)
```

---

## 🎨 Part 4: Advanced Patterns

### Pattern 1: Prompt Chaining

Break complex tasks into sequential prompts.

```python
async def prompt_chain(input_text: str) -> dict:
    """Chain multiple prompts for complex task"""
    
    # Step 1: Extract key information
    extraction_prompt = f"""
    Extract the main entities and topics from:
    {input_text}
    
    Respond in JSON: {{"entities": [], "topics": []}}
    """
    extraction = await llm_client.chat(extraction_prompt)
    entities = parse_json(extraction)
    
    # Step 2: Enrich with context
    enrichment_prompt = f"""
    For these entities: {entities['entities']}
    Provide brief context about each (1 sentence per entity).
    """
    enriched = await llm_client.chat(enrichment_prompt)
    
    # Step 3: Generate summary
    summary_prompt = f"""
    Create a comprehensive summary incorporating:
    
    Original text: {input_text}
    Entities: {entities}
    Context: {enriched}
    
    Summary (3-5 paragraphs):
    """
    summary = await llm_client.chat(summary_prompt)
    
    return {
        "entities": entities,
        "enrichment": enriched,
        "summary": summary
    }
```

### Pattern 2: Prompt Optimization Loop

Iteratively improve prompts based on results.

```python
class PromptOptimizer:
    """Optimize prompts based on feedback"""
    
    def __init__(self, base_prompt: str, test_cases: list):
        self.base_prompt = base_prompt
        self.test_cases = test_cases
        self.history = []
    
    async def evaluate(self, prompt: str) -> float:
        """Evaluate prompt on test cases"""
        
        scores = []
        for test in self.test_cases:
            response = await llm_client.chat(
                prompt.format(**test['input'])
            )
            
            # Score the response
            score = self._score_response(response, test['expected'])
            scores.append(score)
        
        return sum(scores) / len(scores)
    
    def _score_response(self, response: str, expected: dict) -> float:
        """Score response against expected output"""
        # Implement scoring logic
        pass
    
    async def optimize(self, iterations: int = 5) -> str:
        """Iteratively improve prompt"""
        
        best_prompt = self.base_prompt
        best_score = await self.evaluate(best_prompt)
        
        for i in range(iterations):
            # Generate variations
            variation = await self._generate_variation(best_prompt)
            score = await self.evaluate(variation)
            
            if score > best_score:
                best_score = score
                best_prompt = variation
            
            self.history.append({
                "iteration": i,
                "prompt": variation,
                "score": score
            })
        
        return best_prompt
    
    async def _generate_variation(self, prompt: str) -> str:
        """Generate prompt variation using meta-prompting"""
        
        meta_prompt = f"""
        Improve this prompt to get better results:
        
        Current prompt:
        {prompt}
        
        Recent performance: {self.history[-3:] if self.history else "N/A"}
        
        Improved prompt:
        """
        
        return await llm_client.chat(meta_prompt)
```

### Pattern 3: Constitutional AI (Anthropic Pattern)

Add principles and rules to guide behavior.

```python
def constitutional_prompt(task: str, principles: list) -> str:
    """Apply constitutional AI principles"""
    
    principles_text = "\n".join([f"- {p}" for p in principles])
    
    return f"""
You must follow these principles:
{principles_text}

Task: {task}

Before responding, verify your response aligns with all principles.

Response:
"""

# Example
principles = [
    "Be helpful and harmless",
    "Respect user privacy",
    "Decline requests for illegal activities",
    "Be honest about limitations",
    "Avoid bias and stereotypes"
]

prompt = constitutional_prompt(
    "Help me write a privacy policy",
    principles
)
```

### Pattern 4: Tree of Thoughts (ToT)

Explore multiple reasoning paths and choose the best.

```python
async def tree_of_thoughts(problem: str, depth: int = 3) -> dict:
    """Explore multiple reasoning paths"""
    
    def generate_thoughts(state: str) -> list:
        """Generate next possible thoughts"""
        prompt = f"""
        Current reasoning: {state}
        
        Generate 3 different next steps to solve this problem:
        {problem}
        
        Next steps:
        1.
        2.
        3.
        """
        # Implementation details...
        pass
    
    def evaluate_thought(thought: str) -> float:
        """Evaluate quality of a thought"""
        prompt = f"""
        Rate this reasoning step from 0-10:
        {thought}
        
        Score:
        """
        # Implementation details...
        pass
    
    # Build reasoning tree
    best_path = []
    current_state = problem
    
    for _ in range(depth):
        thoughts = generate_thoughts(current_state)
        scores = [evaluate_thought(t) for t in thoughts]
        best_thought = thoughts[scores.index(max(scores))]
        best_path.append(best_thought)
        current_state = f"{current_state}\n{best_thought}"
    
    # Generate final answer
    final_prompt = f"""
    Problem: {problem}
    
    Reasoning path:
    {chr(10).join(best_path)}
    
    Final answer:
    """
    
    answer = await llm_client.chat(final_prompt)
    
    return {
        "problem": problem,
        "reasoning_path": best_path,
        "answer": answer
    }
```

---

## 🔧 Part 5: Provider-Specific Best Practices

### OpenAI (GPT-4, GPT-3.5)

```python
# System messages are powerful
openai_prompt = {
    "model": "gpt-4",
    "messages": [
        {
            "role": "system",
            "content": "You are a helpful assistant specialized in Python programming."
        },
        {
            "role": "user",
            "content": "How do I use async/await?"
        }
    ],
    "temperature": 0.7,
    "max_tokens": 500
}

# Function calling for structured outputs
functions = [
    {
        "name": "extract_entities",
        "description": "Extract named entities from text",
        "parameters": {
            "type": "object",
            "properties": {
                "entities": {
                    "type": "array",
                    "items": {"type": "string"}
                }
            }
        }
    }
]
```

### Anthropic (Claude)

```python
# XML tags for structure (Claude likes XML)
claude_prompt = """
<task>
Analyze the following document
</task>

<document>
{document_text}
</document>

<instructions>
1. Identify key themes
2. Extract action items
3. Summarize in 3 sentences
</instructions>

<output_format>
<themes>...</themes>
<action_items>...</action_items>
<summary>...</summary>
</output_format>
"""

# Thinking tags for complex reasoning
thinking_prompt = """
Let me think through this step-by-step.

<thinking>
First, I'll analyze what information I have...
Then, I'll consider the constraints...
Finally, I'll formulate my answer...
</thinking>

<answer>
Based on my analysis...
</answer>
"""
```

### Ollama (Local Models)

```python
# Be more explicit (local models need more guidance)
ollama_prompt = """
Task: Classify sentiment

Examples:
"I love this!" -> positive
"Terrible product" -> negative
"It's okay" -> neutral

Now classify: "{text}"

Output only one word: positive, negative, or neutral.

Classification:
"""

# Adjust temperature for consistency
ollama_config = {
    "model": "llama2",
    "prompt": ollama_prompt,
    "temperature": 0.1,  # Lower for consistency
    "top_p": 0.9,
    "repeat_penalty": 1.1
}
```

---

## 📊 Part 6: Testing & Evaluation

### Creating Test Suites

```python
# File: app/core/prompts/testing.py

class PromptTestSuite:
    """Test suite for prompt evaluation"""
    
    def __init__(self, name: str):
        self.name = name
        self.test_cases = []
        self.results = []
    
    def add_test(
        self,
        input_data: dict,
        expected_output: Any,
        evaluation_fn: callable,
        description: str = ""
    ):
        """Add a test case"""
        self.test_cases.append({
            "input": input_data,
            "expected": expected_output,
            "evaluator": evaluation_fn,
            "description": description
        })
    
    async def run(self, prompt_template: PromptTemplate) -> dict:
        """Run all tests"""
        
        results = []
        
        for test in self.test_cases:
            # Format prompt
            prompt = prompt_template.format(**test['input'])
            
            # Get response
            response = await llm_client.chat(prompt)
            
            # Evaluate
            score = test['evaluator'](response, test['expected'])
            
            results.append({
                "description": test['description'],
                "input": test['input'],
                "response": response,
                "expected": test['expected'],
                "score": score,
                "passed": score >= 0.8
            })
        
        self.results = results
        
        return {
            "test_suite": self.name,
            "total_tests": len(results),
            "passed": sum(1 for r in results if r['passed']),
            "average_score": sum(r['score'] for r in results) / len(results),
            "results": results
        }
    
    def report(self):
        """Generate test report"""
        print(f"\n{'='*60}")
        print(f"Test Suite: {self.name}")
        print(f"{'='*60}")
        
        for i, result in enumerate(self.results, 1):
            status = "✅ PASS" if result['passed'] else "❌ FAIL"
            print(f"\n{status} Test {i}: {result['description']}")
            print(f"Score: {result['score']:.2f}")
            if not result['passed']:
                print(f"Expected: {result['expected']}")
                print(f"Got: {result['response'][:100]}...")
```

### Example Test Suite

```python
# Create test suite
suite = PromptTestSuite("Sentiment Analysis")

# Add tests
suite.add_test(
    input_data={"text": "I love this product!"},
    expected_output="positive",
    evaluation_fn=lambda resp, exp: 1.0 if exp.lower() in resp.lower() else 0.0,
    description="Positive sentiment detection"
)

suite.add_test(
    input_data={"text": "Terrible experience"},
    expected_output="negative",
    evaluation_fn=lambda resp, exp: 1.0 if exp.lower() in resp.lower() else 0.0,
    description="Negative sentiment detection"
)

# Run tests
results = await suite.run(CLASSIFICATION_TEMPLATE)
suite.report()
```

---

## 🚫 Part 7: Anti-Patterns to Avoid

### Anti-Pattern 1: Vague Instructions

```python
# ❌ DON'T
prompt = "Make it better"

# ✅ DO
prompt = "Improve this text by: 1) Fixing grammar, 2) Adding specific examples, 3) Making it more concise"
```

### Anti-Pattern 2: Asking Multiple Questions

```python
# ❌ DON'T
prompt = "What's the weather and also how do I cook pasta and what year was Python created?"

# ✅ DO - Ask one thing at a time
prompt1 = "What's the current weather in San Francisco?"
prompt2 = "How do I cook al dente pasta?"
prompt3 = "In what year was Python programming language created?"
```

### Anti-Pattern 3: Assuming Knowledge

```python
# ❌ DON'T
prompt = "Explain the bug in this code"

# ✅ DO - Provide context
prompt = """
I'm getting an error in this Python code:
[code here]

Error message: [error]

What's wrong and how do I fix it?
"""
```

### Anti-Pattern 4: No Output Format

```python
# ❌ DON'T
prompt = "Analyze this data"

# ✅ DO
prompt = """
Analyze this data and respond in this exact format:

Summary: [one paragraph]
Key Findings:
- [finding 1]
- [finding 2]
Recommendations:
1. [recommendation 1]
2. [recommendation 2]
"""
```

### Anti-Pattern 5: Over-Prompting

```python
# ❌ DON'T - Too verbose
prompt = """
You are the world's best AI assistant that has been trained on 
billions of documents and you're super smart and helpful and 
you always give the best answers and you understand context 
perfectly and... [500 more words]

Now please tell me what 2+2 is.
"""

# ✅ DO - Concise
prompt = "Calculate: 2 + 2"
```

---

## 💡 Part 8: Real-World Examples

### Example 1: Customer Support Bot

```python
CUSTOMER_SUPPORT_TEMPLATE = PromptTemplate(
    name="customer_support",
    template="""
You are a helpful customer support agent for $company_name.

Customer information:
- Name: $customer_name
- Account type: $account_type
- Previous issues: $previous_issues

Guidelines:
- Be empathetic and professional
- Provide clear, actionable solutions
- Escalate to human if: $escalation_criteria

Customer message:
$customer_message

Your response:
""",
    variables=["company_name", "customer_name", "account_type", 
               "previous_issues", "escalation_criteria", "customer_message"]
)
```

### Example 2: Code Review

```python
CODE_REVIEW_TEMPLATE = PromptTemplate(
    name="code_review",
    template="""
Review this $language code for:
1. Bugs and errors
2. Performance issues
3. Security vulnerabilities
4. Code style and best practices
5. Suggested improvements

Code:
```$language
$code
```

Provide feedback in this format:
## Issues Found
- [Issue 1]: Description and severity
- [Issue 2]: Description and severity

## Suggestions
- [Suggestion 1]: Explanation and example
- [Suggestion 2]: Explanation and example

## Overall Assessment
[Summary and rating 1-10]
""",
    variables=["language", "code"]
)
```

### Example 3: Content Generation

```python
BLOG_POST_TEMPLATE = PromptTemplate(
    name="blog_post",
    template="""
Write a blog post about: $topic

Requirements:
- Target audience: $audience
- Tone: $tone
- Length: $word_count words
- SEO keywords: $keywords
- Include: $must_include

Structure:
1. Compelling headline
2. Introduction hook
3. 3-5 main sections with subheadings
4. Conclusion with call-to-action
5. Meta description (150 chars)

Blog post:
""",
    variables=["topic", "audience", "tone", "word_count", "keywords", "must_include"]
)
```

### Example 4: Data Analysis

```python
DATA_ANALYSIS_TEMPLATE = PromptTemplate(
    name="data_analysis",
    template="""
Analyze this dataset and provide insights:

Dataset: $dataset_name
Data:
$data

Analysis requirements:
- Find $num_insights key insights
- Identify trends and patterns
- Flag anomalies
- Provide recommendations

Output as JSON:
{
  "summary": "One paragraph overview",
  "insights": [
    {"insight": "...", "importance": "high|medium|low", "evidence": "..."}
  ],
  "trends": ["trend1", "trend2"],
  "anomalies": ["anomaly1", "anomaly2"],
  "recommendations": ["rec1", "rec2"]
}

Analysis:
""",
    variables=["dataset_name", "data", "num_insights"]
)
```

---

## 🎯 Part 9: Prompt Management System

### Centralized Prompt Registry

```python
# File: app/core/prompts/registry.py

from typing import Dict
from app.core.prompts.templates import PromptTemplate


class PromptRegistry:
    """Central registry for all prompts"""
    
    def __init__(self):
        self.prompts: Dict[str, PromptTemplate] = {}
        self.versions: Dict[str, list] = {}
    
    def register(
        self,
        template: PromptTemplate,
        version: str = "1.0"
    ):
        """Register a prompt template"""
        
        key = f"{template.name}_v{version}"
        self.prompts[key] = template
        
        if template.name not in self.versions:
            self.versions[template.name] = []
        self.versions[template.name].append(version)
    
    def get(
        self,
        name: str,
        version: str = "latest"
    ) -> PromptTemplate:
        """Get prompt template by name and version"""
        
        if version == "latest":
            versions = self.versions.get(name, [])
            if not versions:
                raise ValueError(f"Prompt '{name}' not found")
            version = versions[-1]
        
        key = f"{name}_v{version}"
        if key not in self.prompts:
            raise ValueError(f"Prompt '{name}' version {version} not found")
        
        return self.prompts[key]
    
    def list_prompts(self) -> list:
        """List all registered prompts"""
        return list(self.versions.keys())
    
    def list_versions(self, name: str) -> list:
        """List all versions of a prompt"""
        return self.versions.get(name, [])


# Global registry instance
prompt_registry = PromptRegistry()
```

---

## 📈 Part 10: Measuring Success

### Key Metrics

1. **Accuracy** - Does it give correct answers?
2. **Consistency** - Same input → Same output?
3. **Latency** - How fast does it respond?
4. **Cost** - Tokens used per request
5. **User Satisfaction** - Are users happy with results?

### Monitoring Dashboard

```python
class PromptMetrics:
    """Track prompt performance metrics"""
    
    def __init__(self):
        self.metrics = defaultdict(list)
    
    def log(
        self,
        prompt_name: str,
        tokens_used: int,
        latency_ms: float,
        success: bool,
        user_rating: Optional[int] = None
    ):
        """Log prompt execution metrics"""
        
        self.metrics[prompt_name].append({
            "timestamp": datetime.now(),
            "tokens": tokens_used,
            "latency_ms": latency_ms,
            "success": success,
            "user_rating": user_rating
        })
    
    def get_stats(self, prompt_name: str) -> dict:
        """Get statistics for a prompt"""
        
        data = self.metrics[prompt_name]
        if not data:
            return {}
        
        return {
            "total_uses": len(data),
            "avg_tokens": sum(d["tokens"] for d in data) / len(data),
            "avg_latency_ms": sum(d["latency_ms"] for d in data) / len(data),
            "success_rate": sum(1 for d in data if d["success"]) / len(data),
            "avg_rating": sum(d["user_rating"] for d in data if d["user_rating"]) / 
                         sum(1 for d in data if d["user_rating"])
        }
```

---

## 🚀 Summary

You've mastered prompt engineering! You now know:

✅ **Core principles** - Clarity, context, structure, examples, roles  
✅ **Essential techniques** - Zero-shot, few-shot, CoT, self-consistency, ReAct  
✅ **Template systems** - Reusable, versioned prompt templates  
✅ **Advanced patterns** - Chaining, optimization, constitutional AI, ToT  
✅ **Provider specifics** - Best practices for OpenAI, Anthropic, Ollama  
✅ **Testing & evaluation** - Comprehensive test suites and metrics  
✅ **Anti-patterns** - Common mistakes to avoid  
✅ **Real-world examples** - Production-ready prompts  
✅ **Management systems** - Registry, versioning, monitoring  

---

## 🎓 Next Steps

### Practice Resources
1. **Prompt Engineering Guide** - https://www.promptingguide.ai/
2. **OpenAI Cookbook** - https://github.com/openai/openai-cookbook
3. **Anthropic Prompt Library** - https://docs.anthropic.com/claude/prompt-library

### Advanced Topics
- **LangChain** - Framework for chaining prompts
- **Auto-GPT** - Autonomous AI agents
- **Prompt Compression** - Reduce token usage
- **Multi-Agent Systems** - Coordinate multiple LLMs

### In This Project
- Implement the template system in your FastAPI app
- Create prompt test suites for your use cases
- Build a prompt registry for version control
- Add monitoring to track prompt performance

---

## 📖 Related Guides

- [[Building a Chatbot]] - Apply these techniques to chatbots
- [[Adding RAG]] - Combine with retrieval for better context
- [[YOLO RAG Integration]] - Use prompts for vision descriptions
- [[Cost Optimization]] - Reduce token usage and costs
- [[Custom Providers]] - Create custom LLM integrations

---

## 💡 Key Takeaways

### The Prompt Engineering Mindset

1. **Be Specific** - Clear instructions get clear results
2. **Provide Context** - More relevant context = better understanding
3. **Show Examples** - Few-shot learning is powerful
4. **Structure Output** - Guide the format you want
5. **Iterate & Test** - Continuously improve your prompts
6. **Monitor Performance** - Track what works and what doesn't

### The 80/20 Rule

**80% of results come from:**
- Clear, specific instructions
- Relevant context
- Structured output format
- 2-3 good examples

**20% comes from:**
- Advanced techniques
- Fine-tuning
- Optimization loops
- Complex chains

Start simple, then optimize!

---

## 🔗 Quick Reference

### Prompt Checklist

Before deploying a prompt, check:

- [ ] Clear task description
- [ ] Relevant context provided
- [ ] Output format specified
- [ ] Examples included (if needed)
- [ ] Role/persona defined
- [ ] Edge cases handled
- [ ] Tested with real data
- [ ] Token usage optimized
- [ ] Error handling included
- [ ] Versioned and documented

### Common Patterns Quick Guide

```python
# Classification
prompt = f"Classify '{text}' as: {', '.join(categories)}\nClassification:"

# Extraction
prompt = f"Extract {fields} from: {text}\nJSON:"

# Summarization
prompt = f"Summarize in {n} sentences: {text}\nSummary:"

# Q&A
prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

# Generation
prompt = f"Generate {type} about {topic}. Requirements: {requirements}\n\nOutput:"

# Translation
prompt = f"Translate to {language}: {text}\n\nTranslation:"

# Reasoning
prompt = f"Solve step-by-step: {problem}\n\nStep 1:"
```

---

**Master prompt engineering and unlock the full potential of LLMs! 🎯🚀**
