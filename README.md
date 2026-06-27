# 🚀 Prompt Pipeline

A prompt engineering project that demonstrates how complex tasks can be solved using a **multi-stage LLM pipeline**. Instead of relying on a single prompt, the workflow decomposes a task into multiple stages, where each stage is responsible for understanding, reasoning, or generating outputs. Structured JSON is passed between stages, making the pipeline modular, transparent, and easy to debug.

This project was developed during the **Agentic AI Engineering Workshop** conducted by **TechVest AI**. The workshop focused on building reliable AI workflows using prompt engineering techniques such as role prompting, structured outputs, chain-of-thought reasoning, and prompt chaining—laying the foundation for agentic AI systems.

## ✨ Features

- Multi-stage prompt pipeline
- Structured JSON handoff between prompts
- Chain-of-Thought reasoning
- Role-based and goal-oriented prompting
- Graceful handling of invalid inputs

## 🛠️ Tech Stack

- Python
- OpenRouter API
- JSON
- Prompt Engineering

## 📂 Pipeline

```
Input
  ↓
Stage 1 → Extract Information
  ↓
Stage 2 → Reason & Decide
  ↓
Stage 3 → Generate Final Output
```

## ▶️ Run

```bash
git clone https://github.com/VinuthnaSabbani/prompt_pipeline.git
cd prompt_pipeline
pip install -r requirements.txt
python main.py
```

## 📚 Concepts Used

- Prompt Chaining
- Role Prompting
- Structured Output Prompting
- Chain-of-Thought Reasoning
- Goal-Oriented Prompting

## 👩‍💻 Author

**Vinuthna Sabbani**
