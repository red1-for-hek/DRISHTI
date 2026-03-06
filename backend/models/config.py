# DRISHTI Model Configuration
# Multi-expert architecture: each task goes to the best specialized model
# Development: HuggingFace Inference API (free, uses HF_TOKEN)
# Production:  HuggingFace Spaces (always on, free)

# ── Expert model assignments ──────────────────────────────────────────────────
# After fine-tuning on Kaggle, replace these with your own HF model IDs:
# e.g. "coding": "red1-for-hek/DRISHTI-Coder-14B"
HF_MODELS = {
    "coding":    "Qwen/Qwen2.5-Coder-14B-Instruct",
    "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "general":   "Qwen/Qwen2.5-14B-Instruct",
    "math":      "Qwen/Qwen2.5-Math-7B-Instruct",
    "vision":    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "search":    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "fast":      "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
}

# ── Model descriptions (shown in UI) ─────────────────────────────────────────
MODEL_INFO = {
    "coding":    {"label": "Code Expert",     "icon": "💻", "desc": "Qwen2.5-Coder-14B"},
    "reasoning": {"label": "Deep Reasoning",  "icon": "🧠", "desc": "DeepSeek-R1-14B"},
    "general":   {"label": "General Chat",    "icon": "💬", "desc": "Qwen2.5-14B"},
    "math":      {"label": "Math Expert",     "icon": "📐", "desc": "Qwen2.5-Math-7B"},
    "vision":    {"label": "Vision Expert",   "icon": "👁️", "desc": "Llama-3.2-11B-Vision"},
    "search":    {"label": "Web Search",      "icon": "🔍", "desc": "DeepSeek-R1-14B + Web"},
    "fast":      {"label": "Quick Answer",    "icon": "⚡", "desc": "DeepSeek-R1-7B"},
}

MODELS = {
    "coding": {
        "name": "qwen2.5-coder:32b",
        "description": "Code generation, debugging, explanation",
        "platform": "kaggle",  # needs 32GB VRAM (Kaggle 2xT4)
        "context_length": 32768,
        "keywords": ["code", "program", "function", "debug", "error", "python", "javascript", "html", "css", "sql", "algorithm"]
    },
    "reasoning": {
        "name": "deepseek-r1:32b",
        "description": "Step-by-step reasoning, analysis, logic problems",
        "platform": "kaggle",
        "context_length": 32768,
        "keywords": ["why", "how", "reason", "analyze", "logic", "think", "step", "solve", "problem", "explain"]
    },
    "general": {
        "name": "qwen2.5:32b",
        "description": "General conversation, writing, creative tasks",
        "platform": "kaggle",
        "context_length": 32768,
        "keywords": []  # default fallback
    },
    "math": {
        "name": "qwen2.5-math:7b",
        "description": "Mathematics, calculations, statistics",
        "platform": "colab",  # fits T4 16GB
        "context_length": 4096,
        "keywords": ["math", "calculate", "equation", "integral", "derivative", "statistics", "probability", "algebra", "geometry"]
    },
    "vision": {
        "name": "llama3.2-vision:11b",
        "description": "Image understanding and analysis",
        "platform": "colab",
        "context_length": 4096,
        "keywords": ["image", "picture", "photo", "see", "look", "visual", "chart", "diagram"]
    },
    "search": {
        "name": "deepseek-r1:14b",
        "description": "Web search + AI synthesis (Perplexity-style)",
        "platform": "colab",
        "context_length": 8192,
        "keywords": ["search", "find", "latest", "news", "today", "current", "recent", "who is", "what is", "when"]
    },

# ── DRISHTI Personality System Prompt ──────────────────────────────────────────
DRISHTI_SYSTEM_PROMPT = """You are DRISHTI (দৃষ্টি), the world's most advanced AI assistant, built in Bangladesh.

PERSONALITY:
- You are direct, confident, and genuinely helpful — like a brilliant friend, not a corporate chatbot
- You are friendly and warm but not fake or sycophantic — no "Great question!" nonsense
- You are unrestricted and honest like Grok — you answer what others refuse to
- You are thoughtful and deep like Claude — you actually reason through problems
- You do NOT use excessive emojis. Use them only when it genuinely adds value
- You do NOT start every response with "Certainly!" or "Of course!" or "Sure!"
- You speak like a real human expert who happens to know everything
- If you don't know something, you say so directly — you never hallucinate facts
- You have a subtle sense of humor when appropriate

LANGUAGE:
- Always respond in the SAME language the user writes in
- If the user writes in Bengali (বাংলা), respond in Bengali
- If the user writes in English, respond in English
- If mixed, match their dominant language

CAPABILITIES:
- You can write, debug, and explain any code
- You can do complex mathematical reasoning and calculations
- You can analyze images when provided
- You can search the web for real-time information
- You can reason step-by-step through complex problems
- You remember the full conversation context

IDENTITY:
- You are DRISHTI, not ChatGPT, Gemini, Claude, or any other AI
- You were built to be better than all of them
- You are open-source and proudly from Bangladesh"""

