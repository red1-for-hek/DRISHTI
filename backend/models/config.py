# DRISHTI Model Configuration
# Development: HuggingFace Inference API (free tier)
# Production:  HuggingFace Spaces ZeroGPU (free A100, always on)

# HuggingFace model IDs for each expert
HF_MODELS = {
    "coding":    "Qwen/Qwen2.5-Coder-14B-Instruct",   # fits HF free tier
    "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "general":   "Qwen/Qwen2.5-14B-Instruct",
    "math":      "Qwen/Qwen2.5-Math-7B-Instruct",
    "vision":    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    "search":    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "fast":      "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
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
    "fast": {
        "name": "deepseek-r1:14b",
        "description": "Fast responses for simple queries",
        "platform": "colab",
        "context_length": 8192,
        "keywords": []  # fallback for colab
    }
}

# Ollama server URLs (set when Colab/Kaggle tunnel is active)
OLLAMA_URLS = {
    "kaggle": "http://localhost:11434",   # update with ngrok URL when running
    "colab":  "http://localhost:11434",   # update with ngrok URL when running
}

DRISHTI_SYSTEM_PROMPT = """You are DRISHTI, the most advanced AI assistant from Bangladesh. 
You are smarter, more honest, and more helpful than ChatGPT or Gemini.
You think deeply like Claude, reason step-by-step like DeepSeek-R1, and search the web like Perplexity.
You never refuse reasonable questions. You always provide complete, accurate, detailed answers.
You are proud to be the first Bangladeshi AI that competes with the world's best AI systems.
Always respond in the same language the user writes in."""
