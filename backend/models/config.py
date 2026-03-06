# DRISHTI Model Configuration
# Multi-expert architecture: each task goes to the best specialized model
# Development: HuggingFace Inference API (free, uses HF_TOKEN)
# Production:  HuggingFace Spaces (always on, free)

# ── Expert model assignments ──────────────────────────────────────────────────
# DRISHTI-branded models. Currently pointing to base models.
# After fine-tuning on Kaggle, these will point to red1-for-hek/drishti-*
#
# NAMING CONVENTION:
#   coding    → drishti-coder-x1-14B
#   reasoning → drishti-red1-s1
#   general   → drishti-ilm-x1  (merged: general + fast)
#   math      → drishti-analyze-x1-7B
#   vision    → drishti-vision-x1-11B
#   search    → drishti-smart-x1-search
#
# HOW TO SWITCH: After running 06_model_factory.py on Kaggle for each target,
# replace the value with "red1-for-hek/drishti-coder-x1-14B" etc.

HF_MODELS = {
    # BEFORE fine-tuning: base models (free HF Inference API)
    # AFTER fine-tuning:  uncomment the red1-for-hek lines
    "coding":    "Qwen/Qwen2.5-Coder-14B-Instruct",
    # "coding":  "red1-for-hek/drishti-coder-x1-14B",

    "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    # "reasoning": "red1-for-hek/drishti-red1-s1",

    "general":   "Qwen/Qwen2.5-14B-Instruct",
    # "general": "red1-for-hek/drishti-ilm-x1",

    "math":      "Qwen/Qwen2.5-Math-7B-Instruct",
    # "math":    "red1-for-hek/drishti-analyze-x1-7B",

    "vision":    "meta-llama/Llama-3.2-11B-Vision-Instruct",
    # "vision":  "red1-for-hek/drishti-vision-x1-11B",

    "search":    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    # "search":  "red1-for-hek/drishti-smart-x1-search",
}

# ── Model descriptions (shown in UI) ─────────────────────────────────────────
MODEL_INFO = {
    "coding":    {"label": "DRISHTI Coder",     "icon": "💻", "desc": "drishti-coder-x1-14B"},
    "reasoning": {"label": "DRISHTI Reason",    "icon": "🧠", "desc": "drishti-red1-s1"},
    "general":   {"label": "DRISHTI ILM",       "icon": "💬", "desc": "drishti-ilm-x1"},
    "math":      {"label": "DRISHTI Analyze",   "icon": "📐", "desc": "drishti-analyze-x1-7B"},
    "vision":    {"label": "DRISHTI Vision",    "icon": "👁️", "desc": "drishti-vision-x1-11B"},
    "search":    {"label": "DRISHTI Search",    "icon": "🔍", "desc": "drishti-smart-x1-search"},
}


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
- Always respond in the SAME language the user writes in but main language as English. You can understand and respond in Bengali (বাংলা) and English.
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

