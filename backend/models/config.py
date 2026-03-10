# DRISHTI Model Configuration
# Multi-expert architecture: each task goes to the best specialized model
# Development: HuggingFace Inference API (free, uses HF_TOKEN)
# Production:  HuggingFace Spaces (always on, free)

# ── Expert model assignments ──────────────────────────────────────────────────
# DRISHTI-branded names (red1-for-hek HF account):
#   coding    → drishti-coder-x1      (base: Qwen2.5-Coder-32B-Instruct)
#   reasoning → drishti-red1-s1       (base: DeepSeek-R1-Distill-Qwen-70B)
#   general   → drishti-ilm-x1        (base: Qwen2.5-72B-Instruct)
#   vision    → drishti-vision-x1     (base: Qwen2.5-VL-72B-Instruct)
#   search    → drishti-smart-x1      (base: DeepSeek-V3-0324)
#   thinking  → drishti-think-x1      (base: QwQ-32B)
#   fast      → drishti-fast-red1     (base: Qwen2.5-7B-Instruct)
#
# NOTE: Math has NO dedicated model. Simple math → thinking (QwQ-32B CoT),
#       heavy math (proofs, integrals) → reasoning (R1-70B deep think).
#       General, thinking, reasoning are all strong at math.
#
# HOW TO SWITCH: Run notebooks/08_upload_base_models_to_hf.py on Kaggle, then
# uncomment the red1-for-hek/* lines below.

HF_MODELS = {
    # ── Currently: original HF repos (served free via HF Inference API) ──────

    # Best open-source coder — 32B beats GPT-4o on HumanEval
    "coding":    "Qwen/Qwen2.5-Coder-32B-Instruct",
    # "coding":  "red1-for-hek/drishti-coder-x1",

    # DeepSeek R1 70B — deep thinking, hard proofs, complex logic + heavy math
    "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Qwen-70B",
    # "reasoning": "red1-for-hek/drishti-red1-s1",

    # Qwen 72B — Claude-3-Sonnet level, best for general chat + everyday math
    "general":   "Qwen/Qwen2.5-72B-Instruct",
    # "general": "red1-for-hek/drishti-ilm-x1",

    # Qwen2.5-VL 72B — best open-source vision-language model (72B params)
    # Handles image analysis, charts, diagrams, screenshots perfectly
    "vision":    "Qwen/Qwen2.5-VL-72B-Instruct",
    # "vision":  "red1-for-hek/drishti-vision-x1",

    # DeepSeek V3 (685B MoE) — best for search synthesis + web queries
    "search":    "deepseek-ai/DeepSeek-V3-0324",
    # "search":  "deepseek-ai/DeepSeek-V3-0324",  ← too large to copy, keep original

    # QwQ-32B — fast chain-of-thought: shows thinking for ~10s, not 60s
    # Handles step-by-step math, calculations, moderate reasoning
    "thinking":  "Qwen/QwQ-32B",
    # "thinking": "red1-for-hek/drishti-think-x1",

    # Qwen2.5-7B — lightning fast, zero latency for greetings & simple queries
    "fast":      "Qwen/Qwen2.5-7B-Instruct",
    # "fast":    "red1-for-hek/drishti-fast-red1",
}

# ── Model descriptions (shown in UI) ─────────────────────────────────────────
MODEL_INFO = {
    "coding":    {"label": "DRISHTI Coder",    "icon": "💻", "desc": "drishti-coder-x1"},
    "reasoning": {"label": "DRISHTI Reason",   "icon": "🧠", "desc": "drishti-red1-s1"},
    "general":   {"label": "DRISHTI ILM",      "icon": "💬", "desc": "drishti-ilm-x1"},
    "vision":    {"label": "DRISHTI Vision",   "icon": "👁️", "desc": "drishti-vision-x1"},
    "search":    {"label": "DRISHTI Search",   "icon": "🔍", "desc": "drishti-smart-x1"},
    "thinking":  {"label": "DRISHTI Think",    "icon": "💡", "desc": "drishti-think-x1"},
    "fast":      {"label": "DRISHTI Flash",    "icon": "⚡", "desc": "drishti-fast-red1"},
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

