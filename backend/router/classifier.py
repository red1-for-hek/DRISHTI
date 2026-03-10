# DRISHTI Router Brain
# Classifies user input and routes to the best specialized model
# 7 routes: coding, reasoning, thinking, general, vision, search, fast
# Math has NO dedicated route: heavy math → reasoning, light math → thinking

import re
from typing import Tuple

# Code detection patterns
CODE_PATTERNS = [
    r'\b(def |class |import |from .+ import|function |const |let |var |async |await )\b',
    r'```[\w]*\n',
    r'\b(bug|error|exception|traceback|syntax error|runtime error)\b',
    r'\b(python|javascript|typescript|java|c\+\+|rust|golang|react|django|fastapi|html|css|sql)\b',
    r'\b(write|create|build|make|generate|implement).{0,20}(code|function|script|program|app|api|website|bot)\b',
    r'\b(code|program|script|algorithm|debug|compile|syntax)\b',
]

# Heavy math → reasoning (R1-70B): formal proofs, advanced topics
HEAVY_MATH_PATTERNS = [
    r'\b(differential equation|fourier|laplace|eigenvalues?|eigenvectors?|eigenvector)\b',
    r'\b(theorem|proof|prove|lemma|corollary|axiom)\b',
    r'\b(matrix determinant|linear algebra|abstract algebra|topology|real analysis)\b',
    r'\b(convergence|divergence|limit as|sum from|partial derivative)\b',
]

# Light math → thinking (QwQ-32B): integrals, derivatives, calculations, equations
LIGHT_MATH_PATTERNS = [
    r'\b(integral|derivative|solve|calculate|compute|evaluate|simplify)\b',
    r'[\+\-\*\/\^=]+\s*[\d]+',
    r'\b(sin|cos|tan|log|sqrt|factorial|summation)\b',
    r'\bx\s*[\^²³]\s*[=+\-]',
    r'\b(math|algebra|calculus|geometry|trigonometry|probability|statistics|equation)\b',
]

# Search patterns — real-time / current info
SEARCH_PATTERNS = [
    r'\b(latest|recent|today|current|news|2024|2025|2026|right now)\b',
    r'\b(who is|what happened|search|look up|find out|google)\b',
    r'\b(price of|weather in|stock|score|result)\b',
    r'\b(what.{0,10}(happening|going on)|tell me about.{0,15}news)\b',
]

# Explicit thinking/CoT request → thinking (QwQ-32B)
THINK_PATTERNS = [
    r'\b(think step by step|step by step|think through|chain of thought|cot)\b',
    r'\b(reason through|walk me through|break it down|work through)\b',
    r'\b(think carefully|think hard|think deeply|reason carefully)\b',
    r'\b(let.{0,5}think|let.{0,5}reason|how would you approach)\b',
]

# Reasoning patterns → reasoning (R1-70B)
REASON_PATTERNS = [
    r'\b(why|explain|analyze|compare|pros and cons|best way to|should i)\b',
    r'\b(logic|argument|philosophy|theory|hypothesis|implications)\b',
    r'\b(think through|reason about|consider|evaluate|assess)\b',
]

# General knowledge patterns → general (Qwen 72B)
GENERAL_PATTERNS = [
    r'\b(what is|what are|how does|how do|how to|tell me about|explain me|describe)\b',
]

# Fast/simple — greetings, acks, identity
FAST_PATTERNS = [
    r'^(hi|hello|hey|sup|yo|wassup|greetings|howdy)\b',
    r'^(good (morning|afternoon|evening|night))\b',
    r'\b(who are you|what are you|your name|what is drishti|how are you|what can you do)\b',
    r'^.{0,40}(thanks|thank you|ok|okay|great|cool|nice|got it|understood|perfect)[!\.\?]?$',
]

# Hard keyword overrides
STRONG_TRIGGERS = {
    "coding": ["write code", "write a code", "python code", "javascript code", "code for",
               "debug this", "fix this code", "write a function", "create a script",
               "build a website", "html page", "api endpoint", "write program"],
    "search": ["latest news", "today's", "current price", "who won", "what happened today",
               "recent events", "search for", "look up", "weather today"],
}


def classify_query(user_message: str, has_image: bool = False) -> Tuple[str, float]:
    """
    Classify a user message and return (model_key, confidence_score).
    Routes: coding | reasoning | thinking | general | vision | search | fast
    """
    msg = user_message.lower()

    # Vision: image attached
    if has_image:
        return "vision", 1.0

    # Fast: greetings, acks, identity questions
    for pattern in FAST_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            return "fast", 0.95

    # Explicit CoT/thinking request
    for pattern in THINK_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            return "thinking", 0.92

    # Heavy math → deep reasoning
    for pattern in HEAVY_MATH_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            return "reasoning", 0.88

    # Light math → fast CoT (QwQ-32B)
    light_math_hits = sum(1 for p in LIGHT_MATH_PATTERNS if re.search(p, msg, re.IGNORECASE))
    if light_math_hits >= 2:
        return "thinking", 0.82
    if light_math_hits == 1 and len(msg.split()) <= 12:
        return "thinking", 0.75

    # Very short + no signals → fast (only truly trivial, <= 3 words)
    if len(msg.split()) <= 3 and not any(
        re.search(p, user_message, re.IGNORECASE)
        for p in CODE_PATTERNS + LIGHT_MATH_PATTERNS + SEARCH_PATTERNS + REASON_PATTERNS + GENERAL_PATTERNS
    ):
        return "fast", 0.8

    # Hard keyword override
    for model_key, triggers in STRONG_TRIGGERS.items():
        for trigger in triggers:
            if trigger in msg:
                return model_key, 0.9

    # Scored fallback
    scores = {"coding": 0.0, "search": 0.0, "reasoning": 0.0, "general": 0.0}

    for pattern in CODE_PATTERNS:
        if re.search(pattern, user_message, re.IGNORECASE):
            scores["coding"] += 0.3

    for pattern in SEARCH_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["search"] += 0.3

    for pattern in REASON_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["reasoning"] += 0.25

    for pattern in GENERAL_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["general"] += 0.2

    KEYWORD_BOOSTS = {
        "coding":    ["code", "program", "function", "debug", "error", "python", "javascript",
                      "html", "css", "sql", "algorithm", "api", "backend", "frontend", "script"],
        "search":    ["search", "latest", "news", "today", "current", "recent",
                      "when", "where is", "find", "update"],
        "reasoning": ["why", "reason", "analyze", "logic", "think", "explain",
                      "compare", "evaluate", "argue"],
        "general":   ["what", "how", "tell", "describe", "define", "meaning", "difference"],
    }
    for model_key, keywords in KEYWORD_BOOSTS.items():
        for keyword in keywords:
            if keyword in msg:
                scores[model_key] += 0.15

    best = max(scores, key=scores.get)
    best_score = scores[best]

    if best_score < 0.15:
        return "general", 0.5

    return best, min(best_score, 1.0)


def route(user_message: str, has_image: bool = False) -> dict:
    """Full routing decision with metadata."""
    from models.config import HF_MODELS, MODEL_INFO
    model_key, confidence = classify_query(user_message, has_image)
    info = MODEL_INFO.get(model_key, {})
    return {
        "model_key": model_key,
        "model_name": HF_MODELS[model_key],
        "label": info.get("label", model_key),
        "confidence": confidence,
    }
