# DRISHTI Router Brain
# Classifies user input and routes to the best specialized model

import re
from typing import Tuple

# Code detection patterns
CODE_PATTERNS = [
    r'\b(def |class |import |from .+ import|function |const |let |var |async |await )\b',
    r'```[\w]*\n',
    r'\b(bug|error|exception|traceback|syntax error|runtime error)\b',
    r'\b(python|javascript|typescript|java|c\+\+|rust|golang|react|django|fastapi)\b',
]

# Math detection patterns  
MATH_PATTERNS = [
    r'\b(solve|calculate|integral|derivative|matrix|equation|theorem)\b',
    r'[\+\-\*\/\^=]+\s*[\d]+',
    r'\b(sin|cos|tan|log|sqrt|factorial)\b',
]

# Search detection patterns
SEARCH_PATTERNS = [
    r'\b(latest|recent|today|current|news|2024|2025|2026|who is|what happened)\b',
    r'\b(search|find information|look up|tell me about .+ news)\b',
]

# Reasoning detection patterns
REASON_PATTERNS = [
    r'\b(why|reason|explain step|analyze|compare|pros and cons|best way to|should i)\b',
    r'\b(logic|argument|philosophy|theory|hypothesis)\b',
]

def classify_query(user_message: str, has_image: bool = False) -> Tuple[str, float]:
    """
    Classify a user message and return (model_key, confidence_score).
    
    Returns one of: "coding", "reasoning", "math", "search", "vision", "general", "fast"
    """
    msg = user_message.lower()

    # Vision: if image is attached
    if has_image:
        return "vision", 1.0

    scores = {
        "coding": 0.0,
        "math": 0.0,
        "search": 0.0,
        "reasoning": 0.0,
    }

    # Score each category
    for pattern in CODE_PATTERNS:
        if re.search(pattern, user_message, re.IGNORECASE):
            scores["coding"] += 0.3

    for pattern in MATH_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["math"] += 0.3

    for pattern in SEARCH_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["search"] += 0.3

    for pattern in REASON_PATTERNS:
        if re.search(pattern, msg, re.IGNORECASE):
            scores["reasoning"] += 0.25

    # Keyword boost
    KEYWORD_BOOSTS = {
        "coding":    ["code", "program", "function", "debug", "error", "python", "javascript", "html", "css", "sql", "algorithm"],
        "math":      ["math", "calculate", "equation", "integral", "derivative", "statistics", "probability", "algebra"],
        "search":    ["search", "latest", "news", "today", "current", "recent", "who is", "what is", "when"],
        "reasoning": ["why", "how", "reason", "analyze", "logic", "think", "step", "solve", "problem"],
    }
    for model_key, keywords in KEYWORD_BOOSTS.items():
        for keyword in keywords:
            if keyword in msg:
                if model_key in scores:
                    scores[model_key] += 0.15

    # Find winner
    best = max(scores, key=scores.get)
    best_score = scores[best]

    # If no clear winner or very short message → general
    if best_score < 0.2 or len(user_message.split()) < 4:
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
