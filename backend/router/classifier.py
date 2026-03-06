# DRISHTI Router Brain
# Classifies user input and routes to the best specialized model

import re
from typing import Tuple

# Code detection patterns — strong signals for coding intent
CODE_PATTERNS = [
    r'\b(def |class |import |from .+ import|function |const |let |var |async |await )\b',
    r'```[\w]*\n',
    r'\b(bug|error|exception|traceback|syntax error|runtime error)\b',
    r'\b(python|javascript|typescript|java|c\+\+|rust|golang|react|django|fastapi|html|css|sql)\b',
    r'\b(write|create|build|make|generate|implement).{0,20}(code|function|script|program|app|api|website|bot)\b',
    r'\b(code|program|script|algorithm|debug|compile|syntax)\b',
]

# Math detection patterns
MATH_PATTERNS = [
    r'\b(solve|calculate|integral|derivative|matrix|equation|theorem|proof)\b',
    r'[\+\-\*\/\^=]+\s*[\d]+',
    r'\b(sin|cos|tan|log|sqrt|factorial|limit|summation)\b',
    r'\bx\s*[\^²³]\s*[=+\-]',  # x^2= or x²+
    r'\b(math|algebra|calculus|geometry|trigonometry|probability|statistics)\b',
]

# Search detection patterns — real-time / current information
SEARCH_PATTERNS = [
    r'\b(latest|recent|today|current|news|2024|2025|2026|right now)\b',
    r'\b(who is|what happened|search|look up|find out|google)\b',
    r'\b(price of|weather in|stock|score|result)\b',
    r'\b(what.{0,10}(happening|going on)|tell me about.{0,15}news)\b',
]

# Reasoning detection patterns
REASON_PATTERNS = [
    r'\b(why|explain step|analyze|compare|pros and cons|best way to|should i)\b',
    r'\b(logic|argument|philosophy|theory|hypothesis|implications)\b',
    r'\b(think through|reason about|consider|evaluate|assess)\b',
]

# Strong keyword triggers — if these appear, strongly push to that category
STRONG_TRIGGERS = {
    "coding": ["write code", "write a code", "python code", "javascript code", "code for",
                "debug this", "fix this code", "write a function", "create a script",
                "build a website", "html page", "api endpoint", "write program"],
    "math":   ["solve", "calculate", "integral", "derivative", "x^2", "x²",
                "equation", "proof", "math problem", "compute"],
    "search": ["latest news", "today's", "current price", "who won", "what happened today",
                "recent events", "search for", "look up", "weather today"],
}


def classify_query(user_message: str, has_image: bool = False) -> Tuple[str, float]:
    """
    Classify a user message and return (model_key, confidence_score).
    
    Returns one of: "coding", "reasoning", "math", "search", "vision", "general"
    """
    msg = user_message.lower()

    # Vision: if image is attached
    if has_image:
        return "vision", 1.0

    # Check strong triggers first — these override everything
    for model_key, triggers in STRONG_TRIGGERS.items():
        for trigger in triggers:
            if trigger in msg:
                return model_key, 0.9

    scores = {
        "coding": 0.0,
        "math": 0.0,
        "search": 0.0,
        "reasoning": 0.0,
    }

    # Score each category via regex patterns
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
        "coding":    ["code", "program", "function", "debug", "error", "python", "javascript",
                       "html", "css", "sql", "algorithm", "api", "backend", "frontend", "script"],
        "math":      ["math", "calculate", "equation", "integral", "derivative", "statistics",
                       "probability", "algebra", "geometry", "number", "formula"],
        "search":    ["search", "latest", "news", "today", "current", "recent", "who is",
                       "what is", "when", "where is", "find", "update"],
        "reasoning": ["why", "reason", "analyze", "logic", "think", "step by step",
                       "explain", "compare", "evaluate", "argue"],
    }
    for model_key, keywords in KEYWORD_BOOSTS.items():
        for keyword in keywords:
            if keyword in msg:
                scores[model_key] += 0.15

    # Find winner
    best = max(scores, key=scores.get)
    best_score = scores[best]

    # Lower threshold — even short messages should route if keywords match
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
