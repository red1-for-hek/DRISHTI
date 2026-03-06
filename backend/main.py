# DRISHTI Backend - FastAPI + WebSocket Streaming
# Development: HF Inference API (free, uses HF_TOKEN)
# Production:  HF Spaces ZeroGPU (free A100, always on, no token needed)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import json
import os
from typing import Optional, AsyncGenerator

from router.classifier import route
from search.web_search import search_and_gather, build_search_prompt
from models.config import DRISHTI_SYSTEM_PROMPT, HF_MODELS
from learning.conversation_store import save_turn, rate_turn, get_stats, export_for_finetuning

HF_TOKEN = os.getenv("HF_TOKEN")
HF_API_BASE = "https://api-inference.huggingface.co/models"
RUNNING_ON_HF_SPACES = os.getenv("SPACE_ID") is not None

app = FastAPI(title="DRISHTI AI Backend", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    conversation_history: list = []
    has_image: bool = False
    image_base64: Optional[str] = None
    search_mode: Optional[str] = None  # "normal" | "deep" | None (auto)


class RateRequest(BaseModel):
    turn_id: int
    rating: int  # 1=bad, 2=ok, 3=good


@app.get("/")
async def root():
    return {
        "status": "DRISHTI AI is running",
        "version": "1.0.0",
        "mode": "HuggingFace Spaces" if RUNNING_ON_HF_SPACES else "Development"
    }


@app.get("/health")
async def health():
    return {"status": "ok", "hf_token_set": bool(HF_TOKEN)}


@app.get("/stats")
async def stats():
    """Conversation statistics — how much DRISHTI has learned."""
    return get_stats()


@app.post("/rate")
async def rate_response(req: RateRequest):
    """User rates a response. Rated data is used for future fine-tuning."""
    rate_turn(req.turn_id, req.rating)
    return {"status": "rated", "turn_id": req.turn_id, "rating": req.rating}


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    routing = route(req.message, req.has_image)

    if routing["model_key"] == "search":
        search_data = await search_and_gather(req.message, mode=req.search_mode)
        prompt = build_search_prompt(req.message, search_data)
        messages = [{"role": "user", "content": prompt}]
        sources = search_data.get("sources", [])
    else:
        messages = _build_messages(req.message, req.conversation_history)
        sources = []

    hf_model_id = HF_MODELS[routing["model_key"]]
    response_text = await _call_hf_inference(hf_model_id, messages)

    # Auto-save conversation for self-improvement
    save_turn(
        session_id="api",
        user_message=req.message,
        assistant_message=response_text,
        model_used=hf_model_id,
        model_type=routing["model_key"]
    )

    return {
        "response": response_text,
        "model_used": hf_model_id,
        "model_type": routing["model_key"],
        "sources": sources,
    }


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """Streaming chat via WebSocket — real-time typewriter effect like ChatGPT."""
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            payload = json.loads(data)

            user_message = payload.get("message", "")
            history = payload.get("history", [])
            has_image = payload.get("has_image", False)
            search_mode = payload.get("search_mode", None)  # "normal" | "deep" | None

            routing = route(user_message, has_image)
            hf_model_id = HF_MODELS[routing["model_key"]]

            await websocket.send_json({
                "type": "routing",
                "model": routing["model_key"],
                "model_name": hf_model_id,
            })

            if routing["model_key"] == "search":
                actual_mode = search_mode or "auto"
                if actual_mode == "deep":
                    await websocket.send_json({"type": "status", "message": "Deep searching... analyzing multiple sources"})
                else:
                    await websocket.send_json({"type": "status", "message": "Searching the web..."})
                search_data = await search_and_gather(user_message, mode=search_mode)
                prompt = build_search_prompt(user_message, search_data)
                messages = [{"role": "user", "content": prompt}]
                await websocket.send_json({
                    "type": "sources",
                    "sources": search_data.get("sources", []),
                    "mode": search_data.get("mode", "normal"),
                    "pages_analyzed": search_data.get("pages_analyzed", 0),
                })
            else:
                messages = _build_messages(user_message, history)

            async for token in _stream_hf_inference(hf_model_id, messages):
                await websocket.send_json({"type": "token", "content": token})

            await websocket.send_json({"type": "done"})

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass


def _build_messages(user_message: str, history: list) -> list:
    messages = [{"role": "system", "content": DRISHTI_SYSTEM_PROMPT}]
    for turn in history[-10:]:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": user_message})
    return messages


async def _call_hf_inference(model_id: str, messages: list) -> str:
    """Call HuggingFace Inference API (free tier)."""
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "inputs": _messages_to_prompt(messages),
        "parameters": {"max_new_tokens": 2048, "temperature": 0.7, "return_full_text": False}
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(f"{HF_API_BASE}/{model_id}", headers=headers, json=payload)
        result = resp.json()
        if isinstance(result, list):
            return result[0].get("generated_text", "")
        return str(result)


async def _stream_hf_inference(model_id: str, messages: list) -> AsyncGenerator[str, None]:
    """Stream tokens from HuggingFace Inference API."""
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "inputs": _messages_to_prompt(messages),
        "parameters": {"max_new_tokens": 2048, "temperature": 0.7, "return_full_text": False},
        "stream": True
    }
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", f"{HF_API_BASE}/{model_id}", headers=headers, json=payload) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    try:
                        chunk = json.loads(line[5:].strip())
                        token = chunk.get("token", {}).get("text", "")
                        if token:
                            yield token
                    except Exception:
                        continue


def _messages_to_prompt(messages: list) -> str:
    """Convert messages to ChatML format prompt string."""
    prompt = ""
    for msg in messages:
        role, content = msg["role"], msg["content"]
        if role == "system":
            prompt += f"<|system|>\n{content}\n"
        elif role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
    prompt += "<|assistant|>\n"
    return prompt
