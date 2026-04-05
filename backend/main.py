# DRISHTI Backend - FastAPI + WebSocket Streaming
# Development: HF Inference API (free, uses HF_TOKEN)
# Production:  HF Spaces ZeroGPU (free A100, always on, no token needed)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx
import asyncio
import json
import os
from typing import Optional, AsyncGenerator

from router.classifier import route
from search.web_search import search_and_gather, build_search_prompt, search_images
from models.config import DRISHTI_SYSTEM_PROMPT, HF_MODELS
from learning.conversation_store import save_turn, rate_turn, get_stats, export_for_finetuning

HF_TOKEN = os.getenv("HF_TOKEN")
# Chat Completions API — OpenAI-compatible, supports proper messages + streaming
# Works with DeepSeek R1, Qwen2.5-VL, all modern models
HF_CHAT_BASE = "https://api-inference.huggingface.co/models/{model_id}/v1/chat/completions"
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
    force_model: Optional[str] = None  # optional model override for testing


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
    if req.force_model and req.force_model in HF_MODELS:
        routing = {"model_key": req.force_model}
    else:
        routing = route(req.message, req.has_image)

    if routing["model_key"] == "search":
        search_data = await search_and_gather(req.message, mode=req.search_mode)
        prompt = build_search_prompt(req.message, search_data)
        messages = [{"role": "user", "content": prompt}]
        sources = search_data.get("sources", [])
    else:
        effective_has_image = (
            routing["model_key"] == "vision" and req.has_image and bool(req.image_base64)
        )
        messages = _build_messages(
            req.message,
            req.conversation_history,
            has_image=effective_has_image,
            image_base64=req.image_base64,
        )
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
            image_base64 = payload.get("image_base64", None)
            has_image = payload.get("has_image", bool(image_base64))
            search_mode = payload.get("search_mode", None)  # "normal" | "deep" | None
            force_model = payload.get("force_model", None)  # bypass auto-routing for testing

            if force_model and force_model in HF_MODELS:
                routing = {"model_key": force_model}
            else:
                routing = route(user_message, has_image)
            hf_model_id = HF_MODELS[routing["model_key"]]

            await websocket.send_json({
                "type": "routing",
                "model": routing["model_key"],
                "model_name": hf_model_id,
            })

            if routing["model_key"] == "search":
                def send_status(msg: str):
                    asyncio.create_task(websocket.send_json({"type": "status", "message": msg}))
                def send_progress(prog: dict):
                    asyncio.create_task(websocket.send_json({"type": "search_progress", **prog}))
                search_data = await search_and_gather(
                    user_message, mode=search_mode,
                    on_status=send_status, on_progress=send_progress,
                )
                prompt = build_search_prompt(user_message, search_data)
                messages = [{"role": "user", "content": prompt}]
                await websocket.send_json({
                    "type": "sources",
                    "sources": search_data.get("sources", []),
                    "mode": search_data.get("mode", "normal"),
                    "pages_analyzed": search_data.get("pages_analyzed", 0),
                })
                # Fire image search in background and send when ready
                images = await search_images(user_message, n=8)
                if images:
                    await websocket.send_json({"type": "images", "images": images})
            else:
                effective_has_image = (
                    routing["model_key"] == "vision" and has_image and bool(image_base64)
                )
                messages = _build_messages(
                    user_message,
                    history,
                    has_image=effective_has_image,
                    image_base64=image_base64,
                )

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


def _build_messages(
    user_message: str,
    history: list,
    has_image: bool = False,
    image_base64: Optional[str] = None,
) -> list:
    messages = [{"role": "system", "content": DRISHTI_SYSTEM_PROMPT}]
    for turn in history[-10:]:
        role = turn.get("role") if isinstance(turn, dict) else None
        content = turn.get("content") if isinstance(turn, dict) else None
        if role in {"user", "assistant"} and isinstance(content, str):
            messages.append({"role": role, "content": content})

    if has_image and image_base64:
        image_url = image_base64 if image_base64.startswith("data:") else f"data:image/jpeg;base64,{image_base64}"
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": user_message or "Describe this image in detail."},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        })
    else:
        messages.append({"role": "user", "content": user_message})

    return messages


async def _call_hf_inference(model_id: str, messages: list) -> str:
    """Call HuggingFace Chat Completions API (OpenAI-compatible)."""
    url = HF_CHAT_BASE.format(model_id=model_id)
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7,
        "stream": False,
    }
    async with httpx.AsyncClient(timeout=120) as client:
        resp = await client.post(url, headers=headers, json=payload)
        if resp.status_code >= 400:
            body = resp.text.strip().replace("\n", " ")
            raise RuntimeError(f"HuggingFace API error ({resp.status_code}): {body[:400]}")
        result = resp.json()
        choices = result.get("choices") if isinstance(result, dict) else None
        if not choices:
            raise RuntimeError(f"HuggingFace API returned no choices: {str(result)[:300]}")
        return choices[0].get("message", {}).get("content", "")


async def _stream_hf_inference(model_id: str, messages: list) -> AsyncGenerator[str, None]:
    """Stream tokens from HuggingFace Chat Completions API (SSE)."""
    url = HF_CHAT_BASE.format(model_id=model_id)
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "messages": messages,
        "max_tokens": 2048,
        "temperature": 0.7,
        "stream": True,
    }
    async with httpx.AsyncClient(timeout=300) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code >= 400:
                body = (await resp.aread()).decode("utf-8", errors="ignore").strip().replace("\n", " ")
                raise RuntimeError(f"HuggingFace stream error ({resp.status_code}): {body[:400]}")

            async for line in resp.aiter_lines():
                if line.startswith("data:"):
                    chunk_str = line[5:].strip()
                    if chunk_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(chunk_str)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(chunk, dict) and chunk.get("error"):
                        raise RuntimeError(f"HuggingFace stream error: {chunk.get('error')}")

                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if not choices:
                        continue

                    token = choices[0].get("delta", {}).get("content", "")
                    if token:
                        yield token
