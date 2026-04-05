# DRISHTI Backend - FastAPI + WebSocket Streaming
# Development: HF Inference API (free, uses HF_TOKEN)
# Production:  HF Spaces ZeroGPU (free A100, always on, no token needed)

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import httpx
import asyncio
import json
import os
import base64
import binascii
from uuid import uuid4
from typing import Optional, AsyncGenerator

from router.classifier import route
from search.web_search import search_and_gather, build_search_prompt, search_images
from models.config import DRISHTI_SYSTEM_PROMPT, HF_MODELS
from learning.conversation_store import (
    save_turn,
    rate_turn,
    get_stats,
    export_for_finetuning,
    build_context_memory,
)

HF_TOKEN = os.getenv("HF_TOKEN")
# Chat Completions API — OpenAI-compatible, supports proper messages + streaming
# Works with DeepSeek R1, Qwen2.5-VL, all modern models
HF_CHAT_URL = "https://router.huggingface.co/v1/chat/completions"
RUNNING_ON_HF_SPACES = os.getenv("SPACE_ID") is not None
HF_UPLOAD_DATASET = os.getenv("DRISHTI_UPLOAD_DATASET", "red1-for-hek/drishti-temp-uploads")

# Runtime fallbacks for immediate testing on providers currently enabled for this HF token.
# These are only used as serving backends; router/model keys remain unchanged in the UI.
HF_RUNTIME_FALLBACKS = {
    "fast": "Qwen/Qwen2.5-7B-Instruct",
    "general": "meta-llama/Llama-3.1-8B-Instruct",
    "coding": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "reasoning": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
    "thinking": "meta-llama/Llama-3.1-8B-Instruct",
    "search": "Qwen/Qwen2.5-7B-Instruct",
    "vision": "google/gemma-3-27b-it",
}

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
    session_id: Optional[str] = None
    conversation_history: list = Field(default_factory=list)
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


def _runtime_model_for_key(model_key: str) -> str:
    """Resolve actual runtime model for a logical route key."""
    return HF_RUNTIME_FALLBACKS.get(model_key, HF_MODELS[model_key])


def _is_vision_image_error(err: str) -> bool:
    lowered = err.lower()
    return (
        "cannot identify image file" in lowered
        or "broken data stream when reading image file" in lowered
        or "non-base64 digit" in lowered
    )


def _vision_upload_fallback_message() -> str:
    return (
        "I received your image upload, but the currently available Hugging Face vision provider "
        "in this runtime cannot reliably decode direct uploaded files. "
        "Please test vision using a public image URL for now (paste it in your prompt), "
        "or run the backend on a public host where uploaded images can be served by URL."
    )


def _ensure_search_sources_section(answer: str, sources: list) -> str:
    """Ensure search responses include a concrete source list with URLs."""
    if not sources:
        return answer

    text = (answer or "").strip()
    if not text:
        text = "I could not synthesize a final answer, but here are relevant sources."

    lowered = text.lower()
    has_sources_header = ("sources" in lowered) or ("references" in lowered)
    has_url = ("http://" in text) or ("https://" in text)
    if has_sources_header and has_url:
        return text

    lines = [text, "", "Sources:"]
    for i, src in enumerate(sources[:8], start=1):
        title = (src.get("title") or src.get("domain") or f"Source {i}").strip()
        domain = (src.get("domain") or "").strip()
        url = (src.get("url") or "").strip()
        if not url:
            continue
        label = f"{title} ({domain})" if domain else title
        lines.append(f"[{i}] {label} - {url}")

    return "\n".join(lines).strip()


async def _ensure_public_image_url(image_value: Optional[str]) -> Optional[str]:
    """
    HF router providers often require public image URLs (data URLs can fail).
    For testing, upload data-url images to a HuggingFace dataset repo and return a public URL.
    """
    if not image_value:
        return None

    if image_value.startswith("http://") or image_value.startswith("https://"):
        return image_value

    if not image_value.startswith("data:image/"):
        return image_value

    # In local mode, keep data URL (no costly upload attempt); fallback handling covers provider limits.
    if not RUNNING_ON_HF_SPACES:
        return image_value

    try:
        header, b64_data = image_value.split(",", 1)
        if not header.endswith(";base64"):
            return image_value

        mime_type = header.split(";")[0].replace("data:", "", 1)
        ext = mime_type.split("/")[-1].split("+")[0] or "png"
        raw = base64.b64decode(b64_data, validate=True)

        if not HF_TOKEN:
            return image_value

        # Lazy import so service still boots even if dependency is temporarily absent.
        from huggingface_hub import HfApi

        api = HfApi(token=HF_TOKEN)
        path_in_repo = f"vision-uploads/{uuid4().hex}.{ext}"

        await asyncio.to_thread(
            api.create_repo,
            HF_UPLOAD_DATASET,
            repo_type="dataset",
            exist_ok=True,
            private=False,
        )
        await asyncio.to_thread(
            api.upload_file,
            path_or_fileobj=raw,
            path_in_repo=path_in_repo,
            repo_id=HF_UPLOAD_DATASET,
            repo_type="dataset",
            commit_message="Upload temporary vision test image",
        )

        return f"https://huggingface.co/datasets/{HF_UPLOAD_DATASET}/resolve/main/{path_in_repo}?download=1"
    except (ValueError, binascii.Error):
        return image_value
    except Exception:
        return image_value

    return image_value


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    session_id = (req.session_id or "").strip() or f"api_{uuid4().hex}"

    if req.force_model and req.force_model in HF_MODELS:
        routing = {"model_key": req.force_model}
    else:
        routing = route(req.message, req.has_image)

    selected_model_id = HF_MODELS[routing["model_key"]]
    runtime_model_id = _runtime_model_for_key(routing["model_key"])
    memory_context = build_context_memory(session_id, req.message)

    if routing["model_key"] == "search":
        search_data = await search_and_gather(req.message, mode=req.search_mode)
        prompt = build_search_prompt(req.message, search_data)
        messages = []
        if memory_context:
            messages.append({
                "role": "system",
                "content": (
                    "Session memory from earlier conversation turns. "
                    "Use when relevant; prioritize the current query.\n\n"
                    + memory_context
                ),
            })
        messages.append({"role": "user", "content": prompt})
        sources = search_data.get("sources", [])
    else:
        effective_has_image = (
            routing["model_key"] == "vision" and req.has_image and bool(req.image_base64)
        )
        image_for_model = await _ensure_public_image_url(req.image_base64) if effective_has_image else None
        messages = _build_messages(
            req.message,
            req.conversation_history,
            has_image=effective_has_image,
            image_base64=image_for_model,
            memory_context=memory_context,
        )
        sources = []

    try:
        response_text = await _call_hf_inference(runtime_model_id, messages)
    except RuntimeError as e:
        if routing["model_key"] == "vision" and _is_vision_image_error(str(e)):
            response_text = _vision_upload_fallback_message()
        else:
            raise
    except Exception:
        if routing["model_key"] == "vision":
            response_text = _vision_upload_fallback_message()
        else:
            raise

    if routing["model_key"] == "search":
        response_text = _ensure_search_sources_section(response_text, sources)

    # Auto-save conversation for self-improvement
    save_turn(
        session_id=session_id,
        user_message=req.message,
        assistant_message=response_text,
        model_used=runtime_model_id,
        model_type=routing["model_key"]
    )

    return {
        "response": response_text,
        "session_id": session_id,
        "model_used": selected_model_id,
        "runtime_model_used": runtime_model_id,
        "model_type": routing["model_key"],
        "sources": sources,
    }


@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """Streaming chat via WebSocket — real-time typewriter effect like ChatGPT."""
    await websocket.accept()
    connection_session_id = f"ws_{uuid4().hex}"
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
            session_id = (payload.get("session_id", "") or "").strip() or connection_session_id

            if force_model and force_model in HF_MODELS:
                routing = {"model_key": force_model}
            else:
                routing = route(user_message, has_image)
            selected_model_id = HF_MODELS[routing["model_key"]]
            runtime_model_id = _runtime_model_for_key(routing["model_key"])
            memory_context = build_context_memory(session_id, user_message)
            search_sources = []

            await websocket.send_json({
                "type": "routing",
                "model": routing["model_key"],
                "model_name": selected_model_id,
                "runtime_model_name": runtime_model_id,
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
                messages = []
                if memory_context:
                    messages.append({
                        "role": "system",
                        "content": (
                            "Session memory from earlier conversation turns. "
                            "Use when relevant; prioritize the current query.\n\n"
                            + memory_context
                        ),
                    })
                messages.append({"role": "user", "content": prompt})
                search_sources = search_data.get("sources", [])
                await websocket.send_json({
                    "type": "sources",
                    "sources": search_sources,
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
                image_for_model = await _ensure_public_image_url(image_base64) if effective_has_image else None
                messages = _build_messages(
                    user_message,
                    history,
                    has_image=effective_has_image,
                    image_base64=image_for_model,
                    memory_context=memory_context,
                )

            sent_any_token = False
            response_chunks = []
            try:
                async for token in _stream_hf_inference(runtime_model_id, messages):
                    if token:
                        sent_any_token = True
                        response_chunks.append(token)
                        await websocket.send_json({"type": "token", "content": token})
            except Exception:
                # Fallback to non-stream when provider stream format is incompatible.
                try:
                    fallback_text = await _call_hf_inference(runtime_model_id, messages)
                    if fallback_text:
                        sent_any_token = True
                        response_chunks.append(fallback_text)
                        await websocket.send_json({"type": "token", "content": fallback_text})
                except Exception as e:
                    if routing["model_key"] == "vision" and _is_vision_image_error(str(e)):
                        sent_any_token = True
                        vision_fallback = _vision_upload_fallback_message()
                        response_chunks.append(vision_fallback)
                        await websocket.send_json({"type": "token", "content": vision_fallback})
                    elif routing["model_key"] == "vision":
                        sent_any_token = True
                        vision_fallback = _vision_upload_fallback_message()
                        response_chunks.append(vision_fallback)
                        await websocket.send_json({"type": "token", "content": vision_fallback})
                    else:
                        raise

            if not sent_any_token:
                try:
                    fallback_text = await _call_hf_inference(runtime_model_id, messages)
                    if fallback_text:
                        sent_any_token = True
                        response_chunks.append(fallback_text)
                        await websocket.send_json({"type": "token", "content": fallback_text})
                except Exception as e:
                    if routing["model_key"] == "vision" and _is_vision_image_error(str(e)):
                        sent_any_token = True
                        vision_fallback = _vision_upload_fallback_message()
                        response_chunks.append(vision_fallback)
                        await websocket.send_json({"type": "token", "content": vision_fallback})
                    elif routing["model_key"] == "vision":
                        sent_any_token = True
                        vision_fallback = _vision_upload_fallback_message()
                        response_chunks.append(vision_fallback)
                        await websocket.send_json({"type": "token", "content": vision_fallback})
                    else:
                        raise

            if not sent_any_token:
                empty_msg = "No response returned by runtime model."
                response_chunks.append(empty_msg)
                await websocket.send_json({"type": "token", "content": empty_msg})

            response_text = "".join(response_chunks).strip()
            if routing["model_key"] == "search":
                enriched = _ensure_search_sources_section(response_text, search_sources)
                if len(enriched) > len(response_text) and enriched.startswith(response_text):
                    suffix = enriched[len(response_text):]
                    if suffix:
                        await websocket.send_json({"type": "token", "content": suffix})
                response_text = enriched

            try:
                save_turn(
                    session_id=session_id,
                    user_message=user_message,
                    assistant_message=response_text,
                    model_used=runtime_model_id,
                    model_type=routing["model_key"],
                )
            except Exception:
                # Learning store should never break user-facing chat flow.
                pass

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
    memory_context: Optional[str] = None,
) -> list:
    messages = [{"role": "system", "content": DRISHTI_SYSTEM_PROMPT}]
    if memory_context:
        messages.append({
            "role": "system",
            "content": (
                "Session memory from earlier turns. Use it only if relevant; "
                "the latest user message has highest priority.\n\n"
                + memory_context
            ),
        })
    for turn in history[-10:]:
        role = turn.get("role") if isinstance(turn, dict) else None
        content = turn.get("content") if isinstance(turn, dict) else None
        if role in {"user", "assistant"} and isinstance(content, str):
            messages.append({"role": role, "content": content})

    if has_image and image_base64:
        if image_base64.startswith("data:") or image_base64.startswith("http://") or image_base64.startswith("https://"):
            image_url = image_base64
        else:
            image_url = f"data:image/jpeg;base64,{image_base64}"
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
    url = HF_CHAT_URL
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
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
    url = HF_CHAT_URL
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "model": model_id,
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

                    choice = choices[0] if isinstance(choices[0], dict) else {}
                    delta = choice.get("delta", {}) if isinstance(choice, dict) else {}

                    token = ""
                    if isinstance(delta, dict):
                        token = delta.get("content", "") or delta.get("reasoning_content", "")
                    if not token:
                        token = choice.get("text", "") if isinstance(choice, dict) else ""

                    if token:
                        yield token
