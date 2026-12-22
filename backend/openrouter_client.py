import base64
import json
import time
from typing import Any, AsyncIterator, Optional
import httpx

from . import config


class OpenRouterError(RuntimeError):
    pass


def _headers() -> dict[str, str]:
    if not config.OPENROUTER_API_KEY:
        raise OpenRouterError("OPENROUTER_API_KEY is missing. Add it to your .env file.")
    return {
        "Authorization": f"Bearer {config.OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": config.APP_SITE_URL,
        "X-Title": config.APP_TITLE,
    }


def _extract_text_content(data: dict[str, Any]) -> str:
    choices = data.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts).strip()
    return ""


async def chat_completion(
    messages: list[dict[str, Any]],
    models: Optional[list[str]] = None,
    temperature: float = 0.05,
    max_tokens: int = 1200,
    timeout: float = 45.0,
) -> tuple[str, str, list[str]]:
    """Call OpenRouter with automatic failover across free-tier models.

    Returns: (response_text, model_used, fallbacks_triggered)
    """
    model_chain = models or config.LLM_MODELS
    fallbacks: list[str] = []
    errors: list[str] = []
    url = f"{config.OPENROUTER_BASE_URL}/chat/completions"

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in model_chain:
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            try:
                resp = await client.post(url, headers=_headers(), json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    text = _extract_text_content(data)
                    if text:
                        return text, model, fallbacks
                    err = f"{model}: empty response"
                else:
                    snippet = resp.text[:220].replace("\n", " ")
                    err = f"{model}: HTTP {resp.status_code} ({snippet})"
            except Exception as exc:
                err = f"{model}: {type(exc).__name__}: {exc}"

            errors.append(err)
            fallbacks.append(err)

    raise OpenRouterError("All free-tier models failed: " + " | ".join(errors))


def chat_completion_sync(
    messages: list[dict[str, Any]],
    models: Optional[list[str]] = None,
    temperature: float = 0.0,
    max_tokens: int = 2000,
    timeout: float = 90.0,
) -> tuple[str, str]:
    """Synchronous OpenRouter call with fallback chain (used in offline ingestion)."""
    model_chain = models or config.LLM_MODELS
    url = f"{config.OPENROUTER_BASE_URL}/chat/completions"
    errors: list[str] = []

    with httpx.Client(timeout=timeout) as client:
        for model in model_chain:
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            try:
                resp = client.post(url, headers=_headers(), json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    text = _extract_text_content(data)
                    if text:
                        return text, model
                    errors.append(f"{model}: empty response")
                else:
                    snippet = resp.text[:220].replace("\n", " ")
                    errors.append(f"{model}: HTTP {resp.status_code} ({snippet})")
            except Exception as exc:
                errors.append(f"{model}: {type(exc).__name__}: {exc}")
            time.sleep(0.8)

    raise OpenRouterError("All models failed: " + " | ".join(errors))


def extract_table_from_image_sync(image_bytes: bytes, prompt: str) -> tuple[str, str]:
    """Run multimodal OCR/table extraction using free-tier Vision models on OpenRouter."""
    b64 = base64.b64encode(image_bytes).decode("ascii")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{b64}"},
                },
            ],
        }
    ]
    return chat_completion_sync(
        messages=messages,
        models=config.VISION_MODELS,
        temperature=0.0,
        max_tokens=2200,
        timeout=90.0,
    )


async def stream_chat_completion(
    messages: list[dict[str, Any]],
    models: Optional[list[str]] = None,
    temperature: float = 0.05,
    max_tokens: int = 1200,
    timeout: float = 60.0,
) -> AsyncIterator[tuple[str, str, str, list[str]]]:
    """Stream tokens from OpenRouter with failover before first token arrives.

    Yields tuples of: (event_type, delta_or_error, model_used, fallbacks)
    event_type is 'delta' or 'done'
    """
    model_chain = models or config.LLM_MODELS
    fallbacks: list[str] = []
    url = f"{config.OPENROUTER_BASE_URL}/chat/completions"

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in model_chain:
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": True,
            }
            yielded_any = False
            try:
                async with client.stream("POST", url, headers=_headers(), json=payload) as resp:
                    if resp.status_code != 200:
                        body = await resp.aread()
                        snippet = body.decode("utf-8", errors="ignore")[:200].replace("\n", " ")
                        fallbacks.append(f"{model}: HTTP {resp.status_code} ({snippet})")
                        continue
                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if raw == "[DONE]":
                            break
                        try:
                            chunk = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        delta = (choices[0].get("delta") or {}).get("content") or ""
                        if delta:
                            yielded_any = True
                            yield "delta", delta, model, fallbacks
                    if yielded_any:
                        yield "done", "", model, fallbacks
                        return
                    fallbacks.append(f"{model}: empty stream")
            except Exception as exc:
                err = f"{model}: {type(exc).__name__}: {exc}"
                fallbacks.append(err)
                if yielded_any:
                    yield "done", "", model, fallbacks
                    return

    raise OpenRouterError("All streaming free-tier models failed: " + " | ".join(fallbacks))
