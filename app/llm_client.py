import asyncio
import hashlib
import json
import logging
from typing import Any, Dict, Optional

import litellm

from .config import settings

logger = logging.getLogger(__name__)
litellm.drop_params = True

_MEMO_CACHE: Dict[str, Dict[str, Any]] = {}


def _prompt_cache_key(model: str, system_prompt: str, user_prompt: str) -> str:
    raw = json.dumps({"m": model, "s": system_prompt, "u": user_prompt}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            return None
    return None


async def complete_json(
    system_prompt: str,
    user_prompt: str,
    use_cache: bool = True,
    timeout_seconds: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """
    Calls LiteLLM deterministically (temperature=0) with multi-key failover
    and model fallback. Returns parsed JSON dict or None if unavailable/mocked.
    """
    key_pool = settings.key_pool
    if not key_pool or all(k.startswith("mock-") or k.startswith("test-") for _, k in key_pool):
        return None

    primary_model = settings.LLM_MODEL
    cache_key = _prompt_cache_key(primary_model, system_prompt, user_prompt)
    if use_cache and cache_key in _MEMO_CACHE:
        return dict(_MEMO_CACHE[cache_key])

    models_to_try = [primary_model]
    if settings.FALLBACK_MODEL and settings.FALLBACK_MODEL not in models_to_try:
        models_to_try.append(settings.FALLBACK_MODEL)
    if primary_model.startswith("groq/") and "groq/openai/gpt-oss-20b" not in models_to_try:
        models_to_try.append("groq/openai/gpt-oss-20b")

    per_call_timeout = timeout_seconds or settings.LLM_TIMEOUT_SECONDS
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    for model_name in models_to_try:
        for key_id, api_key in key_pool:
            if api_key.startswith("mock-") or api_key.startswith("test-"):
                continue
            try:
                kwargs: Dict[str, Any] = {
                    "model": model_name,
                    "messages": messages,
                    "api_key": api_key,
                    "temperature": 0.0,
                    "max_tokens": 450,
                    "response_format": {"type": "json_object"},
                }
                if "gpt-oss" in model_name.lower():
                    kwargs["reasoning_effort"] = "low"

                resp = await asyncio.wait_for(
                    litellm.acompletion(**kwargs),
                    timeout=per_call_timeout,
                )
                content = resp.choices[0].message.content or ""
                parsed = _extract_json_object(content)
                if parsed:
                    if use_cache:
                        _MEMO_CACHE[cache_key] = dict(parsed)
                    return parsed
            except asyncio.TimeoutError:
                logger.warning("LLM call timed out on %s with %s", model_name, key_id)
            except Exception as exc:
                logger.warning("LLM call failed on %s with %s: %s", model_name, key_id, exc)
                continue

    return None


def clear_memo_cache() -> None:
    _MEMO_CACHE.clear()
