from __future__ import annotations

import json
import os
import re
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .config import Config
from .types import LLMResult
from .utils import ensure_dir, env_required, read_json, stable_hash, write_json


def resolve_base_url(model: dict[str, Any]) -> str | None:
    literal = str(model.get("base_url") or "").strip()
    if literal:
        return literal.rstrip("/")
    env_name = str(model.get("base_url_env") or "").strip()
    value = str(os.getenv(env_name, "")).strip() if env_name else ""
    return value.rstrip("/") or None


def resolve_model_id(model: dict[str, Any]) -> str:
    env_name = str(model.get("model_id_env") or "").strip()
    value = str(os.getenv(env_name, "")).strip() if env_name else ""
    model_id = value or str(model.get("model_id") or "").strip()
    if not model_id:
        raise RuntimeError("The external API model ID is empty")
    return model_id


def validate_sampling_compatibility(model: dict[str, Any]) -> None:
    """Reject an unsupported native request before credentials or a network call."""
    enabled = model.get("send_sampling_parameters", True)
    if not isinstance(enabled, bool):
        raise ValueError("send_sampling_parameters must be an explicit boolean")
    model_id = resolve_model_id(model)
    endpoint = resolve_base_url(model)
    native = model.get("backend") == "openai" and (not endpoint or urlparse(endpoint).hostname == "api.openai.com")
    original_reasoning_model = re.fullmatch(r"gpt-5(?:-mini|-nano)?(?:-\d{4}-\d{2}-\d{2})?", model_id)
    if enabled and native and original_reasoning_model:
        raise ValueError("This native model endpoint does not support the requested temperature/top_p controls; no request was sent")


def _json_schema(purpose: str) -> dict[str, Any]:
    if purpose == "semantic_consistency":
        return {
            "type": "object",
            "properties": {
                "semantic_consistency": {
                    "type": "string",
                    "enum": ["Consistent", "Inconsistent", "Uncertain"],
                },
                "brief_explanation": {"type": "string"},
            },
            "required": ["semantic_consistency", "brief_explanation"],
            "additionalProperties": False,
        }
    forced = purpose == "forced_generation"
    story = {
        "type": "object",
        "properties": {
            "who": {"type": "string"},
            "what": {"type": "string"},
            "why": {"type": "string"},
            "full_story": {"type": "string"},
        },
        "required": ["who", "what", "why", "full_story"],
        "additionalProperties": False,
    }
    properties: dict[str, Any] = {
        "requirement_category": {
            "type": "string",
            "enum": ["functional requirement", "non-functional requirement"]
            if forced
            else ["functional requirement", "non-functional requirement", "None"],
        },
        "user_story": story,
    }
    if not forced:
        properties = {
            "has_latent_requirement": {"type": "string", "enum": ["Yes", "No"]},
            **properties,
        }
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def parse_json_object(content: str) -> dict[str, Any] | None:
    text = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    candidates = [text]
    first, last = text.find("{"), text.rfind("}")
    if 0 <= first < last:
        candidates.append(text[first : last + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            return value
    return None


class LLMBackend(ABC):
    @abstractmethod
    def generate(self, system: str, user: str, purpose: str) -> tuple[str, int | None, int | None, dict[str, Any] | None]:
        raise NotImplementedError


class OpenAIBackend(LLMBackend):
    def __init__(self, model: dict[str, Any], common: dict[str, Any]) -> None:
        validate_sampling_compatibility(model)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The openai package is required; install `.[llm]`.") from exc
        key = env_required(model.get("api_key_env"))
        kwargs: dict[str, Any] = {"api_key": key, "timeout": float(common.get("timeout_seconds", 180))}
        base_url = resolve_base_url(model)
        if base_url:
            kwargs["base_url"] = base_url
        self.client = OpenAI(**kwargs)
        self.model_id = resolve_model_id(model)
        self.api_style = model.get("api_style", "chat")
        self.temperature = float(common.get("temperature", 0.2))
        self.top_p = float(common.get("top_p", 1.0))
        self.max_output_tokens = int(common.get("max_output_tokens", 900))
        self.aggregation_temperature = float(common.get("aggregation_temperature", 0.1))
        self.aggregation_max_output_tokens = int(common.get("aggregation_max_output_tokens", 1200))
        self.model_config = model
        self.send_sampling_parameters = model.get("send_sampling_parameters", True)
        if not isinstance(self.send_sampling_parameters, bool):
            raise ValueError("send_sampling_parameters must be an explicit boolean")

    def generate(self, system: str, user: str, purpose: str) -> tuple[str, int | None, int | None, dict[str, Any]]:
        temperature = self.aggregation_temperature if purpose == "summary" else self.temperature
        maximum = self.aggregation_max_output_tokens if purpose == "summary" else self.max_output_tokens
        if self.api_style == "responses":
            kwargs: dict[str, Any] = {
                "model": self.model_id,
                "input": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "max_output_tokens": maximum,
                **self.model_config.get("responses_options", {}),
            }
            if self.send_sampling_parameters:
                kwargs.update({"temperature": temperature, "top_p": self.top_p})
            if purpose != "summary" and self.model_config.get("structured_output") == "json_schema":
                kwargs["text"] = {
                    "format": {
                        "type": "json_schema",
                        "name": f"hdrag_{purpose}",
                        "schema": _json_schema(purpose),
                        "strict": True,
                    }
                }
            response = self.client.responses.create(**kwargs)
            usage = getattr(response, "usage", None)
            prompt_tokens = getattr(usage, "input_tokens", None)
            completion_tokens = getattr(usage, "output_tokens", None)
            return response.output_text, prompt_tokens, completion_tokens, {"id": response.id}
        kwargs = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": maximum,
        }
        if self.send_sampling_parameters:
            kwargs.update({"temperature": temperature, "top_p": self.top_p})
        if purpose != "summary" and self.model_config.get("structured_output") == "json_object":
            kwargs["response_format"] = {"type": "json_object"}
        if self.model_config.get("extra_body"):
            kwargs["extra_body"] = self.model_config["extra_body"]
        response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        usage = response.usage
        return (
            choice.message.content or "",
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            {"id": response.id, "finish_reason": choice.finish_reason},
        )


@dataclass
class LLMClient:
    backend: LLMBackend
    model_name: str
    model_id: str
    endpoint_id: str
    cache_dir: Path
    retries: int
    cache_enabled: bool
    request_semaphore: threading.BoundedSemaphore | None = None
    usage_records: list[dict[str, Any]] = field(default_factory=list)

    @staticmethod
    def _write_cache_atomically(path: Path, value: dict[str, Any]) -> None:
        temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            write_json(temporary, value)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def generate(self, system: str, user: str, purpose: str, cache_key: str | None = None) -> LLMResult:
        key = stable_hash(self.model_id, self.endpoint_id, purpose, system, user, cache_key or "", length=40)
        path = self.cache_dir / f"{key}.json"
        if self.cache_enabled and path.exists():
            value = read_json(path)
            if value.get("valid_json") is True:
                value["cached"] = True
                result = LLMResult(**value)
                self.usage_records.append({"purpose": purpose, "cache_key": cache_key, **result.to_dict()})
                return result
            # A token-limit truncation can produce a syntactically successful API
            # response with no usable content. Do not let that poison subsequent
            # resumptions of a long experiment.
            path.unlink(missing_ok=True)
        started = time.perf_counter()
        last_error: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                if self.request_semaphore is None:
                    content, prompt_tokens, completion_tokens, raw = self.backend.generate(system, user, purpose)
                else:
                    with self.request_semaphore:
                        content, prompt_tokens, completion_tokens, raw = self.backend.generate(system, user, purpose)
                parsed = None if purpose == "summary" else parse_json_object(content)
                result = LLMResult(
                    content=content,
                    parsed=parsed,
                    valid_json=parsed is not None if purpose != "summary" else bool(content.strip()),
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    elapsed_seconds=time.perf_counter() - started,
                    cached=False,
                    raw=raw,
                )
                if not result.valid_json:
                    failure = "empty response" if not content.strip() else "invalid JSON response"
                    raise RuntimeError(failure)
                if self.cache_enabled:
                    self._write_cache_atomically(path, result.to_dict())
                self.usage_records.append({"purpose": purpose, "cache_key": cache_key, **result.to_dict()})
                return result
            except Exception as exc:  # SDK/network errors vary by backend.
                last_error = exc
                if attempt < self.retries:
                    time.sleep(min(2**attempt, 8))
        result = LLMResult(
            content="",
            parsed=None,
            valid_json=False,
            prompt_tokens=None,
            completion_tokens=None,
            elapsed_seconds=time.perf_counter() - started,
            cached=False,
            error=f"{type(last_error).__name__}: {last_error}",
        )
        self.usage_records.append({"purpose": purpose, "cache_key": cache_key, **result.to_dict()})
        return result


def create_llm_client(
    config: Config,
    model_name: str,
    request_semaphore: threading.BoundedSemaphore | None = None,
) -> LLMClient:
    common = config["llm"]
    model = common["models"][model_name]
    backend_name = model["backend"]
    if backend_name in {"openai", "openai_compatible"}:
        if not resolve_base_url(model) and backend_name == "openai_compatible":
            env_name = model.get("base_url_env")
            suffix = f" or environment variable {env_name}" if env_name else ""
            raise RuntimeError(
                f"llm.models.{model_name}.base_url{suffix} must be set for an OpenAI-compatible endpoint"
            )
        backend: LLMBackend = OpenAIBackend(model, common)
    else:
        raise ValueError(f"Unsupported LLM backend: {backend_name}")
    return LLMClient(
        backend=backend,
        model_name=model_name,
        model_id=resolve_model_id(model),
        endpoint_id=stable_hash(resolve_base_url(model) or "openai-sdk-default", length=16),
        cache_dir=ensure_dir(config.path("project", "cache_root") / "llm" / model_name),
        retries=int(common.get("retries", 4)),
        cache_enabled=bool(common.get("cache_responses", True)),
        request_semaphore=request_semaphore,
    )
