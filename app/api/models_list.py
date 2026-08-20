from __future__ import annotations

from fastapi import APIRouter, Query

from ..models.schemas import ModelInfo, ModelListResponse

router = APIRouter(prefix="/models", tags=["models"])

# Built-in model catalogue — extend as needed
_MODELS: list[ModelInfo] = [
    ModelInfo(id="gemini-2.5-pro", display_name="Gemini 2.5 Pro", provider="google"),
    ModelInfo(id="claude-opus-4-6", display_name="Claude Opus 4.6", provider="anthropic"),
    ModelInfo(id="claude-sonnet-4-6", display_name="Claude Sonnet 4.6", provider="anthropic"),
    ModelInfo(id="claude-haiku-4-5-20251001", display_name="Claude Haiku 4.5", provider="anthropic"),
    ModelInfo(id="gpt-5.4", display_name="GPT-5.4", provider="openai"),
    ModelInfo(id="gpt-5.4-mini", display_name="GPT-5.4 Mini", provider="openai"),
    ModelInfo(id="local-model", display_name="OpenAI-Compatible Local Model", provider="openai-compatible"),
    ModelInfo(id="ollama-model", display_name="Ollama Model", provider="ollama"),
    ModelInfo(id="lmstudio-model", display_name="LM Studio Model", provider="lmstudio"),
    ModelInfo(id="litellm-model", display_name="LiteLLM Routed Model", provider="litellm"),
    ModelInfo(id="fake", display_name="Fake Deterministic Provider", provider="fake"),
    ModelInfo(
        id="claude-opus-4-6-thinking",
        display_name="Claude Opus 4.6 (Extended Thinking)",
        provider="anthropic",
        hidden=True,
    ),
    ModelInfo(
        id="claude-sonnet-4-6-thinking",
        display_name="Claude Sonnet 4.6 (Extended Thinking)",
        provider="anthropic",
        hidden=True,
    ),
]


@router.get("", response_model=ModelListResponse)
async def list_models(
    include_hidden: bool = Query(default=False),
) -> ModelListResponse:
    """List available LLM models."""
    models = _MODELS if include_hidden else [m for m in _MODELS if not m.hidden]
    return ModelListResponse(models=models)
