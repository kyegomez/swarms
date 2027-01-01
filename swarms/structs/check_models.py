import threading
import time
from typing import Any, Dict, Iterable, List, Optional

import httpx
from loguru import logger

from swarms.utils import llm_backend

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_CACHE_TTL_SECONDS = 300
OPENROUTER_TIMEOUT_SECONDS = 10

_openrouter_models_cache = []
_openrouter_cache_expires_at = 0.0
_openrouter_fetch_lock = threading.Lock()


def _parse_openrouter_models(payload: Dict[str, Any]) -> List[str]:
    """Turn an OpenRouter ``/models`` response into ``openrouter/<id>`` names."""
    return [
        f"openrouter/{model['id']}"
        for model in payload.get("data", [])
        if model.get("id")
    ]


def _store_openrouter_models(models: List[str]) -> None:
    global _openrouter_models_cache, _openrouter_cache_expires_at

    _openrouter_models_cache = models
    # Set expiry even on failure so a dead endpoint retries once a TTL.
    _openrouter_cache_expires_at = (
        time.monotonic() + OPENROUTER_CACHE_TTL_SECONDS
    )


def _openrouter_cache_is_fresh() -> bool:
    return time.monotonic() < _openrouter_cache_expires_at


def clear_openrouter_cache() -> None:
    """Forget the cached OpenRouter list so the next call fetches again."""
    global _openrouter_models_cache, _openrouter_cache_expires_at

    _openrouter_models_cache = []
    _openrouter_cache_expires_at = 0.0


def fetch_openrouter_models() -> List[str]:
    """
    Fetch the list of models from the OpenRouter API.

    Each model id is prefixed with ``openrouter/`` (e.g.
    ``openrouter/moonshotai/kimi-k3``). Results are cached for
    ``OPENROUTER_CACHE_TTL_SECONDS``.

    Returns:
        List[str]: The OpenRouter model names. Empty if the request fails.
    """
    with _openrouter_fetch_lock:
        if _openrouter_cache_is_fresh():
            return list(_openrouter_models_cache)

        models = []
        try:
            with httpx.Client(
                timeout=OPENROUTER_TIMEOUT_SECONDS
            ) as client:
                response = client.get(OPENROUTER_MODELS_URL)
            response.raise_for_status()
            models = _parse_openrouter_models(response.json())
        except Exception as e:
            logger.warning(
                f"Could not fetch OpenRouter models: {str(e)}"
            )

        _store_openrouter_models(models)
        return list(models)


async def afetch_openrouter_models() -> List[str]:
    """Async form of :func:`fetch_openrouter_models`, sharing its cache."""
    if _openrouter_cache_is_fresh():
        return list(_openrouter_models_cache)

    models: List[str] = []
    try:
        async with httpx.AsyncClient(
            timeout=OPENROUTER_TIMEOUT_SECONDS
        ) as client:
            response = await client.get(OPENROUTER_MODELS_URL)
        response.raise_for_status()
        models = _parse_openrouter_models(response.json())
    except Exception as e:
        logger.warning(f"Could not fetch OpenRouter models: {str(e)}")

    _store_openrouter_models(models)
    return list(models)


def _base_models() -> List[str]:
    """The LLM backend's own model names, read on first use.

    Returns:
        List[str]: The backend's list. RouteHub's also matches aliases in
        membership tests, so it is returned as is.
    """
    return llm_backend.model_list


def _merge_models(
    openrouter_models: Iterable[str],
    exclude_keywords: Iterable[str],
) -> List[str]:
    """
    Merge OpenRouter models into the LLM backend's model list.

    A model already present in that list, with or without the ``openrouter/``
    prefix, is skipped so each model appears once. ``exclude_keywords`` drops
    any model whose name contains one of them, case-insensitively.
    """
    keywords = [keyword.lower() for keyword in exclude_keywords]

    base = list(dict.fromkeys(_base_models()))
    known = frozenset(base)
    merged = base + [
        model
        for model in dict.fromkeys(openrouter_models)
        if model not in known
        and model.removeprefix("openrouter/") not in known
    ]

    if not keywords:
        return merged

    return [
        model
        for model in merged
        if not any(keyword in model.lower() for keyword in keywords)
    ]


def _report(models: List[str]) -> Dict[str, Any]:
    return {
        "status": "success",
        "count": len(models),
        "models": models,
    }


def get_available_models(
    include_openrouter: bool = True,
    exclude_keywords: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    List every model name the LLM backend knows, plus OpenRouter's live catalogue.

    Args:
        include_openrouter (bool): Fetch OpenRouter's model list (cached for
            5 minutes) and include it with an ``openrouter/`` prefix.
            Defaults to True.
        exclude_keywords (Iterable[str], optional): Drop any model whose name
            contains one of these, case-insensitively. Defaults to none.

    Returns:
        Dict[str, Any]: ``status`` ("success"), ``count`` and ``models``.
    """
    openrouter_models = (
        fetch_openrouter_models() if include_openrouter else []
    )
    return _report(
        _merge_models(openrouter_models, exclude_keywords or ())
    )


async def aget_available_models(
    include_openrouter: bool = True,
    exclude_keywords: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Async form of :func:`get_available_models`."""
    openrouter_models = (
        await afetch_openrouter_models() if include_openrouter else []
    )
    return _report(
        _merge_models(openrouter_models, exclude_keywords or ())
    )


def is_model_available(
    model: str, include_openrouter: bool = True
) -> bool:
    """
    Whether ``model`` is a name the LLM backend or OpenRouter can serve.

    Args:
        model (str): A model name as passed to ``Agent(model_name=...)``.
        include_openrouter (bool): Also check OpenRouter's catalogue.
            Defaults to True.

    Returns:
        bool: True if the name is listed.
    """
    if model in _base_models():
        return True
    return model in get_available_models(include_openrouter)["models"]


def model_count(
    include_openrouter: bool = True,
    exclude_keywords: Optional[Iterable[str]] = None,
) -> int:
    """
    How many model names :func:`get_available_models` would return.

    Args:
        include_openrouter (bool): Count OpenRouter's catalogue too.
            Defaults to True.
        exclude_keywords (Iterable[str], optional): Drop any model whose name
            contains one of these, case-insensitively. Defaults to none.

    Returns:
        int: The number of available model names.
    """
    return get_available_models(include_openrouter, exclude_keywords)[
        "count"
    ]
