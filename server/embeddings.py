"""One embedding interface for OpenAI and Ollama."""

import json
import urllib.error
import urllib.request

from openai import OpenAI

from server.config import settings

OPENAI_MODEL = "text-embedding-3-small"
OLLAMA_MODEL = "nomic-embed-text"


def embed_text(text: str) -> list[float]:
    """Embed one string and return a vector of length EMBEDDING_DIM."""
    return embed_texts([text])[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed several strings in one provider call, preserving input order."""
    if not texts:
        return []

    if settings.embedding_provider == "openai":
        vectors = _embed_openai(texts)
    else:
        vectors = _embed_ollama(texts)

    for vector in vectors:
        if len(vector) != settings.embedding_dim:
            raise ValueError(
                f"{settings.embedding_provider} returned {len(vector)} dimensions, "
                f"but EMBEDDING_DIM is {settings.embedding_dim}. "
                "Set EMBEDDING_DIM to match the model and run scripts/reset_db.py."
            )
    return vectors


def _embed_openai(texts: list[str]) -> list[list[float]]:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")

    client = OpenAI(api_key=settings.openai_api_key)
    response = client.embeddings.create(model=OPENAI_MODEL, input=texts)
    ordered = sorted(response.data, key=lambda item: item.index)
    return [list(item.embedding) for item in ordered]


def _embed_ollama(texts: list[str]) -> list[list[float]]:
    url = f"{settings.ollama_base_url}/api/embed"
    payload = json.dumps({"model": OLLAMA_MODEL, "input": texts}).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            body = json.load(response)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach Ollama at {url}: {exc}") from exc

    vectors = body.get("embeddings")
    if not isinstance(vectors, list) or len(vectors) != len(texts):
        reason = body.get("error", "missing embeddings")
        raise RuntimeError(f"Unexpected response from Ollama /api/embed: {reason}")
    return [[float(value) for value in vector] for vector in vectors]
