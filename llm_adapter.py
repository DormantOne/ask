#!/usr/bin/env python3
"""
LLM Adapter — Unified interface for OpenAI API → Local LLM
Supports: Ollama, LM Studio, llama.cpp server, vLLM, or any OpenAI-compatible endpoint
"""
import os
import json
from typing import List, Dict, Optional
import requests
import numpy as np
from sentence_transformers import SentenceTransformer

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════

def _probe(url: str, path: str, timeout: float = 1.0) -> bool:
    """Quickly test whether a base URL responds on a known path."""
    try:
        r = requests.get(f"{url.rstrip('/')}{path}", timeout=timeout)
        return r.ok
    except Exception:
        return False

def _detect_llm_url() -> str:
    """
    Choose a sensible default URL for a local LLM server.
    Priority:
      1) Explicit env hints (LOCAL_LLM_URL, OLLAMA_HOST, LMSTUDIO_URL)
      2) Common local ports (Ollama, LM Studio/llama.cpp, vLLM)
      3) Fallback to host.docker.internal:11434
    """
    for key in ("LOCAL_LLM_URL", "OLLAMA_HOST", "LMSTUDIO_URL"):
        v = os.environ.get(key)
        if v:
            return v

    candidates = [
        # Ollama
        "http://localhost:11434",
        "http://127.0.0.1:11434",
        "http://host.docker.internal:11434",
        # LM Studio / llama.cpp (common)
        "http://localhost:1234",
        "http://127.0.0.1:1234",
        # vLLM (common)
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]
    for base in candidates:
        if _probe(base, "/api/tags") or _probe(base, "/v1/models"):
            return base

    return "http://host.docker.internal:11434"

LOCAL_LLM_URL     = os.environ.get("LOCAL_LLM_URL", _detect_llm_url())
LOCAL_LLM_MODEL   = os.environ.get("LOCAL_LLM_MODEL", "gpt-oss:20b")
LOCAL_EMBED_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "all-MiniLM-L6-v2")  # 384-dim
REQUEST_TIMEOUT   = int(os.environ.get("LLM_TIMEOUT", "180"))

def _detect_api_style(url: str) -> str:
    """
    Decide whether to use Ollama-style endpoints or OpenAI-compatible /v1.
    We treat any reachable /v1/models as 'openai'; else default to 'ollama'.
    """
    if _probe(url, "/v1/models"):
        return "openai"
    return "ollama"

# "ollama" or "openai"
API_STYLE = os.environ.get("LLM_API_STYLE", _detect_api_style(LOCAL_LLM_URL))

# ═══════════════════════════════════════════════════════════════
# EMBEDDING ENGINE (Local Sentence Transformers)
# ═══════════════════════════════════════════════════════════════
_embed_model_cache: Optional[SentenceTransformer] = None

def get_embedding_model() -> SentenceTransformer:
    """Lazy-load sentence-transformers model (caches in memory)."""
    global _embed_model_cache
    if _embed_model_cache is None:
        print(f"Loading embedding model: {LOCAL_EMBED_MODEL}")
        _embed_model_cache = SentenceTransformer(LOCAL_EMBED_MODEL)
        print(f"✓ Loaded. Dimension: {_embed_model_cache.get_sentence_embedding_dimension()}")
    return _embed_model_cache

def embed_texts_local(texts: List[str]) -> np.ndarray:
    """
    Embed texts using local sentence-transformers.
    Returns L2-normalized float32 array (n, d) for cosine similarity via dot product.
    """
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)  # default dim
    
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,  # L2 normalization built-in
        show_progress_bar=False,
        convert_to_numpy=True
    )
    return embeddings.astype(np.float32)

# ═══════════════════════════════════════════════════════════════
# TEXT GENERATION (Local LLM via HTTP)
# ═══════════════════════════════════════════════════════════════
def call_local_llm_ollama(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    json_mode: bool = False
) -> str:
    """
    Call Ollama API (POST /api/chat).
    Docs: https://github.com/ollama/ollama/blob/main/docs/api.md
    """
    url = f"{LOCAL_LLM_URL.rstrip('/')}/api/chat"
    payload = {
        "model": LOCAL_LLM_MODEL,
        "messages": messages,
        "stream": False,
        "options": {
            "temperature": temperature,
        }
    }
    
    if max_tokens:
        payload["options"]["num_predict"] = max_tokens
    
    if json_mode:
        payload["format"] = "json"
    
    try:
        resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()
    except requests.exceptions.Timeout:
        raise RuntimeError(f"LLM timeout after {REQUEST_TIMEOUT}s. Increase LLM_TIMEOUT env var.")
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach LLM at {url}. Check LOCAL_LLM_URL and ensure LLM is running.")
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}")

def call_local_llm_openai_compat(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    json_mode: bool = False
) -> str:
    """
    Call OpenAI-compatible API (POST /v1/chat/completions).
    Compatible with: LM Studio, llama.cpp server, vLLM, etc.
    """
    url = f"{LOCAL_LLM_URL.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": LOCAL_LLM_MODEL,
        "messages": messages,
        "temperature": temperature,
        "stream": False,
    }
    
    if max_tokens:
        payload["max_tokens"] = max_tokens
    
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    
    try:
        resp = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.Timeout:
        raise RuntimeError(f"LLM timeout after {REQUEST_TIMEOUT}s. Increase LLM_TIMEOUT env var.")
    except requests.exceptions.ConnectionError:
        raise RuntimeError(f"Cannot reach LLM at {url}. Check LOCAL_LLM_URL and ensure LLM is running.")
    except Exception as e:
        raise RuntimeError(f"LLM call failed: {e}")

def call_local_llm(
    messages: List[Dict[str, str]],
    temperature: float = 0.2,
    max_tokens: Optional[int] = None,
    json_mode: bool = False
) -> str:
    """Unified interface: route to appropriate API based on API_STYLE."""
    if API_STYLE == "ollama":
        return call_local_llm_ollama(messages, temperature, max_tokens, json_mode)
    else:  # "openai" or anything else
        return call_local_llm_openai_compat(messages, temperature, max_tokens, json_mode)

# ═══════════════════════════════════════════════════════════════
# OPENAI-COMPATIBLE MOCK CLIENT (Drop-in replacement)
# ═══════════════════════════════════════════════════════════════
class MockOpenAIResponse:
    """Mimics openai.ChatCompletion response structure."""
    def __init__(self, content: str):
        self.choices = [type('obj', (object,), {
            'message': type('obj', (object,), {'content': content})()
        })()]

class MockChatCompletions:
    """Mimics openai.chat.completions interface."""
    @staticmethod
    def create(model: str, messages: List[Dict], temperature: float = 0.2, 
               response_format: Optional[Dict] = None, max_tokens: Optional[int] = None, **kwargs):
        json_mode = response_format and response_format.get("type") == "json_object"
        content = call_local_llm(messages, temperature, max_tokens, json_mode)
        return MockOpenAIResponse(content)

class MockEmbeddingData:
    """Mimics openai.Embedding data structure."""
    def __init__(self, embedding: List[float]):
        self.embedding = embedding

class MockEmbeddingResponse:
    """Mimics openai.Embedding response structure."""
    def __init__(self, embeddings: np.ndarray):
        self.data = [MockEmbeddingData(emb.tolist()) for emb in embeddings]

class MockEmbeddings:
    """Mimics openai.embeddings interface."""
    @staticmethod
    def create(model: str, input: List[str], **kwargs):
        embeddings = embed_texts_local(input)
        return MockEmbeddingResponse(embeddings)

class MockOpenAIClient:
    """
    Drop-in replacement for openai.OpenAI client.
    Routes to local LLM for generation, sentence-transformers for embeddings.
    """
    def __init__(self, **kwargs):
        # Ignore all OpenAI-specific kwargs (api_key, base_url, etc.)
        self.chat = type('obj', (object,), {'completions': MockChatCompletions()})()
        self.embeddings = MockEmbeddings()

# ═══════════════════════════════════════════════════════════════
# TESTING / VALIDATION
# ═══════════════════════════════════════════════════════════════
def test_connection():
    """Smoke test: verify LLM and embedding model are reachable."""
    print("Testing local LLM connection...")
    print(f"  URL: {LOCAL_LLM_URL}")
    print(f"  Model: {LOCAL_LLM_MODEL}")
    print(f"  API Style: {API_STYLE}")
    
    try:
        resp = call_local_llm(
            messages=[{"role": "user", "content": "Say 'OK' if you can hear me."}],
            temperature=0.0,
            max_tokens=10
        )
        print(f"✓ LLM responded: {resp[:50]}")
    except Exception as e:
        print(f"✗ LLM test failed: {e}")
        return False
    
    print("\nTesting embedding model...")
    print(f"  Model: {LOCAL_EMBED_MODEL}")
    try:
        vecs = embed_texts_local(["test sentence"])
        print(f"✓ Embeddings working. Dimension: {vecs.shape[1]}")
    except Exception as e:
        print(f"✗ Embedding test failed: {e}")
        return False
    
    print("\n✅ All systems operational")
    return True

if __name__ == "__main__":
    test_connection()