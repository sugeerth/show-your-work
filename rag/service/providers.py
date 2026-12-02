"""Provider adapters behind narrow interfaces.

Each capability (embed / rerank / generate / tts) has a keyless LocalProvider so
the service runs and tests offline, plus a real adapter that activates when the
matching API key is present. A failing real call degrades to the local path
rather than crashing — so a missing key or network blip never takes the API down.

Model catalog (June 2026 upgrades), all overridable via env:
  embeddings : Cohere Embed 4   (multimodal: text / image / text+image)
  rerank     : Cohere Rerank 4
  generation : xAI Grok 4.3  |  NVIDIA Nemotron 3 Nano Omni
  tts        : xAI Voice
"""
from __future__ import annotations

import logging
import os

import rag_core

log = logging.getLogger("glassbox.providers")

# --------------------------------------------------------------------------- #
# interfaces
# --------------------------------------------------------------------------- #
class EmbeddingProvider:
    name = "base"
    dim = 256
    def embed(self, texts: list[str]) -> list[list[float]]: raise NotImplementedError


class RerankProvider:
    name = "base"
    def rerank(self, query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
        raise NotImplementedError


class GenerationProvider:
    name = "base"
    def generate(self, prompt: str) -> str: raise NotImplementedError


class TTSProvider:
    name = "base"
    available = False
    def synthesize(self, text: str) -> bytes: raise NotImplementedError


# --------------------------------------------------------------------------- #
# keyless local providers
# --------------------------------------------------------------------------- #
class LocalEmbeddings(EmbeddingProvider):
    name = "local-lexical"
    dim = 256
    def embed(self, texts):
        return [rag_core.hash_embed(t, self.dim) for t in texts]


class LocalRerank(RerankProvider):
    name = "local-lexical"
    def rerank(self, query, docs, top_n):
        hits = [rag_core.Hit(i, 0.5, rag_core.Chunk(str(i), "", "", d, len(d.split()))) for i, d in enumerate(docs)]
        ranked = rag_core.rerank(query, hits)
        return [(h.index, h.rerank_score) for h in ranked[:top_n]]


class LocalGeneration(GenerationProvider):
    """Extractive stand-in used when no generation key is set."""
    name = "local-extractive"
    def generate(self, prompt: str) -> str:
        question, contexts = _parse_prompt(prompt)
        return rag_core.generate_extractive(question, contexts).answer


# --------------------------------------------------------------------------- #
# Cohere — Embed 4 / Rerank 4
# --------------------------------------------------------------------------- #
class CohereEmbeddings(EmbeddingProvider):
    name = "cohere-embed-4"
    dim = 1536
    def __init__(self, key, model=None, fallback=None):
        self.key = key
        self.model = model or os.getenv("COHERE_EMBED_MODEL", "embed-v4.0")
        self.fallback = fallback or LocalEmbeddings()
    def embed(self, texts):
        try:
            import httpx
            r = httpx.post(
                "https://api.cohere.com/v2/embed",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "texts": texts, "input_type": "search_document",
                      "embedding_types": ["float"]},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()["embeddings"]["float"]
        except Exception as e:  # noqa: BLE001
            log.warning("Cohere embed failed (%s); using %s", e, self.fallback.name)
            return self.fallback.embed(texts)


class CohereRerank(RerankProvider):
    name = "cohere-rerank-4"
    def __init__(self, key, model=None, fallback=None):
        self.key = key
        self.model = model or os.getenv("COHERE_RERANK_MODEL", "rerank-v4.0")
        self.fallback = fallback or LocalRerank()
    def rerank(self, query, docs, top_n):
        try:
            import httpx
            r = httpx.post(
                "https://api.cohere.com/v2/rerank",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model, "query": query, "documents": docs, "top_n": top_n},
                timeout=30,
            )
            r.raise_for_status()
            return [(item["index"], item["relevance_score"]) for item in r.json()["results"]]
        except Exception as e:  # noqa: BLE001
            log.warning("Cohere rerank failed (%s); using %s", e, self.fallback.name)
            return self.fallback.rerank(query, docs, top_n)


# --------------------------------------------------------------------------- #
# OpenAI-compatible chat generation — xAI Grok 4.3 / NVIDIA Nemotron
# --------------------------------------------------------------------------- #
class OpenAICompatGeneration(GenerationProvider):
    def __init__(self, name, base_url, key, model, fallback=None):
        self.name = name
        self.base_url = base_url
        self.key = key
        self.model = model
        self.fallback = fallback or LocalGeneration()
    def generate(self, prompt: str) -> str:
        try:
            import httpx
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.key}"},
                json={"model": self.model,
                      "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.2, "max_tokens": 400},
                timeout=60,
            )
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:  # noqa: BLE001
            log.warning("%s generate failed (%s); using %s", self.name, e, self.fallback.name)
            return self.fallback.generate(prompt)


# --------------------------------------------------------------------------- #
# xAI Voice — text-to-speech
# --------------------------------------------------------------------------- #
class XaiVoiceTTS(TTSProvider):
    name = "xai-voice"
    def __init__(self, key, model=None):
        self.key = key
        self.available = bool(key)
        self.model = model or os.getenv("XAI_VOICE_MODEL", "grok-voice-1")
    def synthesize(self, text: str) -> bytes:
        import httpx
        r = httpx.post(
            "https://api.x.ai/v1/audio/speech",
            headers={"Authorization": f"Bearer {self.key}"},
            json={"model": self.model, "input": text, "voice": "ember", "format": "mp3"},
            timeout=60,
        )
        r.raise_for_status()
        return r.content


# --------------------------------------------------------------------------- #
# assembly from environment
# --------------------------------------------------------------------------- #
def _parse_prompt(prompt: str):
    """Recover (question, contexts) from an assembled prompt for the local generator."""
    import re
    ctx_block = ""
    m = re.search(r"### Context\n(.*?)\n\n### Question", prompt, re.S)
    if m:
        ctx_block = m.group(1)
    q = ""
    mq = re.search(r"### Question\n(.*?)\n\n### Answer", prompt, re.S)
    if mq:
        q = mq.group(1).strip()
    contexts = []
    for cm in re.finditer(r"\[(\d+)\]\s*\(([^)]*)\)\s*(.*)", ctx_block):
        contexts.append(rag_core.Chunk(cm.group(1), "", cm.group(2), cm.group(3).strip(),
                                       len(cm.group(3).split())))
    return q, contexts


class Providers:
    def __init__(self, embeddings, reranker, generator, tts):
        self.embeddings = embeddings
        self.reranker = reranker
        self.generator = generator
        self.tts = tts

    def describe(self) -> dict:
        return {
            "embeddings": self.embeddings.name,
            "reranker": self.reranker.name if self.reranker else "disabled",
            "generator": self.generator.name,
            "tts": self.tts.name if self.tts and self.tts.available else "disabled",
        }


def build_providers() -> Providers:
    cohere_key = os.getenv("COHERE_API_KEY")
    xai_key = os.getenv("XAI_API_KEY")
    nvidia_key = os.getenv("NVIDIA_API_KEY")
    gen_choice = os.getenv("GEN_PROVIDER", "auto").lower()

    embeddings = CohereEmbeddings(cohere_key) if cohere_key else LocalEmbeddings()
    reranker = CohereRerank(cohere_key) if cohere_key else LocalRerank()

    if gen_choice == "local":
        generator = LocalGeneration()
    elif gen_choice in ("xai", "grok") and xai_key:
        generator = OpenAICompatGeneration("xai-grok-4.3", "https://api.x.ai/v1", xai_key,
                                           os.getenv("XAI_MODEL", "grok-4.3"))
    elif gen_choice in ("nvidia", "nemotron") and nvidia_key:
        generator = OpenAICompatGeneration("nvidia-nemotron-3-nano-omni",
                                           "https://integrate.api.nvidia.com/v1", nvidia_key,
                                           os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-nano-omni"))
    elif xai_key:  # auto
        generator = OpenAICompatGeneration("xai-grok-4.3", "https://api.x.ai/v1", xai_key,
                                           os.getenv("XAI_MODEL", "grok-4.3"))
    elif nvidia_key:
        generator = OpenAICompatGeneration("nvidia-nemotron-3-nano-omni",
                                           "https://integrate.api.nvidia.com/v1", nvidia_key,
                                           os.getenv("NVIDIA_MODEL", "nvidia/nemotron-3-nano-omni"))
    else:
        generator = LocalGeneration()

    tts = XaiVoiceTTS(xai_key) if xai_key else None
    return Providers(embeddings, reranker, generator, tts)
