"""Approach 2: hybrid candidate pool = BM25 pool fused with dense retrieval
(text-embedding-3-small) by Reciprocal Rank Fusion.

Used for the offline comparison. Vectors live in memory (numpy) here; if this
approach ships, the contract requires storing them in embedded Chroma with a
committed index (CONTRACT.md section 5), built by scripts/build_index.py.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .catalog import Assessment, Catalog
from .retrieval import Retriever

EMBED_MODEL = "text-embedding-3-small"
CACHE = Path(__file__).resolve().parent.parent / "eval" / "cache" / "catalog_embeddings.json"


def _client():
    from openai import OpenAI

    return OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), base_url=os.environ.get("OPENAI_BASE_URL"), timeout=20)


def embed(texts: list[str]) -> np.ndarray:
    out = []
    import time

    for i in range(0, len(texts), 32):
        for attempt in range(4):  # endpoint returned a transient 403 on large batches
            try:
                r = _client().embeddings.create(model=EMBED_MODEL, input=texts[i : i + 32])
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        out += [d.embedding for d in r.data]
    v = np.array(out, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


class HybridRetriever(Retriever):
    def __init__(self, catalog: Catalog, rrf_k: int = 60) -> None:
        super().__init__(catalog)
        self.rrf_k = rrf_k
        if CACHE.exists():
            self.vecs = np.array(json.loads(CACHE.read_text()), dtype=np.float32)
        else:
            self.vecs = embed([a.search_text() for a in catalog.items])
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(self.vecs.tolist()))

    def dense(self, query: str, k: int = 30) -> list[Assessment]:
        q = embed([query[:6000]])[0]
        sims = self.vecs @ q
        return [self.catalog.items[i] for i in np.argsort(-sims)[:k]]

    def candidate_pool(self, query: str, k_bm25: int = 30, per_token: int = 3, limit: int = 60) -> list[Assessment]:
        lexical = super().candidate_pool(query, k_bm25, per_token, limit=limit)
        dense = self.dense(query, 30)
        score: dict[str, float] = {}
        items: dict[str, Assessment] = {}
        for ranked in (lexical, dense):
            for r, a in enumerate(ranked):
                score[a.url] = score.get(a.url, 0.0) + 1.0 / (self.rrf_k + r + 1)
                items[a.url] = a
        order = sorted(score, key=score.get, reverse=True)[:limit]
        return [items[u] for u in order]
