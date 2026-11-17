"""
retrieval.py
============
6 metode retrieval yang dibandingkan pada penelitian ini, masing-masing bisa
dijalankan pada salah satu dari 3 collection (semantic / hierarchical / hybrid):

  1. sparse           -> SPLADE saja
  2. dense             -> BGE-M3 saja
  3. hybrid            -> dense + sparse difusi pakai Reciprocal Rank Fusion (RRF)
  4. sparse_reranker   -> sparse -> CrossEncoder reranker (BAAI/bge-reranker-base)
  5. dense_reranker    -> dense  -> CrossEncoder reranker
  6. hybrid_reranker   -> hybrid -> CrossEncoder reranker
"""

from __future__ import annotations

# ── path bootstrap ──────────────────────────────────────────────────────
# Modul ini ada di src/, sedangkan config.py ada satu level di atasnya (root
# project). Baris berikut menambahkan root project & folder src/ ke sys.path
# supaya "import config" dan import antar-modul di src/ (mis. "from cleaning
# import ...") tetap jalan, baik dijalankan lewat main.ipynb, python -m, atau
# dieksekusi langsung sebagai skrip.
import sys as _sys
from pathlib import Path as _Path

_THIS_DIR = _Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
for _p in (_PROJECT_ROOT, _THIS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

from typing import Any, Dict, List, Optional, Tuple

from functools import lru_cache

import config
from ingestion import DEVICE, get_dense_model, get_qdrant_client, get_splade_model

_reranker = None


def get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        print(f"[retrieval] Loading reranker: {config.RERANKER_MODEL_NAME} ({DEVICE})")
        _reranker = CrossEncoder(config.RERANKER_MODEL_NAME, device=DEVICE, max_length=config.MODEL_MAX_TOKENS)
    return _reranker


# ──────────────────────────────────────────────────────────────────────────
# QUERY ENCODING
# ──────────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=8192)
def _embed_dense_cached(query: str) -> List[float]:
    model = get_dense_model()
    return model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0].tolist()


@lru_cache(maxsize=8192)
def _embed_sparse_cached(query: str):
    return get_splade_model().encode([query])[0]


def embed_dense_query(query: str) -> List[float]:
    # query yang sama dipakai oleh 4 metode x 3 koleksi, jadi di-cache supaya hanya di-encode sekali
    return _embed_dense_cached(query.strip())


def embed_sparse_query(query: str):
    return _embed_sparse_cached(query.strip())


def _payload_text(payload: Dict[str, Any]) -> str:
    return payload.get("page_content") or payload.get("text") or ""


def _chunk_uid(payload: Dict[str, Any]) -> Tuple[str, Any]:
    source_file = payload.get("source_file", "")
    chunk_index = payload.get("chunk_index")
    return source_file, chunk_index if chunk_index is not None else _payload_text(payload)[:200]


# ──────────────────────────────────────────────────────────────────────────
# BASE SEARCHES
# ──────────────────────────────────────────────────────────────────────────

def dense_search(collection: str, query: str, top_k: int = config.RETRIEVE_K_DEFAULT, client=None) -> List[Dict[str, Any]]:
    client = client or get_qdrant_client(collection)
    vector = embed_dense_query(query)

    hits = client.query_points(
        collection_name=collection,
        query=vector,
        using=config.DENSE_VECTOR_NAME,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points

    results = []
    for h in hits:
        payload = h.payload or {}
        results.append({
            "id": h.id,
            "text": _payload_text(payload),
            "payload": payload,
            "dense_score": float(h.score or 0),
            "sparse_score": 0.0,
        })
    return results


def sparse_search(collection: str, query: str, top_k: int = config.RETRIEVE_K_DEFAULT, client=None) -> List[Dict[str, Any]]:
    client = client or get_qdrant_client(collection)
    sparse_vec = embed_sparse_query(query)

    hits = client.query_points(
        collection_name=collection,
        query=sparse_vec,
        using=config.SPARSE_VECTOR_NAME,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    ).points

    results = []
    for h in hits:
        payload = h.payload or {}
        results.append({
            "id": h.id,
            "text": _payload_text(payload),
            "payload": payload,
            "dense_score": 0.0,
            "sparse_score": float(h.score or 0),
        })
    return results


def reciprocal_rank_fusion(
    dense_results: List[Dict[str, Any]],
    sparse_results: List[Dict[str, Any]],
    k: int = config.RRF_K,
) -> List[Dict[str, Any]]:
    fused: Dict[Tuple[str, Any], Dict[str, Any]] = {}

    for rank, doc in enumerate(dense_results):
        uid = _chunk_uid(doc.get("payload", {}) or {})
        if uid not in fused:
            fused[uid] = {"doc": dict(doc), "rrf_score": 0.0}
        fused[uid]["rrf_score"] += 1.0 / (k + rank + 1)
        fused[uid]["doc"]["dense_score"] = max(fused[uid]["doc"].get("dense_score", 0), doc.get("dense_score", 0))

    for rank, doc in enumerate(sparse_results):
        uid = _chunk_uid(doc.get("payload", {}) or {})
        if uid not in fused:
            fused[uid] = {"doc": dict(doc), "rrf_score": 0.0}
        fused[uid]["rrf_score"] += 1.0 / (k + rank + 1)
        fused[uid]["doc"]["sparse_score"] = max(fused[uid]["doc"].get("sparse_score", 0), doc.get("sparse_score", 0))

    out = []
    for item in fused.values():
        d = item["doc"]
        d["rrf_score"] = item["rrf_score"]
        out.append(d)

    out.sort(key=lambda x: x["rrf_score"], reverse=True)
    return out


def hybrid_search(
    collection: str,
    query: str,
    top_k: int = config.RETRIEVE_K_DEFAULT,
    client=None,
) -> List[Dict[str, Any]]:
    client = client or get_qdrant_client(collection)
    dense_results = dense_search(collection, query, top_k=top_k, client=client)
    sparse_results = sparse_search(collection, query, top_k=top_k, client=client)
    return reciprocal_rank_fusion(dense_results, sparse_results)[:top_k]


def rerank(query: str, docs: List[Dict[str, Any]], top_k: int = config.TOP_K_DEFAULT) -> List[Dict[str, Any]]:
    if not docs:
        return []
    reranker = get_reranker()
    pairs = [(query, d.get("text", "")) for d in docs]
    scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)

    reranked = []
    for score, doc in sorted(zip(scores, docs), key=lambda x: x[0], reverse=True)[:top_k]:
        d = dict(doc)
        d["rerank_score"] = float(score)
        reranked.append(d)
    return reranked


# ──────────────────────────────────────────────────────────────────────────
# UNIFIED DISPATCHER
# ──────────────────────────────────────────────────────────────────────────

def retrieve(
    collection: str,
    query: str,
    method: str,
    top_k: int = config.TOP_K_DEFAULT,
    retrieve_k: Optional[int] = None,
    client=None,
) -> List[Dict[str, Any]]:
    """Jalankan satu metode retrieval.

    Sesuai Bab 3: ambil `retrieve_k` (=20) kandidat teratas dari metode dasar (untuk hybrid: 20 dari
    dense + 20 dari sparse, difusi RRF, lalu dipotong 20), reranker (bila ada) menyusun ulang ke-20
    kandidat itu, dan `top_k` (=5) hasil akhir yang dikembalikan untuk dievaluasi.
    """
    if method not in config.RETRIEVAL_METHODS:
        raise ValueError(f"Metode retrieval tidak dikenal: {method}. Pilihan: {config.RETRIEVAL_METHODS}")

    client = client or get_qdrant_client(collection)
    retrieve_k = retrieve_k or config.RETRIEVE_K_DEFAULT
    if retrieve_k < top_k:
        raise ValueError(f"retrieve_k ({retrieve_k}) tidak boleh lebih kecil dari top_k ({top_k}).")

    base = method.replace("_reranker", "")
    if base == "sparse":
        candidates = sparse_search(collection, query, top_k=retrieve_k, client=client)
    elif base == "dense":
        candidates = dense_search(collection, query, top_k=retrieve_k, client=client)
    else:
        candidates = hybrid_search(collection, query, top_k=retrieve_k, client=client)

    if method.endswith("_reranker"):
        return rerank(query, candidates, top_k=top_k)
    return candidates[:top_k]


def display_results(results: List[Dict[str, Any]], max_preview_chars: int = 300) -> None:
    print("\n" + "=" * 80)
    if not results:
        print("Tidak ada hasil.")
        return
    for i, r in enumerate(results, 1):
        payload = r.get("payload", {}) or {}
        print(f"\n[{i}] {payload.get('mata_pelajaran', '-')} | Kelas {payload.get('kelas', '-')} | "
              f"Hal.{payload.get('page', '-')} | source={payload.get('source_file', '-')}")
        scores = []
        if "dense_score" in r:
            scores.append(f"dense={r['dense_score']:.4f}")
        if "sparse_score" in r:
            scores.append(f"sparse={r['sparse_score']:.4f}")
        if "rrf_score" in r:
            scores.append(f"rrf={r['rrf_score']:.4f}")
        if "rerank_score" in r:
            scores.append(f"rerank={r['rerank_score']:.4f}")
        print("    Score:", " | ".join(scores))
        text = r.get("text", "")
        preview = text[:max_preview_chars] + ("..." if len(text) > max_preview_chars else "")
        print(f"    {preview}")
    print("=" * 80)


if __name__ == "__main__":
    res = retrieve("hybrid", "contoh query", "hybrid_reranker", top_k=5)
    display_results(res)
