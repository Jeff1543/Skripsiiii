"""
analysis.py
===========
Pelengkap evaluasi:
  * retrieve_all_collections()  -> jalankan 1 query ke KETIGA collection x 6 metode, tandai chunk relevan
  * metric_tables()             -> tabel MRR / nDCG@5 / dst. (baris = chunking, kolom = metode retrieval)
  * metrics_by_query_type()     -> rata-rata metrik per jenis query (fakta, definisi, dst.)
  * metrics_by_chunking_long()  -> format panjang 18 konfigurasi, siap salin ke Bab 4
Label relevan = span ground truth (queries.json) yang di-overlap-kan ke chunk tiap collection
(config.RELEVANCE_MIN_OVERLAP), sama persis dengan yang dipakai evaluation.run_full_evaluation().
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_THIS_DIR = _Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
for _p in (_PROJECT_ROOT, _THIS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

import config
import evaluation

OUT_DIR = config.RESULT_DIR / "retrieval"


def retrieve_all_collections(
    query_id: Optional[str] = None,
    query_text: Optional[str] = None,
    queries: Optional[List[Dict[str, Any]]] = None,
    strategies: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    top_k: int = config.TOP_K_DEFAULT,
    save: bool = True,
) -> pd.DataFrame:
    """Retrieval satu query pada semua collection x semua metode.

    - `query_id` (mis. "B01-Q1"): pakai query dari ground truth -> kolom `relevan` terisi 1/0.
    - `query_text`: teks bebas -> `relevan` = NaN (tidak ada ground truth).
    Hasil per (chunking, metode) disimpan ke result/retrieval/<chunking>/<metode>.json.
    """
    import retrieval  # lazy: butuh torch/qdrant

    strategies = list(strategies or config.CHUNKING_STRATEGIES)
    methods = list(methods or config.RETRIEVAL_METHODS)

    q = None
    if query_id is not None:
        if queries is None:
            import groundtruth
            queries = groundtruth.load_queries(strict=True)
        q = next((x for x in queries if x["query_id"] == query_id), None)
        if q is None:
            raise KeyError(f"query_id '{query_id}' tidak ada di queries.json")
        query_text = q["query"]
    if not query_text:
        raise ValueError("Isi query_id atau query_text.")

    rows = []
    for st in strategies:
        rel = None
        if q is not None:
            rel = evaluation.relevant_chunks(q, evaluation.load_chunk_table(st))
        for m in methods:
            res = retrieval.retrieve(config.COLLECTIONS[st], query_text, m, top_k=top_k)
            if save:
                d = OUT_DIR / st
                d.mkdir(parents=True, exist_ok=True)
                with open(d / f"{m}.json", "w", encoding="utf-8") as f:
                    json.dump(res, f, ensure_ascii=False, indent=2, default=str)
            for rank, r in enumerate(res, 1):
                p = r.get("payload", {}) or {}
                key = (p.get("source_file", ""), p.get("chunk_index"))
                score = r.get("rerank_score", r.get("rrf_score", r.get("dense_score", r.get("sparse_score"))))
                rows.append({
                    "chunking": st, "retrieval": m, "rank": rank,
                    "relevan": (int(key in rel) if rel is not None else float("nan")),
                    "skor": score, "buku": p.get("source_file"), "halaman": p.get("page"),
                    "chunk_index": p.get("chunk_index"), "token": p.get("token_length"),
                    "cuplikan": (r.get("text") or p.get("text") or "")[:120].replace("\n", " "),
                })
    df = pd.DataFrame(rows)
    if save:
        df.to_csv(OUT_DIR / "contoh_query_semua_collection.csv", index=False)
    return df


def _load(per_query: Optional[pd.DataFrame]) -> pd.DataFrame:
    return per_query if per_query is not None else evaluation.load_per_query()


def metric_tables(metrics: Sequence[str] = ("mrr", "ndcg@5"), per_query: Optional[pd.DataFrame] = None) -> Dict[str, pd.DataFrame]:
    """metrik -> tabel (baris chunking, kolom metode retrieval), nilai = rata-rata seluruh query."""
    pq = _load(per_query)
    out = {}
    for m in metrics:
        t = pq.pivot_table(index="chunking", columns="retrieval", values=m, aggfunc="mean")
        out[m] = t.reindex(index=config.CHUNKING_STRATEGIES, columns=config.RETRIEVAL_METHODS).round(4)
    return out


def metrics_by_query_type(metric: str = "ndcg@5", per_query: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Rata-rata metrik per jenis query x chunking (rata-rata atas 6 metode retrieval)."""
    pq = _load(per_query)
    t = pq.pivot_table(index="query_type", columns="chunking", values=metric, aggfunc="mean")
    return t.reindex(columns=config.CHUNKING_STRATEGIES).round(4)


def metrics_by_chunking_long(per_query: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """18 baris (chunking x retrieval) dengan 5 metrik, urut seperti tabel Bab 4."""
    pq = _load(per_query)
    return evaluation.aggregate(pq)[["chunking", "retrieval"] + [m for m in config.METRICS]].round(4)