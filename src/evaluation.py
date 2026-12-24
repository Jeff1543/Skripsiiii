"""
evaluation.py
=============
Evaluasi 18 konfigurasi (3 strategi chunking x 6 metode retrieval) sesuai Bab 3:

  * query & ground truth SAMA untuk semua konfigurasi (175 query, ground truth = span dokumen)
  * relevansi chunk ditentukan dari OVERLAP karakter chunk dengan span ground truth
    (config.RELEVANCE_MIN_OVERLAP), jadi batas chunk yang berbeda antar strategi tidak
    memengaruhi validitas label
  * retrieval depth 20 kandidat, evaluasi pada Top-5
  * metrik: HitRate@5, Precision@5, Recall@5, MRR, nDCG@5 (+ latency sebagai info tambahan)
  * hasil disimpan PER QUERY (`per_query_results.csv`) -- dibutuhkan uji signifikansi
    (Wilcoxon / Friedman / Nemenyi), lihat significance.py -- dan diagregasi ke
    `evaluation_results.csv`

Catatan definisi:
  * Recall@5 = (#chunk relevan di Top-5) / (#semua chunk relevan di koleksi tsb untuk query itu).
    Karena strategi chunking berbeda memecah span ke jumlah chunk berbeda, penyebutnya bisa
    berbeda antar strategi -- ini bagian dari efek chunking yang diukur.
  * Query yang tidak punya satu pun chunk relevan di sebuah koleksi (mis. teksnya terbuang saat
    pembersihan chunk) tetap dihitung dengan skor 0 dan ditandai n_relevant = 0, supaya himpunan
    query tetap identik di seluruh konfigurasi (syarat uji berpasangan).
"""

from __future__ import annotations

# ── path bootstrap ──────────────────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path

_THIS_DIR = _Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
for _p in (_PROJECT_ROOT, _THIS_DIR):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

import config
from alignment import overlap_chars

ChunkKey = Tuple[str, int]          # (source_file, chunk_index) -- identitas chunk di dalam satu koleksi

PER_QUERY_PATH = config.RESULT_DIR / "per_query_results.csv"
AGGREGATE_PATH = config.RESULT_DIR / "evaluation_results.csv"
COVERAGE_PATH = config.EVAL_DIR / "relevance_coverage.csv"


# ──────────────────────────────────────────────────────────────────────────
# METRICS  (relevant: himpunan kunci chunk relevan; retrieved: daftar kunci terurut)
# ──────────────────────────────────────────────────────────────────────────

def hit_at_k(relevant: Set[ChunkKey], retrieved: Sequence[ChunkKey], k: int) -> int:
    return int(any(d in relevant for d in retrieved[:k]))


def precision_at_k(relevant: Set[ChunkKey], retrieved: Sequence[ChunkKey], k: int) -> float:
    if k == 0:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / k


def recall_at_k(relevant: Set[ChunkKey], retrieved: Sequence[ChunkKey], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(1 for d in retrieved[:k] if d in relevant) / len(relevant)


def mrr(relevant: Set[ChunkKey], retrieved: Sequence[ChunkKey]) -> float:
    for i, d in enumerate(retrieved, 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: Set[ChunkKey], retrieved: Sequence[ChunkKey], k: int) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, d in enumerate(retrieved[:k]) if d in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return float(dcg / idcg) if idcg > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────────
# RELEVANSI BERBASIS OVERLAP SPAN
# ──────────────────────────────────────────────────────────────────────────

def load_chunk_table(strategy: str, chunks_dir: Optional[Path] = None) -> Dict[str, List[Tuple[int, Optional[int], Optional[int]]]]:
    """source_file -> [(chunk_index, char_start, char_end), ...] dari result/chunks/<strategy>/*.jsonl."""
    chunks_dir = chunks_dir or (config.CHUNKS_DIR / strategy)
    files = sorted(Path(chunks_dir).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"Tidak ada chunk untuk '{strategy}' di {chunks_dir}. Jalankan chunking dulu.")
    table: Dict[str, List[Tuple[int, Optional[int], Optional[int]]]] = defaultdict(list)
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                meta = json.loads(line).get("metadata", {}) or {}
                table[meta["source_file"]].append((meta["chunk_index"], meta.get("char_start"), meta.get("char_end")))
    return table


def relevant_chunks(
    query: Dict[str, Any],
    chunk_table: Dict[str, List[Tuple[int, Optional[int], Optional[int]]]],
    min_overlap: float = config.RELEVANCE_MIN_OVERLAP,
) -> Set[ChunkKey]:
    """Chunk dianggap relevan bila irisannya dgn salah satu span >= min_overlap x min(len chunk, len span)."""
    rel: Set[ChunkKey] = set()
    for ci, cs, ce in chunk_table.get(query["source_file"], []):
        if cs is None or ce is None or ce <= cs:
            continue
        for sp in query["spans"]:
            sp_len = sp["char_end"] - sp["char_start"]
            denom = min(ce - cs, sp_len)
            if denom > 0 and overlap_chars((cs, ce), (sp["char_start"], sp["char_end"])) / denom >= min_overlap:
                rel.add((query["source_file"], ci))
                break
    return rel


def build_relevance_map(strategy: str, queries: List[Dict[str, Any]]) -> Dict[str, Set[ChunkKey]]:
    table = load_chunk_table(strategy)
    return {q["query_id"]: relevant_chunks(q, table) for q in queries}


def relevance_coverage(queries: List[Dict[str, Any]], strategies: Iterable[str] = config.CHUNKING_STRATEGIES) -> pd.DataFrame:
    """Per strategi: berapa query yang tidak punya chunk relevan & rata-rata #chunk relevan per query."""
    rows = []
    for st in strategies:
        rel = build_relevance_map(st, queries)
        n_rel = np.array([len(v) for v in rel.values()])
        rows.append({
            "chunking": st,
            "n_queries": len(queries),
            "n_without_relevant_chunk": int((n_rel == 0).sum()),
            "mean_relevant_chunks": float(n_rel.mean()) if len(n_rel) else 0.0,
            "max_relevant_chunks": int(n_rel.max()) if len(n_rel) else 0,
        })
    df = pd.DataFrame(rows)
    df.to_csv(COVERAGE_PATH, index=False)
    return df


# ──────────────────────────────────────────────────────────────────────────
# EVALUATION RUNNER
# ──────────────────────────────────────────────────────────────────────────

def _key(result: Dict[str, Any]) -> ChunkKey:
    p = result.get("payload", {}) or {}
    return (p.get("source_file", ""), p.get("chunk_index"))


def evaluate_combo(
    strategy: str,
    method: str,
    queries: List[Dict[str, Any]],
    relevance: Dict[str, Set[ChunkKey]],
    client=None,
    k: int = config.TOP_K_DEFAULT,
    retrieve_k: int = config.RETRIEVE_K_DEFAULT,
) -> pd.DataFrame:
    """Jalankan satu kombinasi (chunking x retrieval) pada semua query -> DataFrame, 1 baris per query."""
    import retrieval  # import di sini supaya modul ini bisa di-import tanpa torch/qdrant (mis. untuk analisis CSV)

    rows = []
    for q in queries:
        t0 = time.time()
        results = retrieval.retrieve(config.COLLECTIONS[strategy], q["query"], method, top_k=k, retrieve_k=retrieve_k, client=client)
        latency = time.time() - t0

        retrieved = [_key(r) for r in results]
        rel = relevance[q["query_id"]]
        rows.append({
            "chunking": strategy,
            "retrieval": method,
            "query_id": q["query_id"],
            "source_file": q["source_file"],
            "query_type": q["query_type"],
            "n_relevant": len(rel),
            f"hit@{k}": hit_at_k(rel, retrieved, k),
            f"precision@{k}": precision_at_k(rel, retrieved, k),
            f"recall@{k}": recall_at_k(rel, retrieved, k),
            "mrr": mrr(rel, retrieved),
            f"ndcg@{k}": ndcg_at_k(rel, retrieved, k),
            "latency": latency,
            "retrieved": json.dumps([f"{s}#{i}" for s, i in retrieved], ensure_ascii=False),
        })
    return pd.DataFrame(rows)


def aggregate(per_query: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata metrik per konfigurasi (+ simpangan baku nDCG, jumlah query tanpa chunk relevan)."""
    metrics = [m for m in config.METRICS if m in per_query.columns]
    g = per_query.groupby(["chunking", "retrieval"], sort=False)
    out = g[metrics + ["latency"]].mean()
    out["ndcg@5_std"] = g["ndcg@5"].std(ddof=1)
    out["n_queries"] = g.size()
    out["n_no_relevant"] = g["n_relevant"].apply(lambda s: int((s == 0).sum()))
    out = out.reset_index()
    out["chunking"] = pd.Categorical(out["chunking"], config.CHUNKING_STRATEGIES, ordered=True)
    out["retrieval"] = pd.Categorical(out["retrieval"], config.RETRIEVAL_METHODS, ordered=True)
    out = out.sort_values(["chunking", "retrieval"]).reset_index(drop=True)
    out["chunking"] = out["chunking"].astype(str)
    out["retrieval"] = out["retrieval"].astype(str)
    return out


def run_full_evaluation(
    queries: Optional[List[Dict[str, Any]]] = None,
    strategies: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    save: bool = True,
    client=None,
) -> pd.DataFrame:
    """Jalankan seluruh konfigurasi. Return tabel agregat; hasil per query disimpan di per_query_results.csv."""
    import groundtruth

    queries = queries if queries is not None else groundtruth.load_queries(strict=True)
    strategies = list(strategies or config.CHUNKING_STRATEGIES)
    methods = list(methods or config.RETRIEVAL_METHODS)
    # client=None -> retrieval memilih client per collection (hierarchical/hybrid di cluster 1, semantic di cluster 2)

    print(f"[evaluation] {len(queries)} query x {len(strategies)} chunking x {len(methods)} retrieval "
          f"| depth={config.RETRIEVE_K_DEFAULT}, Top-{config.TOP_K_DEFAULT}")

    parts = []
    for st in strategies:
        relevance = build_relevance_map(st, queries)
        n_zero = sum(1 for v in relevance.values() if not v)
        print(f"[evaluation] chunking='{st}': {n_zero} query tanpa chunk relevan "
              f"(rata-rata {np.mean([len(v) for v in relevance.values()]):.2f} chunk relevan/query)")
        for m in methods:
            print(f"[evaluation] -> {st} x {m}")
            parts.append(evaluate_combo(st, m, queries, relevance, client=client))

    per_query = pd.concat(parts, ignore_index=True)
    agg = aggregate(per_query)
    if save:
        per_query.to_csv(PER_QUERY_PATH, index=False)
        agg.to_csv(AGGREGATE_PATH, index=False)
        relevance_coverage(queries, strategies)
        print(f"[evaluation] Disimpan: {PER_QUERY_PATH.name}, {AGGREGATE_PATH.name}, {COVERAGE_PATH.name}")
    return agg

CANDIDATE_RECALL_PATH = config.EVAL_DIR / "candidate_recall.csv"
CANDIDATE_RECALL_PER_QUERY_PATH = config.EVAL_DIR / "candidate_recall_per_query.csv"


def run_candidate_recall(
    queries: Optional[List[Dict[str, Any]]] = None,
    strategies: Optional[Sequence[str]] = None,
    base_methods: Sequence[str] = ("sparse", "dense", "hybrid"),
    retrieve_k: int = config.RETRIEVE_K_DEFAULT,
    save: bool = True,
    client=None,
) -> pd.DataFrame:
    """Seberapa lengkap ke-`retrieve_k` (=20) kandidat SEBELUM reranker?

    Untuk tiap chunking x metode dasar (sparse/dense/hybrid): HitRate@20 dan Recall@20 dari kandidat tahap pertama.
    Ini batas atas reranker: reranker hanya menyusun ulang ke-20 kandidat itu, jadi HitRate@5 setelah reranking
    tidak bisa melebihi HitRate@20. Dibandingkan juga dengan HitRate@5 / Recall@5 tanpa reranker,
    selisihnya = chunk relevan di peringkat 6-20 yang berpeluang dinaikkan reranker.
    Variasi *_reranker memakai kandidat yang sama dgn metode dasarnya, jadi tidak dihitung ulang.
    """
    import groundtruth
    import retrieval

    queries = queries if queries is not None else groundtruth.load_queries(strict=True)
    strategies = list(strategies or config.CHUNKING_STRATEGIES)
    rows = []
    for st in strategies:
        relevance = build_relevance_map(st, queries)
        for m in base_methods:
            print(f"[candidate_recall] -> {st} x {m} (depth {retrieve_k})")
            for q in queries:
                res = retrieval.retrieve(config.COLLECTIONS[st], q["query"], m, top_k=retrieve_k, retrieve_k=retrieve_k, client=client)
                retrieved = [_key(r) for r in res]
                rel = relevance[q["query_id"]]
                rows.append({
                    "chunking": st, "retrieval": m, "query_id": q["query_id"], "query_type": q["query_type"],
                    "n_relevant": len(rel),
                    f"hit@{retrieve_k}": hit_at_k(rel, retrieved, retrieve_k),
                    f"recall@{retrieve_k}": recall_at_k(rel, retrieved, retrieve_k),
                    "hit@5": hit_at_k(rel, retrieved, 5),
                    "recall@5": recall_at_k(rel, retrieved, 5),
                })
    per_query = pd.DataFrame(rows)
    cols = [f"hit@{retrieve_k}", f"recall@{retrieve_k}", "hit@5", "recall@5"]
    agg = per_query.groupby(["chunking", "retrieval"], sort=False)[cols].mean().reset_index()
    agg["tambahan_hit_dari_peringkat_6_ke_depth"] = agg[f"hit@{retrieve_k}"] - agg["hit@5"]
    agg["n_queries"] = per_query.groupby(["chunking", "retrieval"], sort=False).size().values
    if save:
        per_query.to_csv(CANDIDATE_RECALL_PER_QUERY_PATH, index=False)
        agg.to_csv(CANDIDATE_RECALL_PATH, index=False)
        print(f"[candidate_recall] Disimpan: {CANDIDATE_RECALL_PATH.name}, {CANDIDATE_RECALL_PER_QUERY_PATH.name}")
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    return agg

def load_per_query(path: Path = PER_QUERY_PATH) -> pd.DataFrame:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan evaluation.run_full_evaluation() dulu.")
    return pd.read_csv(path)


if __name__ == "__main__":
    print(run_full_evaluation())