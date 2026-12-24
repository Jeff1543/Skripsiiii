"""
ingestion.py
============
Tahap "ingestion" = embedding (dense + sparse) lalu upsert ke Qdrant.

- Dense embedding  : BAAI/bge-m3 (sentence-transformers)
- Sparse embedding : SPLADE (naver/splade-cocondenser-ensembledistil) -- BUKAN BM25
- Vector DB        : Qdrant, dengan 2 named vector per point ("dense" & "sparse")

PENTING: konfigurasi ingestion (model, ukuran vector, nama named-vector, dsb) DIBUAT
SAMA PERSIS untuk ketiga collection (semantic / hierarchical / hybrid) supaya
perbandingan retrieval antar strategi chunking benar-benar adil (apple-to-apple).
Yang membedakan ketiga collection HANYA isi chunk-nya (hasil chunking.py).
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

import json
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import torch
from tqdm.auto import tqdm

import config

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Ukuran sub-batch di dalam satu batch ingestion. Turunkan (mis. 4) jika masih Out-Of-Memory di GPU 4 GB.
_SPLADE_SUB_BATCH = 8
_DENSE_SUB_BATCH = 8

# ──────────────────────────────────────────────────────────────────────────
# SPLADE ENCODER (sparse)
# ──────────────────────────────────────────────────────────────────────────

class SpladeEncoder:
    def __init__(self, model_name: str = config.SPARSE_MODEL_NAME, device: str = DEVICE):
        from transformers import AutoModelForMaskedLM, AutoTokenizer

        self.device = device
        print(f"[ingestion] Loading SPLADE encoder: {model_name} ({device})")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForMaskedLM.from_pretrained(model_name).to(device)
        if device == "cuda":
            self.model.half()          # fp16: separuh memori & jauh lebih cepat; cukup akurat untuk SPLADE
        self.model.eval()
        print("[ingestion] SPLADE encoder ready.")

    @torch.no_grad()
    def encode(self, texts: List[str], max_length: int = 512, sub_batch: int = _SPLADE_SUB_BATCH):
        """Logits SPLADE berukuran (batch x token x 30.522); diproses per sub-batch supaya tidak
        membanjiri VRAM. Token padding di-mask sebelum max-pooling."""
        from qdrant_client.http import models as qmodels

        results = []
        for start in range(0, len(texts), sub_batch):
            part = texts[start:start + sub_batch]
            inputs = self.tokenizer(
                part, padding=True, truncation=True, max_length=max_length, return_tensors="pt"
            ).to(self.device)

            logits = self.model(**inputs).logits
            weights = torch.log1p(torch.relu(logits)) * inputs["attention_mask"].unsqueeze(-1)
            sparse_vecs = torch.max(weights, dim=1).values.float().cpu()
            del logits, weights

            for vec in sparse_vecs:
                idx = torch.nonzero(vec > 0, as_tuple=True)[0]
                val = vec[idx]
                results.append(qmodels.SparseVector(indices=idx.tolist(), values=val.tolist()))
        return results


# ──────────────────────────────────────────────────────────────────────────
# MODEL SINGLETONS (dipakai juga oleh retrieval.py, supaya model tidak dobel di-load)
# ──────────────────────────────────────────────────────────────────────────

_dense_model = None
_splade_encoder: Optional[SpladeEncoder] = None


def get_dense_model():
    global _dense_model
    if _dense_model is None:
        from sentence_transformers import SentenceTransformer

        print(f"[ingestion] Loading dense model: {config.DENSE_MODEL_NAME} ({DEVICE})")
        _dense_model = SentenceTransformer(config.DENSE_MODEL_NAME, device=DEVICE)
        if DEVICE == "cuda":
            _dense_model.half()        # fp16
        print("[ingestion] Dense model ready.")
    return _dense_model


def get_splade_model() -> SpladeEncoder:
    global _splade_encoder
    if _splade_encoder is None:
        _splade_encoder = SpladeEncoder(config.SPARSE_MODEL_NAME, DEVICE)
    return _splade_encoder


# ──────────────────────────────────────────────────────────────────────────
# QDRANT CLIENT
# ──────────────────────────────────────────────────────────────────────────

_qdrant_clients: Dict[Any, Any] = {}


def _strategy_of(collection: Optional[str]) -> Optional[str]:
    if collection is None:
        return None
    for strategy, name in config.COLLECTIONS.items():
        if name == collection:
            return strategy
    return collection if collection in config.COLLECTIONS else None


def get_qdrant_client(collection: Optional[str] = None):
    """Client Qdrant untuk `collection` (nama collection atau nama strategi). Satu client dipakai bersama
    (di-cache) untuk collection yang berada di cluster yang sama, mis. hierarchical + hybrid di cluster 1."""
    from qdrant_client import QdrantClient

    url, api_key = config.qdrant_settings(_strategy_of(collection) if collection else None)
    cache_key = (url, api_key) if url else ("lokal",)
    if cache_key in _qdrant_clients:
        return _qdrant_clients[cache_key]

    if url:
        host = url.split("://")[-1].split("/")[0]
        print(f"[ingestion] Connecting ke Qdrant server: {host}" + ("" if api_key else "  (tanpa API key!)"))
        client = QdrantClient(url=url, api_key=api_key, timeout=config.QDRANT_TIMEOUT)
    else:
        config.QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
        print(f"[ingestion] Menggunakan Qdrant lokal (persist di disk): {config.QDRANT_LOCAL_PATH}")
        client = QdrantClient(path=str(config.QDRANT_LOCAL_PATH))
    _qdrant_clients[cache_key] = client
    return client


def check_qdrant_connections() -> List[Dict[str, Any]]:
    """Cek koneksi tiap strategi: cluster mana, collection sudah ada atau belum, dan jumlah point.
    Aman dipanggil kapan saja (tidak mengubah data, tidak mencetak API key)."""
    rows = []
    for strategy in config.CHUNKING_STRATEGIES:
        name = config.COLLECTIONS[strategy]
        row: Dict[str, Any] = {"strategy": strategy, "collection": name, "cluster": config.QDRANT_CLUSTER_OF.get(strategy)}
        try:
            url, _ = config.qdrant_settings(strategy)
            row["server"] = url.split("://")[-1].split("/")[0] if url else "lokal"
            client = get_qdrant_client(name)
            exists = client.collection_exists(name)
            row["exists"] = bool(exists)
            row["points"] = int(client.count(name, exact=True).count) if exists else 0
            row["status"] = "OK"
        except Exception as e:                                   # tampilkan alasan singkat, jangan menghentikan pengecekan
            row.update({"exists": False, "points": 0, "status": f"GAGAL: {type(e).__name__}: {str(e)[:120]}"})
        rows.append(row)
        print(f"[qdrant] {strategy:12s} cluster={row['cluster']} server={row.get('server', '-')} "
              f"collection={'ada' if row['exists'] else 'belum ada'} points={row['points']} -> {row['status']}")
    return rows


def create_collection(client, collection_name: str, recreate: bool = True) -> None:
    from qdrant_client.http import models as qmodels

    existing = [c.name for c in client.get_collections().collections]

    if collection_name in existing:
        if recreate:
            print(f"[ingestion] Collection '{collection_name}' sudah ada, menghapus dulu...")
            client.delete_collection(collection_name=collection_name)
        else:
            print(f"[ingestion] Collection '{collection_name}' sudah ada, dilewati (recreate=False).")
            return

    print(f"[ingestion] Membuat collection baru: {collection_name}")
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            config.DENSE_VECTOR_NAME: qmodels.VectorParams(
                size=config.DENSE_VECTOR_SIZE,
                distance=qmodels.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(
                index=qmodels.SparseIndexParams(on_disk=False)
            )
        },
        optimizers_config=qmodels.OptimizersConfigDiff(default_segment_number=4),
    )


# ──────────────────────────────────────────────────────────────────────────
# LOAD CHUNKS
# ──────────────────────────────────────────────────────────────────────────

def load_chunks_from_dir(chunks_dir: Path) -> Iterator[Dict[str, Any]]:
    files = sorted(Path(chunks_dir).glob("*.jsonl"))
    for file in files:
        with open(file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                page_content = obj.get("page_content") or obj.get("content") or ""
                if not page_content.strip():
                    continue
                metadata = obj.get("metadata", {}) or {}
                yield {"page_content": page_content, **metadata}


# ──────────────────────────────────────────────────────────────────────────
# ID CHUNK DETERMINISTIK
# ──────────────────────────────────────────────────────────────────────────
# ID dibuat dari (collection, source_file, chunk_index) sehingga ingestion ulang menghasilkan ID
# yang sama (hasil eksperimen bisa direproduksi / dibandingkan antar run). Sebelumnya uuid4 acak.
_ID_NAMESPACE = uuid.UUID("6f1c0a52-4b1e-4c57-9a0e-5a1d3c9b7e10")


def make_point_id(collection: str, source_file: str, chunk_index: int) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, f"{collection}|{source_file}|{chunk_index}"))


# ──────────────────────────────────────────────────────────────────────────
# ENCODE + UPSERT
# ──────────────────────────────────────────────────────────────────────────

def _encode_batch(batch: List[Dict[str, Any]], dense_model, splade_model, collection_name: str = ""):
    from qdrant_client.http import models as qmodels

    texts = [d["page_content"] for d in batch]
    dense_vectors = dense_model.encode(
        texts,
        batch_size=_DENSE_SUB_BATCH,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    sparse_vectors = splade_model.encode(texts)

    points = []
    for payload, dense_vec, sparse_vec in zip(batch, dense_vectors, sparse_vectors):
        points.append(
            qmodels.PointStruct(
                id=make_point_id(collection_name, payload.get("source_file", ""), payload.get("chunk_index", 0)),
                vector={
                    config.DENSE_VECTOR_NAME: dense_vec.tolist(),
                    config.SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload=payload,
            )
        )
    return points


def _existing_ids(client, collection_name: str) -> set:
    """ID point yang sudah ada di collection (untuk resume tanpa meng-encode ulang)."""
    ids, offset = set(), None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name, limit=2000, offset=offset,
            with_payload=False, with_vectors=False,
        )
        ids.update(str(p.id) for p in points)
        if offset is None:
            return ids


def ingest_chunks(
    client,
    collection_name: str,
    chunks_dir: Path,
    batch_size: int = config.INGEST_BATCH_SIZE,
    resume: bool = True,
) -> int:
    dense_model = get_dense_model()
    splade_model = get_splade_model()

    all_docs = list(load_chunks_from_dir(chunks_dir))
    print(f"[ingestion] {len(all_docs)} chunk ditemukan di '{chunks_dir}' untuk collection '{collection_name}'")

    if resume:                                    # lewati chunk yang sudah masuk (ID deterministik)
        done = _existing_ids(client, collection_name)
        if done:
            all_docs = [
                d for d in all_docs
                if make_point_id(collection_name, d.get("source_file", ""), d.get("chunk_index", 0)) not in done
            ]
            print(f"[ingestion] Resume: {len(done)} point sudah ada, sisa {len(all_docs)} chunk.")

    # urutkan menurut panjang teks -> padding dalam batch minimal -> jauh lebih cepat.
    # Aman: ID point tidak bergantung pada urutan upsert.
    all_docs.sort(key=lambda d: len(d["page_content"]))

    total = 0
    for start in tqdm(range(0, len(all_docs), batch_size), desc=f"Ingest -> {collection_name}", unit="batch"):
        batch = all_docs[start:start + batch_size]
        points = _encode_batch(batch, dense_model, splade_model, collection_name)
        client.upsert(collection_name=collection_name, points=points)
        total += len(points)
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    print(f"[ingestion] Selesai upsert {total} points ke collection '{collection_name}'")
    return total

def _count_chunks(chunks_dir: Path) -> int:
    """Jumlah chunk di folder jsonl (dibaca saja, tanpa memuat model)."""
    total = 0
    for f in chunks_dir.glob("*.jsonl"):
        with open(f, encoding="utf-8") as fh:
            total += sum(1 for line in fh if line.strip())
    return total

def ingest_strategy(strategy: str, recreate: bool = True, client=None, reuse: bool = True) -> int:
    """Ingest satu strategi ke Qdrant.

    reuse=True (default): kalau collection sudah ada dan berisi data, TIDAK dihapus.
      - jumlah titik >= jumlah chunk  -> dilewati (hanya dibaca; model tidak dimuat).
      - jumlah titik <  jumlah chunk  -> hanya chunk yang belum ada yang di-embed dan ditambahkan.
      `recreate` diabaikan selama reuse=True.
    reuse=False: perilaku lama -- `recreate=True` menghapus collection lalu mengisi ulang dari nol.

    Return: jumlah titik yang ditulis pada panggilan ini; kalau dilewati, jumlah titik yang sudah ada.
    """
    if strategy not in config.COLLECTIONS:
        raise ValueError(f"Strategi tidak dikenal: {strategy}")

    collection_name = config.COLLECTIONS[strategy]
    chunks_dir = config.CHUNKS_DIR / strategy

    if not chunks_dir.exists() or not any(chunks_dir.glob("*.jsonl")):
        raise FileNotFoundError(
            f"Belum ada chunk untuk strategi '{strategy}' di '{chunks_dir}'. "
            f"Jalankan chunking.run_chunking('{strategy}') dulu."
        )

    client = client or get_qdrant_client(collection_name)

    if reuse:
        existing = 0
        if client.collection_exists(collection_name):
            existing = int(client.count(collection_name, exact=True).count)
        if existing:
            n_chunks = _count_chunks(chunks_dir)
            if existing >= n_chunks:
                print(f"[ingestion] '{collection_name}' sudah berisi {existing} titik (chunk: {n_chunks}) "
                      f"-> dilewati, tidak ditulis ulang. Pakai reuse=False untuk mengisi ulang.")
                return existing
            print(f"[ingestion] '{collection_name}' baru berisi {existing} dari {n_chunks} chunk "
                  f"-> hanya menambahkan yang belum ada.")
            return ingest_chunks(client, collection_name, chunks_dir)       # resume: collection tidak dihapus

    create_collection(client, collection_name, recreate=recreate)
    return ingest_chunks(client, collection_name, chunks_dir)


def ingest_all(recreate: bool = True, reuse: bool = True) -> Dict[str, int]:
    summary = {}
    for strategy in config.CHUNKING_STRATEGIES:                  # client dipilih per strategi (bisa beda cluster)
        summary[strategy] = ingest_strategy(strategy, recreate=recreate, reuse=reuse)
    return summary


if __name__ == "__main__":
    print(ingest_all())
