"""
config.py
==========
Konfigurasi terpusat untuk seluruh pipeline penelitian AITF RAG.
Semua modul (cleaning, chunking, ingestion, retrieval, evaluation, visualization)
membaca konfigurasi dari sini supaya eksperimen antar strategi tetap adil (apple-to-apple).

Struktur folder project:
    config.py         -> file ini (di root)
    main.ipynb         -> notebook full pipeline (di root)
    src/                -> semua modul pipeline (cleaning, chunking, ingestion,
                           retrieval, evaluation, visualization)
    dataset/          -> berisi folder-folder hasil ekstraksi tiap mapel
                          (mis. output_multimodal_<judul>/<judul>_FINAL_PAGINATED.md)
    result/           -> semua output pipeline disimpan di sini
        chunks/<strategy>/*.jsonl
        qdrant_db/
        evaluation/
        plots/

Untuk pakai Qdrant Cloud, isi `.env` di root project (lihat `.env.example`). Ada dua cara:
  * DUA cluster : QDRANT_URL_1 / QDRANT_API_KEY_1 (hierarchical + hybrid) dan
                  QDRANT_URL_2 / QDRANT_API_KEY_2 (semantic); pemetaannya di QDRANT_CLUSTER_OF
  * SATU cluster: QDRANT_URL / QDRANT_API_KEY (dipakai semua strategi). Kalau QDRANT_API_KEY tidak di-set,
                  dicoba membaca file `*_api_key.txt` di root project sebagai fallback.
Tanpa satu pun variabel di atas, dipakai Qdrant lokal di result/qdrant_db/.
"""

from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()  # baca file .env di root project kalau ada (QDRANT_URL, QDRANT_API_KEY, dst)
except ImportError:
    pass

# ──────────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent

DATASET_DIR = PROJECT_ROOT / "dataset"
RESULT_DIR = PROJECT_ROOT / "result"

CHUNKS_DIR = RESULT_DIR / "chunks"
QDRANT_LOCAL_PATH = RESULT_DIR / "qdrant_db"
EVAL_DIR = RESULT_DIR / "evaluation"
PLOTS_DIR = RESULT_DIR / "plots"
LOGS_DIR = RESULT_DIR / "logs"

# Aset penelitian yang TIDAK boleh hilang (query, ground truth, daftar buku) disimpan di luar
# `result/` dan `dataset/` karena kedua folder itu di-ignore git (lihat .gitignore).
GROUND_TRUTH_DIR = PROJECT_ROOT / "ground_truth"
BOOKS_FILE = PROJECT_ROOT / "dataset_books.txt"      # daftar source_file buku yang dipakai (1 nama per baris)
QUERY_FILE = GROUND_TRUTH_DIR / "queries.json"       # 175 query + span ground truth (dipakai SEMUA konfigurasi)

for _d in (RESULT_DIR, CHUNKS_DIR, EVAL_DIR, PLOTS_DIR, LOGS_DIR, GROUND_TRUTH_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Pola file hasil ekstraksi yang dipakai (sama seperti kode AITF sebelumnya)
FILE_PATTERN = "**/*FINAL_PAGINATED.md"

# ──────────────────────────────────────────────────────────────────────────
# DATASET (knowledge base)
# ──────────────────────────────────────────────────────────────────────────
# Hanya buku yang tercantum di BOOKS_FILE yang dipakai. Kalau file itu belum ada, cleaning.py
# membuatnya otomatis dengan aturan default: kelas 10 & bukan buku guru (BG).
EXPECTED_N_BOOKS = None     # None = ikuti jumlah buku di dataset_books.txt. Isi angka kalau mau dipaksa (mis. 25): load_dataset akan memperingatkan kalau beda
DATASET_KELAS = 10

# ──────────────────────────────────────────────────────────────────────────
# CHUNKING
# ──────────────────────────────────────────────────────────────────────────
# 3 strategi yang dibandingkan pada penelitian ini.
CHUNKING_STRATEGIES = ["semantic", "hierarchical", "hybrid"]

MIN_TOKENS = 150          # batas bawah token per chunk (chunk kependekan akan digabung)
MAX_TOKENS = 1000         # batas atas token per chunk, dihitung dgn tiktoken cl100k (chunk kepanjangan dipecah)
CHUNK_OVERLAP_SENTENCES = 1

# khusus semantic / hybrid chunking (breakpoint berbasis similarity embedding)
# Batas panjang yang dipahami model sparse (SPLADE) & reranker. Teks setelah token ke-512 dipotong
# diam-diam oleh tokenizer, jadi chunk yang lebih panjang "tidak terlihat" utuh oleh model tsb.
# Cek persentase chunk yang kena dengan diagnostics.truncation_report().
MODEL_MAX_TOKENS = 512

# Hybrid chunking: segmen heading yang lebih panjang dari ambang ini dipecah ulang secara semantic.
# Default = MAX_TOKENS (perilaku lama). Kalau hybrid hampir identik dengan hierarchical
# (lihat diagnostics.chunking_report), turunkan ambang ini atau MAX_TOKENS.
HYBRID_SEMANTIC_MIN_TOKENS = MAX_TOKENS

SEMANTIC_BREAKPOINT_PERCENTILE = 85
SEMANTIC_BUFFER_SIZE = 1

# ──────────────────────────────────────────────────────────────────────────
# EMBEDDING & VECTOR DB
# ──────────────────────────────────────────────────────────────────────────
# Nama collection Qdrant SENGAJA dibuat sama dengan nama strategi chunking-nya,
# dan menggunakan konfigurasi vector yang identik supaya perbandingan retrieval adil.
COLLECTIONS = {
    "semantic": "semantic",
    "hierarchical": "hierarchical",
    "hybrid": "hybrid",
}

DENSE_MODEL_NAME = "BAAI/bge-m3"
SPARSE_MODEL_NAME = "naver/splade-cocondenser-ensembledistil"   # SPLADE (bukan BM25)
RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
DENSE_VECTOR_SIZE = 1024

INGEST_BATCH_SIZE = 32

# Koneksi Qdrant dipilih per-strategi (lihat qdrant_settings di bawah):
#   1) mode DUA cluster  : QDRANT_URL_<n> + QDRANT_API_KEY_<n>, n dari QDRANT_CLUSTER_OF
#   2) mode SATU cluster : QDRANT_URL + QDRANT_API_KEY (legacy)
#   3) mode LOKAL        : tidak ada satu pun URL di atas -> Qdrant lokal (persist di disk)
# API key tidak pernah di-hardcode di kode maupun dicetak ke log.

# Strategi chunking -> nomor cluster. Ubah di sini kalau pembagian cluster berubah.
QDRANT_CLUSTER_OF = {
    "hierarchical": 1,
    "hybrid": 1,
    "semantic": 2,
}


def _read_api_key_file(project_root: Path) -> str | None:
    candidates = sorted(project_root.glob("*_api_key.txt"))
    if not candidates:
        return None
    try:
        key = candidates[0].read_text(encoding="utf-8").strip()
        return key or None
    except OSError:
        return None


def _env(name: str) -> str | None:
    """Baca variabel lingkungan; spasi dan tanda kutip di sekeliling nilai (mis. di .env) dibuang."""
    v = os.getenv(name)
    if v is None:
        return None
    v = v.strip().strip("'\"").strip()
    return v or None


def qdrant_settings(strategy: str | None = None) -> tuple[str | None, str | None]:
    """(url, api_key) Qdrant untuk koleksi milik `strategy`. (None, None) berarti mode lokal."""
    cluster_ids = sorted(set(QDRANT_CLUSTER_OF.values()))
    if any(_env(f"QDRANT_URL_{i}") for i in cluster_ids):                      # mode dua cluster
        n = QDRANT_CLUSTER_OF.get(strategy) if strategy else None
        if n is None:
            raise RuntimeError(
                "Mode dua cluster aktif, jadi koneksi harus ditentukan per koleksi: panggil "
                "get_qdrant_client('<nama collection>')."
            )
        url = _env(f"QDRANT_URL_{n}")
        if not url:
            raise RuntimeError(
                f"QDRANT_URL_{n} belum diisi di .env, padahal dibutuhkan untuk strategi '{strategy}' "
                f"(cluster {n}). Isi QDRANT_URL_{n} dan QDRANT_API_KEY_{n}."
            )
        return url.rstrip("/"), _env(f"QDRANT_API_KEY_{n}")
    url = _env("QDRANT_URL")                                                   # mode satu cluster
    if url:
        return url.rstrip("/"), _env("QDRANT_API_KEY") or _read_api_key_file(PROJECT_ROOT)
    return None, None                                                          # mode lokal


# Dipertahankan untuk kompatibilitas (mode satu cluster)
QDRANT_URL = _env("QDRANT_URL")
QDRANT_API_KEY = _env("QDRANT_API_KEY") or _read_api_key_file(PROJECT_ROOT)
QDRANT_TIMEOUT = 1800

# ──────────────────────────────────────────────────────────────────────────
# RETRIEVAL  (sesuai Bab 3: retrieval depth 20 kandidat, evaluasi pada Top-5)
# ──────────────────────────────────────────────────────────────────────────
# 6 metode retrieval yang dibandingkan.
RETRIEVAL_METHODS = [
    "sparse",
    "dense",
    "hybrid",
    "sparse_reranker",
    "dense_reranker",
    "hybrid_reranker",
]

RETRIEVE_K_DEFAULT = 20     # retrieval depth: kandidat per metode (sebelum reranking / fusion dipotong)
TOP_K_DEFAULT = 5           # jumlah hasil akhir yang dievaluasi (Top-5)
RRF_K = 60                  # konstanta Reciprocal Rank Fusion

# ──────────────────────────────────────────────────────────────────────────
# GROUND TRUTH & EVALUASI
# ──────────────────────────────────────────────────────────────────────────
QUERIES_PER_BOOK = 7                 # query per buku
QUERY_TYPE_COMPOSITION = {          # per buku; total harus = QUERIES_PER_BOOK
    "fakta": 2,
    "definisi": 2,
    "hubungan": 1,
    "bagian_tertentu": 1,
    "konteks_luas": 1,
}
# Total query yang diharapkan = QUERIES_PER_BOOK x jumlah buku di dataset_books.txt (7 x 25 = 175 di skripsi);
# dihitung di groundtruth.validate_queries, tidak ditulis mati di sini.

# Sebuah chunk dianggap relevan terhadap query bila irisan karakternya dgn span ground truth
#   >= RELEVANCE_MIN_OVERLAP * min(panjang chunk, panjang span).
# (min() dipakai supaya chunk besar yang memuat seluruh span, maupun chunk kecil yang berada
#  penuh di dalam span, sama-sama dihitung relevan.)
RELEVANCE_MIN_OVERLAP = 0.5

# Validasi guru: proporsi query yang dinilai ulang (target skripsi 20-30%).
TEACHER_VALIDATION_FRACTION = 0.25
# Bila diisi (mis. 1): tiap mata pelajaran diwakili N query (mengalahkan FRACTION). None -> pakai FRACTION.
TEACHER_QUERIES_PER_MAPEL = 1

EVAL_RANDOM_SEED = 42
METRICS = ["hit@5", "precision@5", "recall@5", "mrr", "ndcg@5"]