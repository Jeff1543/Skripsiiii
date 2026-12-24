"""
chunking.py
===========
Implementasi 3 strategi chunking yang dibandingkan pada penelitian ini:

1. semantic      -> memecah teks berdasarkan titik potong (breakpoint) similarity
                     embedding antar kalimat (metode percentile-based semantic
                     chunking), TANPA memperhatikan struktur heading dokumen.
2. hierarchical  -> memecah teks mengikuti struktur heading Markdown
                     (BAB / Sub-bab / halaman), mempertahankan metadata hierarki.
3. hybrid        -> gabungan keduanya: potong dulu berdasarkan struktur heading,
                     lalu SETIAP segmen yang masih terlalu panjang dipecah lagi
                     secara semantic (bukan dipotong buta berdasar jumlah token).

Ketiga strategi memakai:
- pembersihan chunk yang sama  (cleaning.ChunkContentCleaner)
- token stabilization yang sama (split chunk kepanjangan / gabung chunk kependekan)
- skema metadata yang sama, supaya hasilnya bisa dibandingkan secara adil
  di tahap ingestion & retrieval.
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

import bisect
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from alignment import DocIndex, align_chunk_texts
from cleaning import ChunkContentCleaner, CleanedDocument, load_dataset

# ──────────────────────────────────────────────────────────────────────────
# TOKEN COUNTER (dengan fallback kalau tiktoken tidak bisa akses internet)
# ──────────────────────────────────────────────────────────────────────────

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")

    def count_tokens(text: str) -> int:
        return len(_ENCODING.encode(text or "", disallowed_special=()))

except Exception:
    def count_tokens(text: str) -> int:
        return len((text or "").split())


# ──────────────────────────────────────────────────────────────────────────
# CHUNK DATACLASS
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────
# SENTENCE SPLITTING (dipakai semantic & hybrid chunker)
# ──────────────────────────────────────────────────────────────────────────

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u00c0-\u017f])")


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    raw = _SENTENCE_SPLIT_RE.split(text)
    return [s.strip() for s in raw if s.strip()]


# ──────────────────────────────────────────────────────────────────────────
# EMBEDDER (dipakai untuk breakpoint semantic chunking)
# Model SAMA dengan dense embedding model yang dipakai di ingestion & retrieval
# (BAAI/bge-m3) supaya representasi semantic konsisten di seluruh pipeline.
# ──────────────────────────────────────────────────────────────────────────

_embedder = None


def get_chunking_embedder():
    """Lazy singleton loader untuk sentence embedder dipakai semantic chunking."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[chunking] Loading embedder untuk semantic breakpoint: {config.DENSE_MODEL_NAME} ({device})")
        _embedder = SentenceTransformer(config.DENSE_MODEL_NAME, device=device)
    return _embedder


def _cosine_sim_matrix_consecutive(embeddings: np.ndarray) -> List[float]:
    sims = []
    for i in range(len(embeddings) - 1):
        a, b = embeddings[i], embeddings[i + 1]
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-8
        sims.append(float(np.dot(a, b) / denom))
    return sims


def semantic_group_sentences(
    sentences: List[str],
    embedder=None,
    breakpoint_percentile: int = config.SEMANTIC_BREAKPOINT_PERCENTILE,
    buffer_size: int = config.SEMANTIC_BUFFER_SIZE,
) -> List[str]:
    """Kelompokkan kalimat jadi beberapa segmen berdasarkan titik potong similarity.

    Teknik: setiap kalimat digabung dengan tetangga (buffer) sebelum di-embed supaya
    representasinya punya konteks lokal, lalu dihitung jarak (1 - cosine similarity)
    antar kalimat berurutan. Kalimat dipotong jadi segmen baru pada titik dengan jarak
    di atas persentil tertentu (breakpoint_percentile) dari seluruh jarak dalam dokumen.
    """
    if len(sentences) <= 1:
        return ["\n".join(sentences)] if sentences else []

    embedder = embedder or get_chunking_embedder()

    combined = []
    for i in range(len(sentences)):
        lo = max(0, i - buffer_size)
        hi = min(len(sentences), i + buffer_size + 1)
        combined.append(" ".join(sentences[lo:hi]))
        
    print(f"Jumlah text yang di-encode: {len(combined)}")

    embeddings = embedder.encode(combined, normalize_embeddings=True, batch_size=8, show_progress_bar=True)
    sims = _cosine_sim_matrix_consecutive(np.asarray(embeddings))
    distances = [1.0 - s for s in sims]

    if not distances:
        return [" ".join(sentences)]

    threshold = float(np.percentile(distances, breakpoint_percentile))

    groups: List[List[str]] = []
    current: List[str] = [sentences[0]]
    for i, d in enumerate(distances):
        if d > threshold:
            groups.append(current)
            current = []
        current.append(sentences[i + 1])
    if current:
        groups.append(current)

    return [" ".join(g).strip() for g in groups if g]


def semantic_split_text(text: str, embedder=None) -> List[str]:
    """Helper dipakai hybrid chunker untuk memecah 1 segmen header yang kepanjangan."""
    sentences = split_sentences(text)
    return semantic_group_sentences(sentences, embedder=embedder)


# ──────────────────────────────────────────────────────────────────────────
# TOKEN-LEVEL STABILIZATION (dipakai ketiga strategi supaya ukuran chunk sebanding)
# ──────────────────────────────────────────────────────────────────────────

def _split_long_chunk(chunk: Chunk, max_tokens: int) -> List[Chunk]:
    if count_tokens(chunk.content) <= max_tokens:
        return [chunk]

    sentences = split_sentences(chunk.content)
    if not sentences:
        return [chunk]

    pieces: List[Chunk] = []
    current: List[str] = []
    current_tokens = 0

    for sent in sentences:
        t = count_tokens(sent)
        if current and current_tokens + t > max_tokens:
            pieces.append(Chunk(content=" ".join(current), metadata=dict(chunk.metadata)))
            # overlap kalimat terakhir supaya konteks tidak terputus total
            overlap = current[-config.CHUNK_OVERLAP_SENTENCES:] if config.CHUNK_OVERLAP_SENTENCES else []
            current = list(overlap)
            current_tokens = sum(count_tokens(s) for s in current)
        current.append(sent)
        current_tokens += t

    if current:
        pieces.append(Chunk(content=" ".join(current), metadata=dict(chunk.metadata)))

    return pieces if pieces else [chunk]


def split_long_chunks(chunks: List[Chunk], max_tokens: int = config.MAX_TOKENS) -> List[Chunk]:
    out: List[Chunk] = []
    for c in chunks:
        out.extend(_split_long_chunk(c, max_tokens))
    return out


def merge_short_chunks(
    chunks: List[Chunk],
    min_tokens: int = config.MIN_TOKENS,
    max_tokens: int = config.MAX_TOKENS,
) -> List[Chunk]:
    if not chunks:
        return chunks

    out: List[Chunk] = []
    buffer: Optional[Chunk] = None

    for c in chunks:
        if buffer is None:
            buffer = c
            continue

        same_source = buffer.metadata.get("source_file") == c.metadata.get("source_file")
        buffer_tokens = count_tokens(buffer.content)

        if same_source and buffer_tokens < min_tokens and buffer_tokens + count_tokens(c.content) <= max_tokens:
            buffer = Chunk(
                content=(buffer.content + "\n" + c.content).strip(),
                metadata=dict(buffer.metadata),
            )
        else:
            out.append(buffer)
            buffer = c

    if buffer is not None:
        out.append(buffer)

    return out


def stabilize_chunks_by_token(
    chunks: List[Chunk],
    min_tokens: int = config.MIN_TOKENS,
    max_tokens: int = config.MAX_TOKENS,
) -> List[Chunk]:
    if not chunks:
        return chunks
    chunks = split_long_chunks(chunks, max_tokens=max_tokens)
    chunks = merge_short_chunks(chunks, min_tokens=min_tokens, max_tokens=max_tokens)
    chunks = split_long_chunks(chunks, max_tokens=max_tokens)
    return chunks


# ──────────────────────────────────────────────────────────────────────────
# HEADER-SEGMENT BUILDER (dipakai oleh hierarchical & hybrid chunker)
# ──────────────────────────────────────────────────────────────────────────

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_PAGE_RE = re.compile(r"halaman\s+(\d+)", re.IGNORECASE)


def _build_header_segments(text: str) -> List[Dict[str, Any]]:
    """Pecah teks jadi segmen berdasarkan heading Markdown, sambil melacak
    breadcrumb hierarki (chapter/section/subsection/sub-subsection) dan nomor halaman.

    Catatan: cleaning.MarkdownHeaderCleaner menstandarkan level heading sbb:
    1=BAB (chapter), 2=huruf A/B/.. (section), 3=angka 1/2/.. (subsection),
    4=huruf kecil a/b/.. (sub-subsection), 5=penanda halaman ("Halaman N").
    Level 5 (penanda halaman) SENGAJA tidak ikut dijadikan breadcrumb section,
    supaya title-nya tidak menimpa section/subsection asli -- cukup dipakai
    untuk melacak nomor halaman saat ini.
    """
    PAGE_MARKER_LEVEL = 5

    segments: List[Dict[str, Any]] = []
    breadcrumb: Dict[int, str] = {}
    current_page: Optional[int] = None

    current = {"level": 0, "title": None, "page": None, "breadcrumb": {}, "lines": []}

    for line in text.split("\n"):
        m = _HEADER_RE.match(line.strip())
        if m:
            if current["lines"]:
                segments.append(current)

            level = len(m.group(1))
            title = m.group(2).strip()

            page_match = _PAGE_RE.search(title)
            if page_match:
                current_page = int(page_match.group(1))

            if level != PAGE_MARKER_LEVEL:
                for lvl in list(breadcrumb):
                    if lvl >= level:
                        del breadcrumb[lvl]
                breadcrumb[level] = title

            current = {
                "level": level,
                "title": title if level != PAGE_MARKER_LEVEL else (list(breadcrumb.values())[-1] if breadcrumb else None),
                "page": current_page,
                "breadcrumb": dict(breadcrumb),
                "lines": [],
            }
        else:
            current["lines"].append(line)

    if current["lines"]:
        segments.append(current)

    return segments


def _segment_to_metadata(seg: Dict[str, Any]) -> Dict[str, Any]:
    breadcrumb = seg.get("breadcrumb", {}) or {}
    levels_sorted = sorted(breadcrumb.keys())
    return {
        "current_header": seg.get("title"),
        "header_level": seg.get("level"),
        "page": seg.get("page"),
        "chapter": breadcrumb.get(levels_sorted[0]) if levels_sorted else None,
        "section": breadcrumb.get(levels_sorted[1]) if len(levels_sorted) > 1 else None,
        "subsection": breadcrumb.get(levels_sorted[2]) if len(levels_sorted) > 2 else None,
    }


# ──────────────────────────────────────────────────────────────────────────
# STRATEGY 1: SEMANTIC CHUNKING
# ──────────────────────────────────────────────────────────────────────────

def semantic_chunk_document(doc: CleanedDocument, embedder=None) -> List[Chunk]:
    sentences = split_sentences(doc.text)
    groups = semantic_group_sentences(sentences, embedder=embedder)

    chunks: List[Chunk] = []
    for text in groups:
        cleaned = ChunkContentCleaner.clean_text(text)
        if ChunkContentCleaner.should_skip_chunk(cleaned):
            continue
        chunks.append(Chunk(
            content=cleaned,
            metadata={
                "source_file": doc.source_file,
                "mata_pelajaran": doc.mata_pelajaran,
                "kelas": doc.kelas,
                "strategy": "semantic",
            },
        ))

    return stabilize_chunks_by_token(chunks)


# ──────────────────────────────────────────────────────────────────────────
# STRATEGY 2: HIERARCHICAL CHUNKING
# ──────────────────────────────────────────────────────────────────────────

def hierarchical_chunk_document(doc: CleanedDocument) -> List[Chunk]:
    segments = _build_header_segments(doc.text)

    chunks: List[Chunk] = []
    for seg in segments:
        raw_text = "\n".join(seg["lines"])
        cleaned = ChunkContentCleaner.clean_text(raw_text)
        if ChunkContentCleaner.should_skip_chunk(cleaned):
            continue

        meta = _segment_to_metadata(seg)
        meta.update({
            "source_file": doc.source_file,
            "mata_pelajaran": doc.mata_pelajaran,
            "kelas": doc.kelas,
            "strategy": "hierarchical",
        })
        chunks.append(Chunk(content=cleaned, metadata=meta))

    return stabilize_chunks_by_token(chunks)


# ──────────────────────────────────────────────────────────────────────────
# STRATEGY 3: HYBRID CHUNKING (struktur heading + semantic refinement)
# ──────────────────────────────────────────────────────────────────────────

# Penghitung diagnostik: berapa segmen heading yang benar-benar dipecah ulang secara semantic.
# Kalau angkanya (hampir) nol, hybrid chunking praktis sama dengan hierarchical.
HYBRID_STATS: Dict[str, int] = {"segments": 0, "semantic_splits": 0}


def reset_hybrid_stats() -> None:
    HYBRID_STATS.update({"segments": 0, "semantic_splits": 0})


def hybrid_chunk_document(doc: CleanedDocument, embedder=None) -> List[Chunk]:
    segments = _build_header_segments(doc.text)

    chunks: List[Chunk] = []
    for seg in segments:
        raw_text = "\n".join(seg["lines"])
        cleaned = ChunkContentCleaner.clean_text(raw_text)
        if ChunkContentCleaner.should_skip_chunk(cleaned):
            continue

        meta = _segment_to_metadata(seg)
        meta.update({
            "source_file": doc.source_file,
            "mata_pelajaran": doc.mata_pelajaran,
            "kelas": doc.kelas,
            "strategy": "hybrid",
        })

        HYBRID_STATS["segments"] += 1
        if count_tokens(cleaned) <= config.HYBRID_SEMANTIC_MIN_TOKENS:
            chunks.append(Chunk(content=cleaned, metadata=meta))
        else:
            HYBRID_STATS["semantic_splits"] += 1
            # segmen struktural masih terlalu panjang -> pecah lagi secara semantic
            # supaya potongannya tetap mengikuti batas makna, bukan potongan buta.
            sub_texts = semantic_split_text(cleaned, embedder=embedder)
            for sub in sub_texts:
                sub_cleaned = ChunkContentCleaner.clean_text(sub)
                if ChunkContentCleaner.should_skip_chunk(sub_cleaned):
                    continue
                chunks.append(Chunk(content=sub_cleaned, metadata=dict(meta)))

    return stabilize_chunks_by_token(chunks)


# ──────────────────────────────────────────────────────────────────────────
# I/O: simpan chunk -> JSONL, dan jalankan seluruh strategi
# ──────────────────────────────────────────────────────────────────────────

def page_marker_index(text: str) -> Tuple[List[int], List[int]]:
    """Posisi karakter tiap penanda halaman ("#### Halaman N") di `text` + nomor halamannya.
    Aturan sama dengan _build_header_segments: baris heading yang judulnya cocok _PAGE_RE."""
    starts: List[int] = []
    nums: List[int] = []
    pos = 0
    for line in text.split("\n"):
        m = _HEADER_RE.match(line.strip())
        if m:
            pm = _PAGE_RE.search(m.group(2).strip())
            if pm:
                starts.append(pos)
                nums.append(int(pm.group(1)))
        pos += len(line) + 1
    return starts, nums


def page_at(starts: List[int], nums: List[int], char_pos: Optional[int]) -> Optional[int]:
    """Nomor halaman yang berlaku di posisi `char_pos` (penanda halaman terakhir sebelum posisi itu)."""
    if char_pos is None or not starts:
        return None
    i = bisect.bisect_right(starts, char_pos) - 1
    return nums[i] if i >= 0 else None


def attach_spans(doc: CleanedDocument, chunks: List[Chunk]) -> Dict[str, Any]:
    """Isi metadata char_start/char_end (posisi chunk di doc.text) untuk tiap chunk.
    Dipakai evaluasi untuk menentukan relevansi berbasis overlap dengan span ground truth."""
    spans, stats = align_chunk_texts(doc.text, [c.content for c in chunks], index=DocIndex(doc.text))
    page_starts, page_nums = page_marker_index(doc.text)
    for c, sp in zip(chunks, spans):
        c.metadata["char_start"], c.metadata["char_end"] = sp if sp else (None, None)
        # Semantic chunking tidak melacak heading, jadi tidak punya "page": isi dari posisi chunk.
        # Strategi lain (hierarchical/hybrid) sudah punya "page" dari segmen heading -> tidak ditimpa.
        if "page" not in c.metadata:
            c.metadata["page"] = page_at(page_starts, page_nums, sp[0]) if sp else None
    return stats


def chunks_to_jsonl(chunks: List[Chunk], output_file: Path) -> int:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_file, "w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            meta = dict(c.metadata)
            meta["chunk_index"] = i
            meta["token_length"] = count_tokens(c.content)
            meta["char_length"] = len(c.content)
            doc = {"page_content": c.content, "metadata": meta}
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
            count += 1
    return count


STRATEGY_FUNCS = {
    "semantic": semantic_chunk_document,
    "hierarchical": hierarchical_chunk_document,
    "hybrid": hybrid_chunk_document,
}


def combine_strategy_jsonl(
    strategy: str,
    chunks_dir: Optional[Path] = None,
    output_file: Optional[Path] = None,
    verbose: bool = True,
) -> Path:
    """Gabungkan semua file `result/chunks/<strategy>/*.jsonl` (per dokumen) jadi
    SATU file JSON per strategi, mis. `result/chunks/hierarchical.json`.

    Formatnya list of object `{"page_content": ..., "metadata": {...}}`, urut
    berdasar nama file sumber -- supaya gampang diperiksa / dipakai ulang di
    luar pipeline ini (mis. untuk bikin ground truth manual).
    """
    chunks_dir = chunks_dir or (config.CHUNKS_DIR / strategy)
    output_file = output_file or (config.CHUNKS_DIR / f"{strategy}.json")

    all_chunks: List[Dict[str, Any]] = []
    for jsonl_path in sorted(Path(chunks_dir).glob("*.jsonl")):
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                all_chunks.append(json.loads(line))

    output_file.parent.mkdir(parents=True, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)

    if verbose:
        print(f"[chunking:{strategy}] {len(all_chunks)} chunk digabung -> {output_file}")

    return output_file


def run_chunking(
    strategy: str,
    dataset_dir: Path = config.DATASET_DIR,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
    combine: bool = True,
    reuse: bool = True,
) -> Dict[str, Any]:
    """Chunking satu strategi.

    reuse=True (default): buku yang file <buku>_chunks.jsonl-nya sudah ada DIBACA saja (tidak
    dichunk dan tidak ditulis ulang); hanya buku yang belum ada yang dichunk. reuse=False memaksa
    chunking ulang semuanya dan menghapus hasil lama.
    """
    if strategy not in STRATEGY_FUNCS:
        raise ValueError(f"Strategi tidak dikenal: {strategy}. Pilihan: {list(STRATEGY_FUNCS)}")

    output_dir = output_dir or (config.CHUNKS_DIR / strategy)
    output_dir.mkdir(parents=True, exist_ok=True)

    import gc
    import torch

    if not reuse:
        # Paksa ulang: hapus hasil lama supaya chunk dari buku yang sudah tidak dipakai tidak ikut ter-ingest.
        for old in output_dir.glob("*.jsonl"):
            old.unlink()
    reset_hybrid_stats()
    align_totals = {"n_chunks": 0, "n_aligned": 0, "n_exact": 0}

    chunk_fn = STRATEGY_FUNCS[strategy]
    needs_embedder = strategy in ("semantic", "hybrid")
    embedder = None            # dimuat malas: hanya kalau memang ada buku yang perlu dichunk

    results: Dict[str, Any] = {}
    total_chunks = 0

    n_reused = 0
    seen_files = set()
    for doc in load_dataset(dataset_dir=dataset_dir, verbose=verbose):
        out_path = output_dir / f"{doc.source_file}_chunks.jsonl"
        seen_files.add(out_path.name)
        if reuse and out_path.exists() and out_path.stat().st_size > 0:
            with open(out_path, encoding="utf-8") as fh:        # sudah ada -> BACA saja, jangan tulis ulang
                n = sum(1 for line in fh if line.strip())
            total_chunks += n
            n_reused += 1
            results[doc.source_file] = {"output": str(out_path), "chunks": n, "reused": True}
            if verbose:
                print(f"[chunking:{strategy}] '{doc.source_file}' sudah ada ({n} chunk), dibaca saja.")
            continue

        if verbose:
            print(f"[chunking:{strategy}] Memproses '{doc.source_file}'...")

        if needs_embedder:
            if embedder is None:
                embedder = get_chunking_embedder()
            chunks = chunk_fn(doc, embedder=embedder)
        else:
            chunks = chunk_fn(doc)

        a = attach_spans(doc, chunks)
        for key in align_totals:
            align_totals[key] += a[key]

        n = chunks_to_jsonl(chunks, out_path)
        total_chunks += n
        results[doc.source_file] = {"output": str(out_path), "chunks": n}

        if verbose:
            print(f"    -> {n} chunk disimpan ke {out_path}")

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    for old in output_dir.glob("*.jsonl"):                      # buang chunk buku yang sudah tidak ada di dataset
        if old.name not in seen_files:
            old.unlink()

    rate = align_totals["n_aligned"] / align_totals["n_chunks"] if align_totals["n_chunks"] else 1.0
    stats = {"alignment": {**align_totals, "rate": rate}}
    if strategy == "hybrid":
        stats["hybrid"] = dict(HYBRID_STATS)
    stats_path = config.CHUNKS_DIR / f"{strategy}_stats.json"
    if n_reused and stats_path.exists():
        with open(stats_path, encoding="utf-8") as fh:           # sebagian dibaca -> statistik lama dipertahankan
            stats = {k: v for k, v in json.load(fh).items() if k != "total_chunks"}
        rate = stats.get("alignment", {}).get("rate", rate)
    else:
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump({"total_chunks": total_chunks, **stats}, f, indent=2)

    if verbose:
        print(f"[chunking:{strategy}] Selesai. Total chunk: {total_chunks} | posisi span terpetakan: {rate:.1%}")
        if rate < 0.98:
            print(f"[chunking:{strategy}] ⚠ >2% chunk gagal dipetakan ke posisi dokumen; chunk tsb tidak bisa dinilai relevan.")

    combined_path = None
    if combine:
        gabungan = config.CHUNKS_DIR / f"{strategy}.json"
        if n_reused and not (len(results) - n_reused) and gabungan.exists():
            combined_path = gabungan                             # semua dibaca -> file gabungan tidak ditulis ulang
        else:
            combined_path = combine_strategy_jsonl(strategy, chunks_dir=output_dir, verbose=verbose)

    return {
        "strategy": strategy,
        "total_chunks": total_chunks,
        "stats": stats,
        "files": results,
        "combined_json": str(combined_path) if combined_path else None,
    }

def run_all_chunking_strategies(
    dataset_dir: Path = config.DATASET_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    summary = {}
    for strategy in config.CHUNKING_STRATEGIES:
        summary[strategy] = run_chunking(strategy, dataset_dir=dataset_dir, verbose=verbose)
    return summary


if __name__ == "__main__":
    run_all_chunking_strategies()