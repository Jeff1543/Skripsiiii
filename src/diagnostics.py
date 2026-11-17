"""
diagnostics.py
==============
Pemeriksaan kualitas hasil chunking SEBELUM ingestion/evaluasi:

  * chunking_report()   -- jumlah chunk, sebaran token, seberapa mirip hybrid dgn hierarchical,
                           dan berapa segmen yang benar-benar dipecah ulang secara semantic
  * truncation_report() -- berapa persen chunk yang melebihi 512 token menurut tokenizer SPLADE &
                           reranker (teks setelah token ke-512 tidak terlihat oleh model tsb)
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
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

import config


def _load(strategy: str) -> List[Dict[str, Any]]:
    out = []
    for fp in sorted((config.CHUNKS_DIR / strategy).glob("*.jsonl")):
        with open(fp, "r", encoding="utf-8") as f:
            out += [json.loads(line) for line in f if line.strip()]
    return out


def chunking_report(save: bool = True) -> pd.DataFrame:
    """Ringkasan per strategi + kemiripan hybrid vs hierarchical."""
    data = {st: _load(st) for st in config.CHUNKING_STRATEGIES}
    rows = []
    for st, chunks in data.items():
        tok = np.array([c["metadata"].get("token_length", 0) for c in chunks])
        aligned = sum(c["metadata"].get("char_start") is not None for c in chunks)
        rows.append({
            "chunking": st,
            "n_chunks": len(chunks),
            "token_mean": float(tok.mean()) if len(tok) else 0.0,
            "token_median": float(np.median(tok)) if len(tok) else 0.0,
            "token_p95": float(np.percentile(tok, 95)) if len(tok) else 0.0,
            "token_max": int(tok.max()) if len(tok) else 0,
            "pct_over_model_limit": float((tok > config.MODEL_MAX_TOKENS).mean() * 100) if len(tok) else 0.0,
            "pct_span_aligned": aligned / len(chunks) * 100 if chunks else 0.0,
        })
    df = pd.DataFrame(rows)

    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))

    if data.get("hierarchical") and data.get("hybrid"):
        hier = {(c["metadata"]["source_file"], c["page_content"]) for c in data["hierarchical"]}
        same = sum((c["metadata"]["source_file"], c["page_content"]) in hier for c in data["hybrid"])
        pct = same / len(data["hybrid"]) * 100
        print(f"\n[diagnostics] {pct:.1f}% chunk hybrid ISINYA PERSIS SAMA dengan chunk hierarchical.")
        stats_path = config.CHUNKS_DIR / "hybrid_stats.json"
        if stats_path.exists():
            h = json.loads(stats_path.read_text(encoding="utf-8")).get("hybrid", {})
            if h.get("segments"):
                print(f"[diagnostics] Segmen heading yang dipecah ulang secara semantic: "
                      f"{h['semantic_splits']}/{h['segments']} ({h['semantic_splits'] / h['segments']:.1%}).")
        if pct > 95:
            print("[diagnostics] ⚠ Hybrid hampir tidak berbeda dari hierarchical -> perbandingan keduanya akan nyaris sama. "
                  "Pertimbangkan menurunkan config.HYBRID_SEMANTIC_MIN_TOKENS / config.MAX_TOKENS.")
    if save:
        df.to_csv(config.EVAL_DIR / "chunking_report.csv", index=False)
    return df


def truncation_report(save: bool = True) -> pd.DataFrame:
    """Persentase chunk yang > MODEL_MAX_TOKENS menurut tokenizer SPLADE dan reranker (perlu internet/HF cache)."""
    from transformers import AutoTokenizer

    tokenizers = {
        "splade": AutoTokenizer.from_pretrained(config.SPARSE_MODEL_NAME),
        "reranker": AutoTokenizer.from_pretrained(config.RERANKER_MODEL_NAME),
    }
    rows = []
    for st in config.CHUNKING_STRATEGIES:
        texts = [c["page_content"] for c in _load(st)]
        for name, tk in tokenizers.items():
            lens = np.array([len(x) for x in tk(texts, add_special_tokens=True, truncation=False)["input_ids"]])
            rows.append({
                "chunking": st, "model": name, "n_chunks": len(texts),
                "pct_over_limit": float((lens > config.MODEL_MAX_TOKENS).mean() * 100),
                "median_tokens": float(np.median(lens)), "p95_tokens": float(np.percentile(lens, 95)),
                "max_tokens": int(lens.max()),
            })
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    if (df["pct_over_limit"] > 5).any():
        print(f"\n[diagnostics] ⚠ >5% chunk melebihi {config.MODEL_MAX_TOKENS} token: bagian akhirnya terpotong saat di-encode "
              f"(SPLADE) / direranking. Turunkan config.MAX_TOKENS lalu ulangi chunking, atau tulis sebagai keterbatasan.")
    if save:
        df.to_csv(config.EVAL_DIR / "truncation_report.csv", index=False)
    return df


if __name__ == "__main__":
    chunking_report()
