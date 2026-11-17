"""
visualization.py
=================
Visualisasi hasil evaluasi 18 kombinasi (3 chunking x 6 retrieval).
Semua plot disimpan sebagai PNG ke folder result/plots/.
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

from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import config

sns.set_theme(style="whitegrid")


def load_results(path: Optional[Path] = None) -> pd.DataFrame:
    path = path or (config.RESULT_DIR / "evaluation_results.csv")  # agregat; hasil per query ada di per_query_results.csv
    if not path.exists():
        raise FileNotFoundError(f"Belum ada hasil evaluasi di {path}. Jalankan evaluation.run_full_evaluation() dulu.")
    return pd.read_csv(path)


def _save(fig, name: str) -> Path:
    out = config.PLOTS_DIR / f"{name}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[visualization] Plot disimpan: {out}")
    return out


def plot_metric_heatmap(df: pd.DataFrame, metric: str = "ndcg@5") -> Path:
    pivot = df.pivot(index="chunking", columns="retrieval", values=metric)
    pivot = pivot.reindex(index=config.CHUNKING_STRATEGIES, columns=config.RETRIEVAL_METHODS)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax, cbar_kws={"label": metric})
    ax.set_title(f"Perbandingan {metric} — Chunking x Retrieval")
    ax.set_xlabel("Metode Retrieval")
    ax.set_ylabel("Strategi Chunking")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, f"heatmap_{metric.replace('@', '_')}")


def plot_metric_bar_by_chunking(df: pd.DataFrame, metric: str = "ndcg@5") -> Path:
    agg = df.groupby("chunking")[metric].mean().reindex(config.CHUNKING_STRATEGIES)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    agg.plot(kind="bar", ax=ax, color=sns.color_palette("Set2"))
    ax.set_title(f"Rata-rata {metric} per Strategi Chunking")
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    plt.xticks(rotation=0)
    return _save(fig, f"bar_chunking_{metric.replace('@', '_')}")


def plot_metric_bar_by_retrieval(df: pd.DataFrame, metric: str = "ndcg@5") -> Path:
    agg = df.groupby("retrieval")[metric].mean().reindex(config.RETRIEVAL_METHODS)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    agg.plot(kind="bar", ax=ax, color=sns.color_palette("Set3"))
    ax.set_title(f"Rata-rata {metric} per Metode Retrieval")
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, f"bar_retrieval_{metric.replace('@', '_')}")


def plot_latency_comparison(df: pd.DataFrame) -> Path:
    pivot = df.pivot(index="chunking", columns="retrieval", values="latency")
    pivot = pivot.reindex(index=config.CHUNKING_STRATEGIES, columns=config.RETRIEVAL_METHODS)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="OrRd", ax=ax, cbar_kws={"label": "latency (detik)"})
    ax.set_title("Perbandingan Latency — Chunking x Retrieval")
    plt.xticks(rotation=30, ha="right")
    return _save(fig, "heatmap_latency")


def generate_all_plots(
    df: Optional[pd.DataFrame] = None,
    metrics: Optional[List[str]] = None,
) -> List[Path]:
    df = df if df is not None else load_results()
    metrics = metrics or ["hit@5", "precision@5", "recall@5", "mrr", "ndcg@5"]

    outputs = []
    for metric in metrics:
        if metric not in df.columns:
            print(f"[visualization] Kolom metrik '{metric}' tidak ditemukan, dilewati.")
            continue
        outputs.append(plot_metric_heatmap(df, metric))
        outputs.append(plot_metric_bar_by_chunking(df, metric))
        outputs.append(plot_metric_bar_by_retrieval(df, metric))

    outputs.append(plot_latency_comparison(df))
    return outputs


if __name__ == "__main__":
    generate_all_plots()
