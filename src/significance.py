"""
significance.py
===============
Uji signifikansi statistik sesuai Bab 3 (data berpasangan: setiap konfigurasi dijalankan pada
182 query yang sama):

  * Friedman test   -- apakah ke-18 konfigurasi berbeda secara signifikan (per metrik)
  * Nemenyi post-hoc -- pasangan konfigurasi mana yang berbeda (hanya bermakna kalau Friedman signifikan)
  * Wilcoxon signed-rank -- perbandingan dua konfigurasi untuk pertanyaan penelitian:
        kind="chunking"  : antar strategi chunking pada metode retrieval yang sama   (RM1)
        kind="retrieval" : sparse vs dense vs hybrid (tanpa / dengan reranker) pada chunking yang sama (RM2)
        kind="reranker"  : tanpa vs dengan reranker pada chunking & metode yang sama (RM3)
    p-value dikoreksi Holm dalam tiap keluarga (kind x metrik) karena banyak perbandingan.

Input: result/per_query_results.csv (dihasilkan evaluation.run_full_evaluation).
Output: CSV di result/evaluation/significance/.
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

from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config

SIG_DIR = config.EVAL_DIR / "significance"
BASE_METHODS = ["sparse", "dense", "hybrid"]


def config_name(chunking: str, retrieval: str) -> str:
    return f"{chunking} | {retrieval}"


def wide_matrix(per_query: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Matriks query x konfigurasi untuk satu metrik. Gagal bila ada konfigurasi/query yang tidak lengkap."""
    df = per_query.copy()
    df["config"] = df["chunking"] + " | " + df["retrieval"]
    w = df.pivot(index="query_id", columns="config", values=metric)
    order = [config_name(c, r) for c in config.CHUNKING_STRATEGIES for r in config.RETRIEVAL_METHODS if config_name(c, r) in w.columns]
    w = w[order]
    if w.isna().any().any():
        raise ValueError(f"Data tidak lengkap untuk '{metric}': ada query yang tidak dijalankan pada semua konfigurasi.")
    return w


# ──────────────────────────────────────────────────────────────────────────
# FRIEDMAN + NEMENYI
# ──────────────────────────────────────────────────────────────────────────

def friedman(w: pd.DataFrame) -> Tuple[Dict[str, float], pd.Series]:
    """Friedman test pada matriks query x konfigurasi. Return (ringkasan, rata-rata peringkat; 1 = terbaik)."""
    n, k = w.shape
    mean_ranks = w.rank(axis=1, ascending=False, method="average").mean(axis=0)
    if np.allclose(w.values, w.values[:, [0]]):            # semua konfigurasi identik di semua query
        return {"k_configs": k, "n_queries": n, "chi2": 0.0, "p": 1.0, "kendall_w": 0.0}, mean_ranks
    chi2, p = stats.friedmanchisquare(*[w[c].values for c in w.columns])
    return {"k_configs": k, "n_queries": n, "chi2": float(chi2), "p": float(p), "kendall_w": float(chi2 / (n * (k - 1)))}, mean_ranks


def nemenyi(w: pd.DataFrame) -> pd.DataFrame:
    """Matriks p-value Nemenyi (post-hoc Friedman) antar konfigurasi."""
    n, k = w.shape
    ranks = w.rank(axis=1, ascending=False, method="average").mean(axis=0)
    se = np.sqrt(k * (k + 1) / (6.0 * n))
    p = pd.DataFrame(1.0, index=w.columns, columns=w.columns)
    for a, b in combinations(w.columns, 2):
        q = abs(ranks[a] - ranks[b]) / se
        pv = float(stats.studentized_range.sf(q * np.sqrt(2.0), k, np.inf))
        p.loc[a, b] = p.loc[b, a] = pv
    return p


# ──────────────────────────────────────────────────────────────────────────
# WILCOXON (perbandingan terencana) + KOREKSI HOLM
# ──────────────────────────────────────────────────────────────────────────

def planned_pairs() -> List[Tuple[str, str, str]]:
    """Daftar (kind, konfigurasi A, konfigurasi B) sesuai pertanyaan penelitian."""
    pairs = []
    for r in config.RETRIEVAL_METHODS:                                   # RM1: efek chunking
        for a, b in combinations(config.CHUNKING_STRATEGIES, 2):
            pairs.append(("chunking", config_name(a, r), config_name(b, r)))
    for c in config.CHUNKING_STRATEGIES:                                 # RM2: efek metode retrieval
        for suffix in ("", "_reranker"):
            for a, b in combinations(BASE_METHODS, 2):
                pairs.append(("retrieval", config_name(c, a + suffix), config_name(c, b + suffix)))
    for c in config.CHUNKING_STRATEGIES:                                 # RM3: efek reranker
        for m in BASE_METHODS:
            pairs.append(("reranker", config_name(c, m), config_name(c, m + "_reranker")))
    return pairs


def holm(pvals: Sequence[float]) -> List[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(1.0, running)
    return adj.tolist()


def wilcoxon_pair(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    d = np.asarray(x, float) - np.asarray(y, float)
    nz = d[d != 0]
    out = {"n_nonzero": int(len(nz)), "statistic": 0.0, "p": 1.0, "rank_biserial": 0.0}
    if len(nz) == 0:
        return out
    res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
    ranks = stats.rankdata(np.abs(nz))
    w_plus, w_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    out.update({
        "statistic": float(res.statistic),
        "p": float(res.pvalue),
        "rank_biserial": float((w_plus - w_minus) / (w_plus + w_minus)),   # + berarti A > B
    })
    return out


def wilcoxon_table(per_query: pd.DataFrame, metric: str, alpha: float = 0.05) -> pd.DataFrame:
    w = wide_matrix(per_query, metric)
    rows = []
    for kind, a, b in planned_pairs():
        if a not in w.columns or b not in w.columns:
            continue
        r = wilcoxon_pair(w[a].values, w[b].values)
        rows.append({
            "metric": metric, "kind": kind, "A": a, "B": b,
            "mean_A": w[a].mean(), "mean_B": w[b].mean(), "mean_diff_A_minus_B": w[a].mean() - w[b].mean(),
            **r,
        })
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    for kind, idx in df.groupby("kind").groups.items():          # koreksi Holm per keluarga (kind) per metrik
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p"].tolist())
    df["significant"] = df["p_holm"] < alpha
    df["better"] = np.where(~df["significant"], "tidak berbeda", np.where(df["mean_diff_A_minus_B"] > 0, "A", "B"))
    return df


# ──────────────────────────────────────────────────────────────────────────
# RUNNER
# ──────────────────────────────────────────────────────────────────────────

def run_significance(
    per_query: Optional[pd.DataFrame] = None,
    metrics: Optional[Sequence[str]] = None,
    alpha: float = 0.05,
    out_dir: Path = SIG_DIR,
    save: bool = True,
) -> Dict[str, pd.DataFrame]:
    if per_query is None:
        import evaluation
        per_query = evaluation.load_per_query()
    metrics = list(metrics or config.METRICS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fr_rows, rank_cols, wil = [], {}, []
    for metric in metrics:
        w = wide_matrix(per_query, metric)
        summary, ranks = friedman(w)
        fr_rows.append({"metric": metric, **summary, "significant": summary["p"] < alpha})
        rank_cols[metric] = ranks
        if save:
            nemenyi(w).to_csv(out_dir / f"nemenyi_{metric.replace('@', '_')}.csv")
        wil.append(wilcoxon_table(per_query, metric, alpha))

    friedman_df = pd.DataFrame(fr_rows)
    ranks_df = pd.DataFrame(rank_cols)
    ranks_df.index.name = "config"
    wilcoxon_df = pd.concat(wil, ignore_index=True)

    if save:
        friedman_df.to_csv(out_dir / "friedman_summary.csv", index=False)
        ranks_df.to_csv(out_dir / "mean_ranks.csv")
        wilcoxon_df.to_csv(out_dir / "wilcoxon_all.csv", index=False)

    print("[significance] Friedman (18 konfigurasi):")
    print(friedman_df[["metric", "chi2", "p", "kendall_w", "significant"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    n_sig = wilcoxon_df.groupby(["metric", "kind"])["significant"].sum().unstack(fill_value=0)
    print("[significance] Jumlah perbandingan Wilcoxon signifikan (Holm, alpha=%.2f):" % alpha)
    print(n_sig.to_string())
    if save:
        print(f"[significance] CSV lengkap di {out_dir}")
    return {"friedman": friedman_df, "mean_ranks": ranks_df, "wilcoxon": wilcoxon_df}


if __name__ == "__main__":
    run_significance()
