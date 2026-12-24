"""
llm_judge.py
============
Penilaian relevansi oleh LLM (LLM-as-a-judge) pada lembar penilaian yang sama dengan penilai manusia
(`ground_truth/teacher_sheet.csv`, 34 pasangan query-konteks), lalu perbandingannya dengan penilai manusia.

Alur (lihat juga main.ipynb, bagian "Penilaian relevansi: manusia vs LLM"):
  1. groundtruth.export_teacher_sheet()      -> teacher_sheet.csv + teacher_key.json  (sudah ada)
  2. Gandakan teacher_sheet.csv jadi 2 salinan: teacher_sheet_guru.csv dan teacher_sheet_mahasiswa.csv.
     Tiap penilai mengisi kolom `teacher_label` (1 = relevan, 0 = tidak). JANGAN kirim teacher_key.json.
  3. llm_judge.run_llm_judge(backend)         -> ground_truth/llm_judge_labels.csv
  4. llm_judge.validasi_apa_adanya(...)       -> ground_truth/hasil_validasi_apa_adanya.csv

Hasil penilaian dilaporkan apa adanya: tiap penilai (guru, mahasiswa, LLM) dibandingkan satu sama lain dan dengan
label ground truth awal, tanpa label konsensus dan tanpa mengubah jawaban penilai.

`backend` = objek apa pun yang bisa dipanggil `backend(system, user) -> str`, sama seperti di querygen.py
(AnthropicBackend, OpenAICompatibleBackend, CallableBackend). Untuk penilaian yang dapat diulang pakai
temperature 0, mis. `querygen.AnthropicBackend(temperature=0.0)`.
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

import csv
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import config
from groundtruth import (TEACHER_KEY_PATH, TEACHER_SHEET_PATH, _LABEL_MAP, cohens_kappa, interpret_kappa)

LLM_LABELS_PATH = config.GROUND_TRUTH_DIR / "llm_judge_labels.csv"
HASIL_VALIDASI_PATH = config.GROUND_TRUTH_DIR / "hasil_validasi_apa_adanya.csv"
GURU_SHEET_PATH = config.GROUND_TRUTH_DIR / "teacher_sheet_guru.csv"
MAHASISWA_SHEET_PATH = config.GROUND_TRUTH_DIR / "teacher_sheet_mahasiswa.csv"

# Definisi relevansi: samakan kalimat ini dengan petunjuk yang diberikan ke penilai manusia.
RUBRIC = ("Sebuah konteks RELEVAN (1) bila memuat informasi yang cukup untuk menjawab pertanyaan, "
          "dan TIDAK RELEVAN (0) bila hanya membahas topik lain atau tidak memuat informasi yang ditanyakan.")

JUDGE_SYSTEM = (
    "Kamu adalah penilai relevansi hasil pencarian pada buku pembelajaran SMA kelas 10 berbahasa Indonesia. "
    "Kamu diberi satu PERTANYAAN dan satu KONTEKS. " + RUBRIC + " "
    "Nilai hanya berdasarkan isi KONTEKS yang diberikan, bukan pengetahuanmu sendiri. "
    "Jawab dengan SATU karakter saja: 1 atau 0. Jangan menulis penjelasan."
)


def _user_prompt(query: str, candidate: str) -> str:
    return f"PERTANYAAN:\n{query}\n\nKONTEKS:\n{candidate}\n\nJawaban (1 atau 0):"


def parse_label(raw: str) -> Optional[int]:
    """Ambil label 0/1 dari jawaban LLM; None bila tidak dapat dibaca."""
    text = (raw or "").strip()
    m = re.search(r"(?<!\d)(?<!\d[.,])([01])(?!\d)(?![.,]\d)", text)
    return int(m.group(1)) if m else None


def judge_pair(backend: Callable[[str, str], str], query: str, candidate: str, max_tries: int = 3):
    """Nilai satu pasangan. Mengembalikan (label, jawaban_mentah). Gagal baca -> ulangi, lalu ValueError."""
    raw = ""
    for _ in range(max_tries):
        raw = backend(JUDGE_SYSTEM, _user_prompt(query, candidate))
        label = parse_label(raw)
        if label is not None:
            return label, raw
    raise ValueError(f"Jawaban LLM tidak berisi label 0/1 setelah {max_tries} percobaan: {raw[:80]!r}")


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, rows: List[Dict[str, Any]], fields: List[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_llm_judge(
    backend: Callable[[str, str], str],
    sheet_path: Path = TEACHER_SHEET_PATH,
    out_path: Path = LLM_LABELS_PATH,
    model_name: str = "",
    min_interval: float = 0.0,
    resume: bool = True,
) -> Dict[str, Any]:
    """LLM menilai semua pasangan pada lembar (tanpa melihat kunci). Aman dijalankan ulang (resume)."""
    rows = _read_csv(Path(sheet_path))
    done: Dict[str, Dict[str, str]] = {}
    if resume and Path(out_path).exists():
        done = {r["item_id"]: r for r in _read_csv(Path(out_path)) if (r.get("llm_label") or "").strip() in ("0", "1")}
    out: List[Dict[str, Any]] = []
    for r in rows:
        if r["item_id"] in done:
            out.append(done[r["item_id"]])
            continue
        label, raw = judge_pair(backend, r["query"], r["candidate_text"])
        out.append({"item_id": r["item_id"], "llm_label": label, "raw_response": raw.strip()[:200], "model": model_name})
        _write_csv(out_path, out, ["item_id", "llm_label", "raw_response", "model"])   # simpan bertahap
        if min_interval:
            time.sleep(min_interval)
    _write_csv(out_path, out, ["item_id", "llm_label", "raw_response", "model"])
    n_rel = sum(int(r["llm_label"]) for r in out)
    print(f"[llm_judge] {len(out)} pasangan dinilai ({n_rel} relevan, {len(out) - n_rel} tidak) -> {out_path}")
    return {"n_items": len(out), "n_relevant": n_rel, "path": str(out_path)}


def _load_labels(path: Path, column: str, who: str) -> Dict[str, int]:
    labels, empty, bad = {}, [], []
    for r in _read_csv(Path(path)):
        raw = (r.get(column) or "").strip().lower()
        if not raw:
            empty.append(r["item_id"])
        elif raw not in _LABEL_MAP:
            bad.append(f"{r['item_id']}='{raw}'")
        else:
            labels[r["item_id"]] = _LABEL_MAP[raw]
    if empty or bad:
        raise ValueError(f"Lembar {who} belum lengkap: {len(empty)} kosong, label tidak dikenal: {bad[:10]}. Isi dengan 1/0.")
    return labels


def _binary_metrics(ref: List[int], pred: List[int]) -> Dict[str, Any]:
    """Metrik pred terhadap ref; kelas positif = relevan (1)."""
    tp = sum(r == 1 and p == 1 for r, p in zip(ref, pred))
    tn = sum(r == 0 and p == 0 for r, p in zip(ref, pred))
    fp = sum(r == 0 and p == 1 for r, p in zip(ref, pred))
    fn = sum(r == 1 and p == 0 for r, p in zip(ref, pred))
    n = len(ref)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    kappa = cohens_kappa(ref, pred)
    return {"n": n, "kappa": round(kappa, 4), "interpretation": interpret_kappa(kappa),
            "percent_agreement": round((tp + tn) / n, 4), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(f1, 4), "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


def validasi_apa_adanya(
    guru_path: Path = GURU_SHEET_PATH,
    mahasiswa_path: Path = MAHASISWA_SHEET_PATH,
    llm_path: Path = LLM_LABELS_PATH,
    key_path: Path = TEACHER_KEY_PATH,
    out_path: Path = HASIL_VALIDASI_PATH,
) -> List[Dict[str, Any]]:
    """Bandingkan guru, mahasiswa, LLM, dan label ground truth awal secara berpasangan, apa adanya.

    Tiap baris: penilai yang dinilai terhadap acuannya. Precision/recall/F1 memakai kelas positif = relevan,
    dengan acuan = pembanding (argumen kedua pada daftar `pasangan`) dan prediksi = penilai yang dinilai.
    Kappa dan agreement bersifat simetris."""
    guru = _load_labels(guru_path, "teacher_label", "guru")
    mhs = _load_labels(mahasiswa_path, "teacher_label", "mahasiswa")
    llm = _load_labels(llm_path, "llm_label", "LLM")
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    ids = sorted(key)
    for name, d in (("guru", guru), ("mahasiswa", mhs), ("LLM", llm)):
        miss = [i for i in ids if i not in d]
        if miss:
            raise ValueError(f"Lembar {name} tidak memuat item: {miss[:5]}")
    awal = {i: int(key[i]["ground_truth_label"]) for i in ids}

    pasangan = [
        ("Guru vs mahasiswa", guru, mhs),
        ("Guru vs ground truth awal", guru, awal),
        ("Mahasiswa vs ground truth awal", mhs, awal),
        ("LLM vs guru", llm, guru),
        ("LLM vs mahasiswa", llm, mhs),
        ("LLM vs ground truth awal", llm, awal),
    ]
    rows: List[Dict[str, Any]] = []
    for nama, dinilai, acuan in pasangan:
        m = _binary_metrics([acuan[i] for i in ids], [dinilai[i] for i in ids])
        c = m["confusion"]
        rows.append({"perbandingan": nama, "n": m["n"], "agreement": m["percent_agreement"], "kappa": m["kappa"],
                     "interpretasi": m["interpretation"], "precision": m["precision"], "recall": m["recall"],
                     "f1": m["f1"], "TP": c["tp"], "TN": c["tn"], "FP": c["fp"], "FN": c["fn"]})
    _write_csv(out_path, rows, ["perbandingan", "n", "agreement", "kappa", "interpretasi", "precision", "recall",
                                "f1", "TP", "TN", "FP", "FN"])

    print(f"[llm_judge] jumlah relevan -> guru: {sum(guru[i] for i in ids)} | mahasiswa: {sum(mhs[i] for i in ids)} "
          f"| LLM: {sum(llm[i] for i in ids)} | ground truth awal: {sum(awal[i] for i in ids)}")
    for nama, a, b in (("guru vs mahasiswa", guru, mhs), ("LLM vs guru", llm, guru), ("LLM vs mahasiswa", llm, mhs)):
        print(f"[llm_judge] pasangan beda {nama}: {[i for i in ids if a[i] != b[i]]}")
    for r in rows:
        print(f"[llm_judge] {r['perbandingan']:<32} agreement={r['agreement']:.4f} kappa={r['kappa']:.4f} "
              f"({r['interpretasi']}) P={r['precision']:.4f} R={r['recall']:.4f} F1={r['f1']:.4f}")
    print(f"[llm_judge] disimpan -> {out_path}")
    return rows
