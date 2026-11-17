"""
groundtruth.py
==============
Alat bantu pembuatan ground truth sesuai Bab 3 skripsi:

  * 7 query per buku (26 buku -> 182 query di skripsi), komposisi per buku: fakta 2, definisi 2, hubungan 1,
    bagian tertentu 1, konteks luas 1 (lihat config.QUERY_TYPE_COMPOSITION)
  * ground truth = SPAN teks di dokumen sumber (bukan ID chunk), sehingga adil untuk ketiga
    strategi chunking
  * validasi guru pada 20-30% query + Cohen's Kappa

Alur kerja:
  1. export_query_template()   -> ground_truth/queries_template.json
       Tiap slot sudah berisi `evidence_texts` (kandidat potongan dokumen). Isi field `query`
       (boleh dibantu AI), koreksi `evidence_texts` bila perlu (tiap item harus tetap kutipan
       persis dari dokumen; 1 item = 1 span ground truth).
  2. build_queries()           -> ground_truth/queries.json  (+ laporan validasi)
       Kutipan dipetakan ke posisi karakter (span) di dokumen yang sudah dibersihkan.
  3. export_teacher_sheet()    -> ground_truth/teacher_sheet.csv (+ teacher_key.json)
       Lembar penilaian buta untuk guru. Guru mengisi kolom `teacher_label` (1 = relevan, 0 = tidak).
  4. compute_kappa()           -> Cohen's Kappa + daftar ketidaksesuaian untuk ditinjau ulang.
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
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import config
from alignment import DocIndex
from cleaning import ChunkContentCleaner, load_dataset

TEMPLATE_PATH = config.GROUND_TRUTH_DIR / "queries_template.json"
TEACHER_SHEET_PATH = config.GROUND_TRUTH_DIR / "teacher_sheet.csv"
TEACHER_KEY_PATH = config.GROUND_TRUTH_DIR / "teacher_key.json"
KAPPA_REPORT_PATH = config.GROUND_TRUTH_DIR / "kappa_report.json"
KAPPA_DISAGREE_PATH = config.GROUND_TRUTH_DIR / "kappa_disagreements.csv"

TYPES = list(config.QUERY_TYPE_COMPOSITION)
MIN_BLOCK_CHARS = 250
_DEFINITION_RE = re.compile(r"\b(adalah|merupakan|yaitu|disebut|didefinisikan|dimaksud dengan)\b", re.IGNORECASE)


# ──────────────────────────────────────────────────────────────────────────
# BLOK TEKS KANDIDAT
# ──────────────────────────────────────────────────────────────────────────
# Hasil pemeriksaan 26 buku asli: ~3.900 blok "kandidat" ternyata deskripsi gambar hasil VLM
# ("> **Deskripsi Visual:** ..."), sisanya banyak daftar, soal latihan, dan front/back matter.
# Semuanya disaring supaya evidence hanya berupa paragraf penjelasan materi.

MAX_BLOCK_CHARS = 2000
MAX_RUN_CHARS = 8000                 # blok-blok evidence untuk satu query harus berdekatan di dokumen

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.*?)[ \t]*$", re.M)
_PAGE_TITLE_RE = re.compile(r"halaman\s+(\d+)", re.IGNORECASE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_BAD_START = ("#", "|", "!", "<", ">", "*", "-", "•", "`", "$", "(", "[")
_BAD_CONTENT_RE = re.compile(r"deskripsi visual|🖼|📊|📄|!\[|<img|<br|https?:|www\.", re.IGNORECASE)
# Deskripsi tabel/gambar hasil VLM yang disisipkan ekstraktor sebagai paragraf biasa (~9% blok yang lolos filter lain).
_VLM_START_RE = re.compile(
    r"^(tabel|gambar|diagram|grafik|foto|ilustrasi|peta|bagan|skema|kolom)\s+(ini|tersebut|di\s+atas|berjudul)\b|"
    r"^the\s+(image|table|picture|figure|diagram)\b|^(this|these)\s+(image|table|figure|picture)\b", re.IGNORECASE)
_INSTRUCTION_RE = re.compile(
    r"\b(kerjakan|jawablah|diskusikan|tuliskan|carilah|buatlah|lakukanlah|amatilah|isilah|"
    r"hitunglah|sebutkan|jelaskan|tentukan|perhatikan(lah)?\s+(gambar|tabel|teks)|bacalah)\b", re.IGNORECASE)

# Heading yang bagian isinya BUKAN materi: front/back matter, soal, tugas, kegiatan.
_EXCLUDE_HEADING_RES = [re.compile(x, re.IGNORECASE) for x in (
    r"^(kata\s+)?pengantar$", r"^prakata", r"^daftar\s+\w+", r"glosarium", r"^indeks", r"hak\s+cipta", r"disklaimer",
    r"profil", r"riwayat", r"^judul\s+(buku|penelitian)", r"sumber\s+(gambar|referensi)", r"referensi", r"lampiran",
    r"kunci\s+jawaban", r"uji\s+kompetensi", r"asesmen", r"penilaian", r"latihan", r"evaluasi", r"^soal", r"^tugas",
    r"^pertanyaan", r"pengayaan", r"remedial", r"refleksi", r"petunjuk", r"^task\b", r"^kegiatan\b", r"^aktivitas\b",
    r"^contoh\b", r"^masalah\b", r"peta\s+konsep", r"kata\s+kunci", r"tujuan\s+pembelajaran", r"^catatan",
)]


def _heading_excluded(titles) -> bool:
    return any(rx.search(t.strip()) for t in titles for rx in _EXCLUDE_HEADING_RES)


def _clean_title(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.,:()/'\-]", " ", t)).strip()


def _block_problem(text: str) -> Optional[str]:
    """Alasan sebuah blok TIDAK layak jadi evidence (None = layak)."""
    if len(text) < MIN_BLOCK_CHARS:
        return "pendek"
    if len(text) > MAX_BLOCK_CHARS:
        return "panjang"
    if text.startswith(_BAD_START) or _BAD_CONTENT_RE.search(text):
        return "format/visual"
    if _VLM_START_RE.search(text[:120]) or "topik utama" in text[:300].lower():
        return "deskripsi-vlm"
    sents = [x for x in _SENT_SPLIT_RE.split(text) if x.strip()]
    if len(sents) < 2:
        return "kalimat<2"
    if sum(x.rstrip().endswith("?") for x in sents) / len(sents) > 0.4:
        return "pertanyaan"
    if len(_INSTRUCTION_RE.findall(text)) >= 2:
        return "instruksi"
    nonspace = [c for c in text if not c.isspace()]
    alpha = sum(c.isalpha() for c in nonspace) / len(nonspace)
    digits = sum(c.isdigit() for c in nonspace) / len(nonspace)
    arabic = sum("\u0600" <= c <= "\u06ff" for c in nonspace) / len(nonspace)
    if alpha < 0.78 or digits > 0.12 or arabic > 0.08:
        return "simbol/angka/arab"
    avg_words = sum(len(x.split()) for x in sents) / len(sents)
    if not 6 <= avg_words <= 45:
        return "panjang-kalimat"
    return None


def _blocks(text: str) -> List[Dict[str, Any]]:
    """Pecah dokumen jadi blok (dipisah baris kosong), lengkap dengan konteks heading, halaman, dan kelayakan."""
    heads = [(m.start(), len(m.group(1)), m.group(2)) for m in _HEADING_RE.finditer(text)]
    hp, stack, page = 0, {}, None
    out, seen = [], set()
    for m in re.finditer(r"\S[\s\S]*?(?=\n[ \t]*\n|\Z)", text):
        while hp < len(heads) and heads[hp][0] <= m.start():
            _, level, title = heads[hp]
            hp += 1
            pm = _PAGE_TITLE_RE.search(title)
            if pm:
                page = int(pm.group(1))
            elif level <= 4:
                for lv in [k for k in stack if k >= level]:
                    del stack[lv]
                stack[level] = _clean_title(title)
        block = m.group().strip()
        titles = tuple(stack[k] for k in sorted(stack))
        problem = _block_problem(block)
        if problem is None and _heading_excluded(titles):
            problem = "heading-bukan-materi"
        if problem is None:
            key = re.sub(r"\W+", "", block.lower())[:100]
            if key in seen:
                problem = "duplikat"
            seen.add(key)
        out.append({
            "start": m.start(), "end": m.end(), "text": block, "eligible": problem is None, "problem": problem,
            "titles": titles, "context": " > ".join(titles), "page": page,
        })
    return out


def _runs(blocks: List[Dict[str, Any]], n: int, same_section: bool) -> List[List[int]]:
    """Semua rangkaian n blok layak yang berurutan (dilewati judul/penanda halaman di antaranya) dan berdekatan."""
    elig = [i for i, b in enumerate(blocks) if b["eligible"]]
    runs = []
    for pos in range(len(elig) - n + 1):
        run = elig[pos : pos + n]
        if blocks[run[-1]]["end"] - blocks[run[0]]["start"] > MAX_RUN_CHARS:
            continue
        if same_section and len({blocks[i]["titles"] for i in run}) > 1:
            continue
        runs.append(run)
    return runs


def _pick_evidence(blocks, qtype: str, rng: random.Random, used: set, window: Optional[Tuple[int, int]] = None):
    """Pilih blok kandidat untuk satu slot query. Return (indeks blok, [teks per blok]) atau None.

    'hubungan' = 2 paragraf berurutan, 'konteks_luas' = 3 paragraf berurutan (diutamakan satu subbab);
    `window` = (char_awal, char_akhir) supaya ketujuh query satu buku tersebar di seluruh buku."""
    n = {"hubungan": 2, "konteks_luas": 3}.get(qtype, 1)
    for same_section in ((True, False) if n > 1 else (False,)):
        runs = [r for r in _runs(blocks, n, same_section) if not set(r) & used]
        in_window = [r for r in runs if window and window[0] <= blocks[r[0]]["start"] < window[1]]
        for pool in (in_window, runs):
            if qtype == "definisi":
                pool = [r for r in pool if any(_DEFINITION_RE.search(blocks[i]["text"]) for i in r)] or pool
            if pool:
                run = rng.choice(pool)
                return run, [blocks[i]["text"] for i in run]
    return None


# ──────────────────────────────────────────────────────────────────────────
# 1. TEMPLATE QUERY
# ──────────────────────────────────────────────────────────────────────────

def export_query_template(
    path: Path = TEMPLATE_PATH,
    seed: int = config.EVAL_RANDOM_SEED,
    overwrite: bool = False,
) -> Path:
    """Buat template (jumlah buku x 7) slot query dengan kandidat `evidence_texts` per slot.

    Kandidat dipilih acak (seed tetap) dari paragraf materi yang lolos filter, dan ketujuh slot satu buku
    disebar ke tujuh zona berbeda di buku itu. Tiap slot juga memuat `context` (judul bab/subbab) dan `page`."""
    if path.exists() and not overwrite:
        print(f"[groundtruth] '{path}' sudah ada, dilewati (overwrite=False) supaya isian manual tidak hilang.")
        return path

    slots: List[str] = []
    for t, n in config.QUERY_TYPE_COMPOSITION.items():
        slots += [t] * n
    assert len(slots) == config.QUERIES_PER_BOOK, "config.QUERY_TYPE_COMPOSITION tidak berjumlah QUERIES_PER_BOOK"

    entries = []
    docs = sorted(load_dataset(verbose=False), key=lambda d: d.source_file)
    for b, doc in enumerate(docs, 1):
        blocks = _blocks(doc.text)
        elig = [x for x in blocks if x["eligible"]]
        rng = random.Random(f"{seed}-{doc.source_file}")
        lo, hi = (elig[0]["start"], elig[-1]["end"]) if elig else (0, len(doc.text))
        edges = [lo + (hi - lo) * k // len(slots) for k in range(len(slots) + 1)]
        zones = list(range(len(slots)))
        rng.shuffle(zones)                                   # urutan zona acak, tipe query tetap urut
        used: set = set()
        for q, qtype in enumerate(slots, 1):
            z = zones[q - 1]
            picked = _pick_evidence(blocks, qtype, rng, used, window=(edges[z], edges[z + 1]))
            if picked is None:
                evidence, ctx, page = [], "", None
                print(f"[groundtruth] ⚠ {doc.source_file}: tidak ada kandidat evidence untuk tipe '{qtype}'.")
            else:
                idx, evidence = picked
                used.update(idx)
                ctx, page = blocks[idx[0]]["context"], blocks[idx[0]]["page"]
            entries.append({
                "query_id": f"B{b:02d}-Q{q}",
                "source_file": doc.source_file,
                "mata_pelajaran": doc.mata_pelajaran,
                "query_type": qtype,
                "query": "",
                "evidence_texts": evidence,      # daftar kutipan (1 kutipan = 1 span); boleh diedit/ditambah
                "context": ctx,                  # jejak judul bab > subbab tempat evidence berada
                "page": page,
                "notes": "",
            })

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    n_empty = sum(1 for e in entries if not e["evidence_texts"])
    print(f"[groundtruth] Template {len(entries)} slot ({len(docs)} buku, {n_empty} slot tanpa kandidat) -> {path}")
    print("[groundtruth] Isi field 'query' (querygen.generate_queries bisa melakukannya); periksa 'evidence_texts'.")
    return path


# ──────────────────────────────────────────────────────────────────────────
# 2. BANGUN queries.json (resolusi span) + VALIDASI
# ──────────────────────────────────────────────────────────────────────────

def validate_queries(queries: List[Dict[str, Any]], books: Optional[List[str]] = None) -> Dict[str, Any]:
    """Cek kesesuaian query set dengan rancangan di skripsi. Return {'ok', 'issues', 'summary'}."""
    issues: List[str] = []

    n_books = len(books) if books is not None else len({q["source_file"] for q in queries})
    if len(queries) != n_books * config.QUERIES_PER_BOOK:
        issues.append(f"jumlah query {len(queries)} != {n_books} buku x {config.QUERIES_PER_BOOK} = {n_books * config.QUERIES_PER_BOOK}")

    ids = Counter(q["query_id"] for q in queries)
    issues += [f"query_id ganda: {k}" for k, v in ids.items() if v > 1]

    texts = Counter(q["query"].strip().lower() for q in queries)
    issues += [f"teks query ganda: '{k[:60]}'" for k, v in texts.items() if v > 1]

    by_book: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_book[q["source_file"]].append(q)
        if not q["spans"] or any(s["char_end"] <= s["char_start"] for s in q["spans"]):
            issues.append(f"{q['query_id']}: span ground truth kosong/tidak valid")

    if books is not None:
        issues += [f"buku '{b}' ada di daftar buku tapi tidak punya query" for b in books if b not in by_book]
        issues += [f"buku '{b}' punya query tapi tidak ada di daftar buku" for b in by_book if b not in set(books)]

    for book, qs in sorted(by_book.items()):
        if len(qs) != config.QUERIES_PER_BOOK:
            issues.append(f"{book}: {len(qs)} query (seharusnya {config.QUERIES_PER_BOOK})")
        got = Counter(q["query_type"] for q in qs)
        if dict(got) != config.QUERY_TYPE_COMPOSITION:
            issues.append(f"{book}: komposisi tipe {dict(got)} != {config.QUERY_TYPE_COMPOSITION}")

    summary = {
        "n_queries": len(queries),
        "n_books": len(by_book),
        "by_type": dict(Counter(q["query_type"] for q in queries)),
    }
    return {"ok": not issues, "issues": issues, "summary": summary}


def build_queries(
    template_path: Path = TEMPLATE_PATH,
    out_path: Path = config.QUERY_FILE,
    min_match: float = 0.9,
) -> Dict[str, Any]:
    """Baca template yang sudah diisi -> petakan evidence ke span -> tulis queries.json -> validasi."""
    entries = json.loads(Path(template_path).read_text(encoding="utf-8"))
    docs = {d.source_file: d for d in load_dataset(verbose=False)}
    indexes: Dict[str, DocIndex] = {}

    queries, problems = [], []
    for e in entries:
        qid = e["query_id"]
        query = (e.get("query") or "").strip()
        if not query:
            problems.append(f"{qid}: field 'query' masih kosong")
            continue
        doc = docs.get(e["source_file"])
        if doc is None:
            problems.append(f"{qid}: buku '{e['source_file']}' tidak ada di dataset terpilih")
            continue
        idx = indexes.setdefault(doc.source_file, DocIndex(doc.text))

        evidences = [t for t in (e.get("evidence_texts") or []) if t and t.strip()]
        if not evidences:
            problems.append(f"{qid}: 'evidence_texts' kosong")
            continue
        spans, matches = [], []
        for ev in evidences:
            loc = idx.locate_text(ev)
            if loc is None or loc[2] < min_match:
                problems.append(f"{qid}: evidence tidak ditemukan/tidak cocok di dokumen (skor={None if loc is None else round(loc[2], 2)})")
                spans = []
                break
            spans.append({"char_start": loc[0], "char_end": loc[1]})
            matches.append(round(loc[2], 3))
        if not spans:
            continue
        queries.append({
            "query_id": qid,
            "source_file": e["source_file"],
            "mata_pelajaran": e.get("mata_pelajaran"),
            "query_type": e["query_type"],
            "query": query,
            "evidence_texts": evidences,
            "spans": spans,
            "evidence_match": matches,
        })

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")

    from cleaning import load_book_list
    report = validate_queries(queries, books=load_book_list())
    report["issues"] = problems + report["issues"]
    report["ok"] = not report["issues"]

    print(f"[groundtruth] {len(queries)}/{len(entries)} query valid -> {out_path}")
    if report["issues"]:
        print(f"[groundtruth] ⚠ {len(report['issues'])} masalah:")
        for s in report["issues"][:40]:
            print("   -", s)
        if len(report["issues"]) > 40:
            print(f"   ... dan {len(report['issues']) - 40} lagi")
    else:
        print("[groundtruth] ✅ query set lengkap & sesuai rancangan skripsi.")
    return report


def load_queries(path: Path = config.QUERY_FILE, strict: bool = True) -> List[Dict[str, Any]]:
    """Muat queries.json. strict=True: gagal bila query set tidak lengkap / tidak sesuai skripsi."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan groundtruth.export_query_template() lalu build_queries().")
    queries = json.loads(path.read_text(encoding="utf-8"))
    if strict:
        from cleaning import load_book_list
        report = validate_queries(queries, books=load_book_list())
        if not report["ok"]:
            raise ValueError(
                "queries.json belum memenuhi rancangan skripsi:\n  - " + "\n  - ".join(report["issues"][:20])
                + "\nPerbaiki, atau pakai load_queries(strict=False) untuk uji coba."
            )
    return queries


# ──────────────────────────────────────────────────────────────────────────
# 3. LEMBAR PENILAIAN GURU (buta) + 4. COHEN'S KAPPA
# ──────────────────────────────────────────────────────────────────────────

def _teacher_picks(queries: List[Dict[str, Any]], fraction: float) -> List[Dict[str, Any]]:
    """Sampel proporsional: per buku diambil round(fraction x 7) query, tipenya dirotasi antar buku."""
    by_book: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_book[q["source_file"]].append(q)
    picked: List[Dict[str, Any]] = []
    for i, (book, qs) in enumerate(sorted(by_book.items())):
        k = max(1, round(fraction * len(qs)))
        order = TYPES[i % len(TYPES):] + TYPES[: i % len(TYPES)]
        pool, chosen = list(qs), []
        for t in order:
            if len(chosen) >= k:
                break
            for q in pool:
                if q["query_type"] == t:
                    chosen.append(q)
                    pool.remove(q)
                    break
        while len(chosen) < k and pool:
            chosen.append(pool.pop(0))
        picked += chosen
    return picked


def _flagged_query_ids() -> set:
    """query_id yang ditandai gen_status != "ok" di queries_template.json (dihindari sebagai sampel guru)."""
    path = config.GROUND_TRUTH_DIR / "queries_template.json"
    if not path.exists():
        return set()
    items = json.loads(path.read_text(encoding="utf-8"))
    items = items if isinstance(items, list) else items.get("queries", [])
    return {x["query_id"] for x in items if x.get("gen_status", "ok") != "ok"}


def _teacher_picks_per_mapel(queries: List[Dict[str, Any]], per_mapel: int = 1, avoid: Optional[set] = None) -> List[Dict[str, Any]]:
    """Tiap mata pelajaran diwakili `per_mapel` query. Deterministik: jenis query dirotasi antar mapel
    (supaya kelima jenis muncul) dan, bila satu mapel punya 2 buku (Semester 1/2), bukunya dirotasi juga."""
    by_mapel: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in queries:
        by_mapel[q.get("mata_pelajaran") or q["source_file"]].append(q)
    picked: List[Dict[str, Any]] = []
    for i, (mapel, qs) in enumerate(sorted(by_mapel.items())):
        books = sorted({q["source_file"] for q in qs})
        avoid = avoid if avoid is not None else _flagged_query_ids()
        pool = sorted(qs, key=lambda q: (q["query_id"] in avoid, q["query_id"]))   # yang bertanda diurutkan paling akhir
        chosen: List[Dict[str, Any]] = []
        for j in range(per_mapel):
            want = TYPES[(i + j) % len(TYPES)]
            book = books[(i + j) % len(books)]
            cand = ([q for q in pool if q["source_file"] == book and q["query_type"] == want and q["query_id"] not in avoid]
                    or [q for q in pool if q["query_type"] == want and q["query_id"] not in avoid]
                    or [q for q in pool if q["query_id"] not in avoid]
                    or pool)
            if cand:
                chosen.append(cand[0])
                pool = [q for q in pool if q["query_id"] != cand[0]["query_id"]]
        picked += chosen
    return picked


def export_teacher_sheet(
    queries: Optional[List[Dict[str, Any]]] = None,
    fraction: float = config.TEACHER_VALIDATION_FRACTION,
    seed: int = config.EVAL_RANDOM_SEED,
    sheet_path: Path = TEACHER_SHEET_PATH,
    key_path: Path = TEACHER_KEY_PATH,
) -> Dict[str, Any]:
    """Buat lembar penilaian buta: tiap query yang disampel muncul 2x -- dengan kandidat konteks
    ground truth (benar) dan dengan potongan dokumen lain yang jauh dari span (distraktor).
    Distraktor perlu supaya Cohen's Kappa bermakna (kalau semua item 'relevan', Kappa tidak terdefinisi).
    Guru TIDAK melihat label; kuncinya disimpan terpisah di teacher_key.json."""
    queries = queries or load_queries()
    docs = {d.source_file: d for d in load_dataset(verbose=False)}
    per_mapel = getattr(config, "TEACHER_QUERIES_PER_MAPEL", None)
    picked = _teacher_picks_per_mapel(queries, per_mapel) if per_mapel else _teacher_picks(queries, fraction)

    items = []
    for q in picked:
        doc = docs[q["source_file"]]
        rng = random.Random(f"{seed}-{q['query_id']}")
        gt_text = "\n\n".join(q["evidence_texts"])
        items.append({"query_id": q["query_id"], "query": q["query"], "candidate": gt_text, "label": 1})

        ev_len = sum(len(t) for t in q["evidence_texts"])
        far = [
            b for b in _blocks(doc.text)
            if b["eligible"] and all(abs(b["start"] - s["char_start"]) > 10_000 for s in q["spans"])
        ]
        similar = [b for b in far if 0.5 * ev_len <= len(b["text"]) <= 1.5 * ev_len] or far
        if similar:
            items.append({"query_id": q["query_id"], "query": q["query"], "candidate": rng.choice(similar)["text"], "label": 0})

    random.Random(seed).shuffle(items)
    rows, key = [], {}
    for n, it in enumerate(items, 1):
        item_id = f"T{n:03d}"
        rows.append({"item_id": item_id, "query": it["query"], "candidate_text": it["candidate"], "teacher_label": "", "catatan": ""})
        key[item_id] = {"query_id": it["query_id"], "ground_truth_label": it["label"]}

    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    with open(sheet_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    Path(key_path).write_text(json.dumps(key, indent=2), encoding="utf-8")

    n_q = len({k["query_id"] for k in key.values()})
    print(f"[groundtruth] Lembar guru: {len(rows)} item dari {n_q} query ({n_q / len(queries):.0%} dari {len(queries)}) -> {sheet_path}")
    print("[groundtruth] Minta guru mengisi kolom 'teacher_label': 1 = relevan, 0 = tidak relevan. JANGAN kirim teacher_key.json.")
    return {"n_items": len(rows), "n_queries": n_q, "fraction": n_q / len(queries)}


def cohens_kappa(labels_a: List[int], labels_b: List[int]) -> float:
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        raise ValueError("Daftar label kosong atau panjangnya berbeda.")
    cats = sorted(set(labels_a) | set(labels_b))
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in cats)
    if pe == 1.0:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1 - pe)


def interpret_kappa(k: float) -> str:      # skala Landis & Koch (1977)
    for bound, name in [(0.0, "poor"), (0.20, "slight"), (0.40, "fair"), (0.60, "moderate"), (0.80, "substantial"), (1.01, "almost perfect")]:
        if k < bound:
            return name
    return "almost perfect"


_LABEL_MAP = {"1": 1, "ya": 1, "relevan": 1, "y": 1, "0": 0, "tidak": 0, "tidak relevan": 0, "t": 0, "n": 0}


def compute_kappa(
    sheet_path: Path = TEACHER_SHEET_PATH,
    key_path: Path = TEACHER_KEY_PATH,
) -> Dict[str, Any]:
    """Hitung Cohen's Kappa antara label ground truth awal dan penilaian guru."""
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    with open(sheet_path, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    a, b, bad, empty = [], [], [], []
    for r in rows:
        raw = (r.get("teacher_label") or "").strip().lower()
        if not raw:
            empty.append(r["item_id"])
            continue
        if raw not in _LABEL_MAP:
            bad.append(f"{r['item_id']}='{raw}'")
            continue
        a.append(key[r["item_id"]]["ground_truth_label"])
        b.append(_LABEL_MAP[raw])
    if empty or bad:
        raise ValueError(f"Lembar belum lengkap: {len(empty)} kosong, label tidak dikenal: {bad[:10]}. Isi dengan 1/0.")

    k = cohens_kappa(a, b)
    tp = sum(x == 1 and y == 1 for x, y in zip(a, b))
    tn = sum(x == 0 and y == 0 for x, y in zip(a, b))
    fp = sum(x == 0 and y == 1 for x, y in zip(a, b))     # guru bilang relevan, label awal tidak
    fn = sum(x == 1 and y == 0 for x, y in zip(a, b))     # label awal relevan, guru bilang tidak
    report = {
        "n_items": len(a),
        "kappa": round(k, 4),
        "interpretation": interpret_kappa(k),
        "percent_agreement": round((tp + tn) / len(a), 4),
        "confusion": {"both_relevant": tp, "both_not": tn, "teacher_relevant_label_not": fp, "label_relevant_teacher_not": fn},
    }
    Path(KAPPA_REPORT_PATH).write_text(json.dumps(report, indent=2), encoding="utf-8")

    dis = [r | {"ground_truth_label": key[r["item_id"]]["ground_truth_label"], "query_id": key[r["item_id"]]["query_id"]}
           for r in rows if _LABEL_MAP[r["teacher_label"].strip().lower()] != key[r["item_id"]]["ground_truth_label"]]
    if dis:
        with open(KAPPA_DISAGREE_PATH, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dis[0].keys()))
            w.writeheader()
            w.writerows(dis)

    print(f"[groundtruth] Cohen's Kappa = {k:.3f} ({report['interpretation']}), agreement {report['percent_agreement']:.1%}, n={len(a)}")
    if dis:
        print(f"[groundtruth] {len(dis)} item tidak sesuai -> tinjau ulang di {KAPPA_DISAGREE_PATH}")
    return report