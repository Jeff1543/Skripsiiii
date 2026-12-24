"""
querygen.py
===========
Pembuat query (dibantu AI) untuk 182 slot ground truth, sesuai Bab 3: "Pembentukan query dilakukan dengan
bantuan AI berdasarkan informasi pada dokumen ... kemudian diseleksi untuk memastikan informasi yang ditanyakan
tersedia pada dokumen".

Alur:
  1. groundtruth.export_query_template()          -> pilih paragraf evidence + konteks heading per slot
  2. querygen.generate_queries()                  -> LLM menulis 1 query per slot (7 query per buku sekali panggil)
        - cek otomatis tiap query (berdiri sendiri, tidak menyalin kalimat, nyambung ke evidence, tidak kembar)
        - query gagal cek diulang dgn umpan balik; yang tetap gagal ditandai gen_status="perlu_dicek"
  3. querygen.audit_queries()                     -> query_review.csv untuk SELEKSI MANUAL (wajib, sesuai skripsi):
        flag ambigu lintas buku (paragraf mirip di buku lain), peringkat evidence secara leksikal, dsb.
  4. querygen.apply_review()                      -> tulis balik hasil revisi/penolakan dari CSV
  5. groundtruth.build_queries()                  -> queries.json (span ground truth)

Backend LLM (pilih salah satu):
  * AnthropicBackend()       -> butuh ANTHROPIC_API_KEY (env / file .env). Model: env QUERYGEN_MODEL
  * CallableBackend(fn)      -> fn(system: str, user: str) -> str, untuk LLM lain (OpenAI, Gemini, lokal, dst)
  * Mode manual              -> export_manual_prompts() lalu tempel ke chat LLM apa pun, simpan jawabannya,
                                import_manual_responses()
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
import os
import re
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import config
from alignment import normalize_words

TEMPLATE_PATH = config.GROUND_TRUTH_DIR / "queries_template.json"
REVIEW_PATH = config.GROUND_TRUTH_DIR / "query_review.csv"
MANUAL_DIR = config.GROUND_TRUTH_DIR / "manual_llm"

DEFAULT_MODEL = None  # model default di backend Anthropic/OpenAI-compatible (bisa diubah lewat env QUERYGEN_MODEL)
MAX_COPY_WORDS = 7           # >= segini kata berurutan sama dengan evidence dianggap menyalin kalimat
MIN_WORDS, MAX_WORDS = 6, 40
AMBIGUITY_SIM = 0.6          # kemiripan TF-IDF evidence vs paragraf buku LAIN yang dianggap "padanan"
                             # (kalibrasi 26 buku asli: kuantil 95% = 0,48; hanya ~3% slot >= 0,6)

# ──────────────────────────────────────────────────────────────────────────
# PROMPT
# ──────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """Kamu membantu menyusun kumpulan pertanyaan uji untuk sistem tanya-jawab pembelajaran berbasis buku \
pelajaran SMA kelas 10 (Kurikulum Merdeka) bagi siswa Sekolah Rakyat. Kamu menerima paragraf-paragraf dari sebuah buku, \
lalu menulis SATU pertanyaan untuk setiap slot yang diminta, seperti pertanyaan yang akan diketik seorang siswa.

Aturan wajib untuk setiap pertanyaan:
1. Jawabannya HARUS dapat ditemukan di paragraf slot tersebut. Jangan menanyakan hal yang tidak dijawab paragraf, \
dan jangan memakai pengetahuan di luar paragraf.
2. Berdiri sendiri: siswa tidak melihat paragraf. Jangan menulis "paragraf", "teks di atas", "bacaan", "gambar/tabel \
berikut", "menurut teks", atau rujukan sejenis.
3. Spesifik: sebut nama, istilah, atau topik pembeda dari paragraf supaya pertanyaan tidak bisa dijawab oleh buku lain \
yang sejenis. Hindari pertanyaan umum seperti "Apa itu sejarah?".
4. Jangan menyalin kalimat dari paragraf. Pakai istilah kunci materi, tetapi susun kalimat tanya dengan kata-katamu \
sendiri (parafrase).
5. Satu kalimat tanya, 8-30 kata, diakhiri tanda tanya, ditulis dalam Bahasa Indonesia (nama, istilah, atau kutipan \
berbahasa asing boleh dipertahankan; buku Bahasa Inggris pun tetap ditanyakan dalam Bahasa Indonesia).
6. Pertanyaan-pertanyaan dalam satu buku harus beragam: topik berbeda dan kata tanya berbeda (apa, siapa, kapan, \
di mana, mengapa, bagaimana, sebutkan, jelaskan).
7. Ikuti panduan tipe pertanyaan pada tiap slot.

Keluarkan HANYA JSON array tanpa teks lain, tanpa pagar kode:
[{"query_id": "...", "query": "..."}, ...]"""

TYPE_GUIDE = {
    "fakta": "Pertanyaan fakta/informasi langsung: jawabannya satu informasi spesifik yang dinyatakan eksplisit di "
             "paragraf (nama, angka, tahun, tempat, istilah, jenis, urutan).",
    "definisi": "Pertanyaan definisi/konsep: menanyakan pengertian atau penjelasan sebuah istilah/konsep yang "
                "dijelaskan di paragraf.",
    "hubungan": "Pertanyaan hubungan antar konsep: menanyakan keterkaitan dua hal yang dibahas di paragraf-paragraf "
                "slot ini (sebab-akibat, pengaruh, perbandingan, perbedaan, bagian-keseluruhan). Jawabannya "
                "membutuhkan informasi dari kedua paragraf.",
    "bagian_tertentu": "Pertanyaan tentang informasi pada bagian tertentu buku: sebut topik/judul bagian (lihat "
                       "'Lokasi') secara alami di dalam pertanyaan, mis. 'Dalam pembahasan <topik bagian>, ...'.",
    "konteks_luas": "Pertanyaan yang membutuhkan konteks lebih luas: jawabannya harus merangkum atau menggabungkan "
                    "informasi dari ketiga paragraf slot ini (mis. proses/tahapan, gambaran keseluruhan, alasan-alasan).",
}

_FORBIDDEN_REF_RE = re.compile(
    r"\b(paragraf|alinea|bacaan|teks\s+(di\s+atas|berikut|tersebut|ini)|"
    r"(gambar|tabel|diagram|grafik|bagan)\s+(di\s+atas|berikut|tersebut|ini)|di\s+atas|berikut\s+ini|"
    r"menurut\s+(teks|paragraf|bacaan|penulis))\b", re.IGNORECASE)


def _compact(text: str) -> str:
    """Rapikan spasi/baris baru ekstraksi supaya mudah dibaca LLM (isi evidence yang tersimpan tidak diubah)."""
    return re.sub(r"\s+", " ", text).strip()


def build_book_prompt(book: str, entries: Sequence[Dict[str, Any]], feedback: Optional[Dict[str, Any]] = None) -> str:
    """Prompt user untuk satu buku: daftar slot + paragraf evidence (+ umpan balik percobaan sebelumnya)."""
    mapel = entries[0].get("mata_pelajaran") or ""
    lines = [f"Buku: {book}" + (f" (mata pelajaran: {mapel})" if mapel else ""), f"Jumlah slot: {len(entries)}", ""]
    for e in entries:
        lines.append(f"### Slot {e['query_id']} | tipe: {e['query_type']}")
        lines.append(f"Panduan tipe: {TYPE_GUIDE[e['query_type']]}")
        loc = e.get("context") or ""
        if loc or e.get("page"):
            lines.append(f"Lokasi: {loc}" + (f" (hlm. {e['page']})" if e.get("page") else ""))
        for i, t in enumerate(e["evidence_texts"], 1):
            lines.append(f'Paragraf {i}:\n"""\n{_compact(t)}\n"""')
        if feedback and e["query_id"] in feedback:
            prev, issues = feedback[e["query_id"]]
            lines.append(f"Percobaan sebelumnya DITOLAK: \"{prev}\" -> alasan: {'; '.join(issues)}. Tulis ulang.")
        lines.append("")
    lines.append(f"Tulis tepat {len(entries)} pertanyaan (satu per slot) dalam format JSON yang diminta.")
    return "\n".join(lines)


# ──────────────────────────────────────────────────────────────────────────
# PARSE + CEK MUTU
# ──────────────────────────────────────────────────────────────────────────

def parse_response(text: str) -> Dict[str, str]:
    """Ambil {query_id: query} dari jawaban LLM; toleran terhadap pagar kode, teks pembuka, atau objek pembungkus."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
    data = None
    for cand in (text, text[text.find("["): text.rfind("]") + 1], text[text.find("{"): text.rfind("}") + 1]):
        try:
            data = json.loads(cand)
            break
        except (json.JSONDecodeError, ValueError):
            continue
    if isinstance(data, dict):
        data = data.get("queries") or data.get("pertanyaan") or [{"query_id": k, "query": v} for k, v in data.items()]
    out: Dict[str, str] = {}
    for item in data or []:
        if isinstance(item, dict) and item.get("query_id") and isinstance(item.get("query"), str):
            out[str(item["query_id"]).strip()] = item["query"].strip()
    return out


def _longest_common_run(a: List[str], b: List[str]) -> int:
    best, prev = 0, [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            if x == y:
                cur[j] = prev[j - 1] + 1
                best = max(best, cur[j])
        prev = cur
    return best


def _content_words(words: List[str]) -> set:
    return {w for w in words if len(w) >= 4}


def check_query(query: str, entry: Dict[str, Any], seen: Optional[set] = None) -> List[str]:
    """Daftar masalah otomatis pada sebuah query (kosong = lolos)."""
    issues = []
    qw = normalize_words(query)
    if not MIN_WORDS <= len(qw) <= MAX_WORDS:
        issues.append(f"panjang {len(qw)} kata (harus {MIN_WORDS}-{MAX_WORDS})")
    if not query.rstrip().endswith("?"):
        issues.append("tidak diakhiri tanda tanya")
    m = _FORBIDDEN_REF_RE.search(query)
    if m:
        issues.append(f"merujuk dokumen ('{m.group()}')")
    ev_words = normalize_words(" ".join(entry["evidence_texts"]))
    run = _longest_common_run(qw, ev_words)
    if run >= MAX_COPY_WORDS:
        issues.append(f"menyalin {run} kata berurutan dari paragraf")
    if len(_content_words(qw) & _content_words(ev_words)) < 2:
        issues.append("hampir tidak berkaitan dengan isi paragraf")
    if entry["query_type"] == "bagian_tertentu" and entry.get("context"):
        title_words = _content_words(normalize_words(" ".join(entry["context"].split(" > ")[-2:])))
        if title_words and not (title_words & _content_words(qw)):
            issues.append("tidak menyebut topik/judul bagian")
    if seen is not None and " ".join(qw) in seen:
        issues.append("kembar dengan query lain")
    return issues


# ──────────────────────────────────────────────────────────────────────────
# BACKEND LLM
# ──────────────────────────────────────────────────────────────────────────

class CallableBackend:
    """Bungkus fungsi apa pun `fn(system, user) -> str` (OpenAI, Gemini, model lokal, dst)."""

    def __init__(self, fn: Callable[[str, str], str]):
        self.fn = fn

    def __call__(self, system: str, user: str) -> str:
        return self.fn(system, user)


class AnthropicBackend:
    """Claude lewat Messages API (urllib saja, tanpa dependensi tambahan)."""

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None, max_tokens: int = 4000,
                 base_url: str = "https://api.anthropic.com", timeout: int = 180, max_attempts: int = 5,
                 backoff: float = 2.0, temperature: Optional[float] = None):
        self.temperature = temperature   # None = bawaan API; isi 0.0 untuk penilaian yang dapat diulang (LLM judge)
        self.model = model or os.getenv("QUERYGEN_MODEL") or DEFAULT_MODEL
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY belum diisi. Taruh di file .env (ANTHROPIC_API_KEY=...) atau pakai "
                               "CallableBackend / mode manual (export_manual_prompts).")
        self.max_tokens, self.base_url, self.timeout, self.max_attempts = max_tokens, base_url.rstrip("/"), timeout, max_attempts
        self.backoff = backoff

    def __call__(self, system: str, user: str) -> str:
        payload = {
            "model": self.model, "max_tokens": self.max_tokens, "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        body = json.dumps(payload).encode("utf-8")
        headers = {"content-type": "application/json", "x-api-key": self.api_key, "anthropic-version": "2023-06-01"}
        for attempt in range(1, self.max_attempts + 1):
            try:
                req = urllib.request.Request(f"{self.base_url}/v1/messages", data=body, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read().decode("utf-8"))
                return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
            except urllib.error.HTTPError as e:
                if e.code in (408, 429, 500, 502, 503, 504, 529) and attempt < self.max_attempts:
                    time.sleep(min(self.backoff ** attempt, 30))
                    continue
                raise RuntimeError(f"Anthropic API error {e.code}: {e.read().decode('utf-8', 'ignore')[:300]}") from e
            except (urllib.error.URLError, TimeoutError):
                if attempt < self.max_attempts:
                    time.sleep(min(self.backoff ** attempt, 30))
                    continue
                raise
        raise RuntimeError("Anthropic API gagal setelah beberapa percobaan")

class OpenAICompatibleBackend:
    """Backend untuk API berformat OpenAI (POST {base_url}/chat/completions): Gemini, Groq, OpenRouter, Ollama, dst.

    * `model` boleh berisi beberapa nama dipisah koma. Kalau model pertama tidak ada (404) atau kuotanya habis
      (429 yang menetap), dicoba model berikutnya.
    * `min_interval` = jeda minimal antar panggilan (detik) supaya tidak menabrak batas request/menit tier gratis.
    * 429/5xx dicoba ulang dengan jeda (mengikuti header Retry-After kalau ada)."""

    def __init__(self, base_url: str, api_key: Optional[str] = None, model: Optional[str] = None,
                 extra: Optional[Dict[str, Any]] = None, min_interval: float = 0.0, timeout: int = 180,
                 max_attempts: int = 4, backoff: float = 2.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.models = [m.strip() for m in (model or "").split(",") if m.strip()]
        if not self.models:
            raise RuntimeError("Nama model belum diisi. Set QUERYGEN_MODEL di .env (boleh beberapa, dipisah koma).")
        self.extra = dict(extra or {})
        self.min_interval, self.timeout, self.max_attempts, self.backoff = float(min_interval), timeout, max_attempts, backoff
        self._last_call = 0.0

    def _post(self, model: str, system: str, user: str) -> str:
        body = {"model": model, "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}], **self.extra}
        # User-Agent bawaan urllib ("Python-urllib/3.x") diblokir Cloudflare di depan sebagian penyedia
        # (mis. Groq: HTTP 403 "error code: 1010"), jadi dikirim User-Agent sendiri.
        headers = {"content-type": "application/json", "accept": "application/json",
                   "user-agent": "skripsi-rag-pipeline/1.0"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
        return data["choices"][0]["message"].get("content") or ""

    def __call__(self, system: str, user: str) -> str:
        last_error = "tidak ada percobaan"
        for model in self.models:
            for attempt in range(1, self.max_attempts + 1):
                wait = self.min_interval - (time.time() - self._last_call)
                if wait > 0:
                    time.sleep(wait)
                self._last_call = time.time()
                try:
                    return self._post(model, system, user)
                except urllib.error.HTTPError as e:
                    last_error = f"{model}: HTTP {e.code} {e.read().decode('utf-8', 'ignore')[:300]}"
                    if e.code == 404:
                        break                                          # model tidak ada -> model berikutnya
                    if e.code in (408, 429, 500, 502, 503, 504, 529):
                        retry_after = e.headers.get("Retry-After") if e.headers else None
                        try:
                            delay = float(retry_after) if retry_after else min(self.backoff ** attempt, 60)
                        except ValueError:
                            delay = min(self.backoff ** attempt, 60)
                        if attempt < self.max_attempts and delay <= 120:   # Retry-After panjang = kuota harian habis
                            time.sleep(delay)
                            continue
                        break
                    raise RuntimeError(f"API error {last_error}") from e   # 400/401/403: salah key / parameter, jangan diulang
                except (urllib.error.URLError, TimeoutError) as e:
                    last_error = f"{model}: {e}"
                    if attempt < self.max_attempts:
                        time.sleep(min(self.backoff ** attempt, 60))
                        continue
                    break
        raise RuntimeError(
            f"Semua model gagal. Terakhir: {last_error}. Kalau ini 429, kuota gratis sedang habis: tunggu atau "
            f"jalankan lagi nanti (query yang sudah jadi tersimpan), atau tambahkan model cadangan di QUERYGEN_MODEL."
        )


# Preset penyedia (semuanya punya jalur gratis). Model Gemini yang gratis per Okt 2026: gemini-3.8-flash,
# gemini-3.7-flash, gemini-3.6-flash, gemini-3.5-flash-lite, dst. (cek daftar & kuota di https://aistudio.google.com).
PROVIDERS: Dict[str, Dict[str, Any]] = {
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
               "key_env": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
               "model": "gemini-3.8-flash,gemini-3.7-flash,gemini-3.5-flash-lite",
               "extra": {"reasoning_effort": "low"}, "min_interval": 6.0},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": ("GROQ_API_KEY",), "model": None,
             "extra": {}, "min_interval": 3.0},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": ("OPENROUTER_API_KEY",), "model": None,
                   "extra": {}, "min_interval": 3.0},
    "ollama": {"base_url": "http://localhost:11434/v1", "key_env": (), "model": None, "extra": {}, "min_interval": 0.0},
}


def _first_env(names) -> Optional[str]:
    for n in names:
        v = (os.getenv(n) or "").strip().strip("'\"")
        if v:
            return v
    return None


def default_backend():
    """Pilih backend dari .env. Urutan otomatis: Gemini -> Groq -> OpenRouter -> Anthropic (berbayar).
    Paksa dengan QUERYGEN_PROVIDER=gemini|groq|openrouter|ollama|anthropic. Model: QUERYGEN_MODEL (koma = cadangan).
    Jeda antar panggilan: QUERYGEN_MIN_INTERVAL (detik)."""
    provider = (os.getenv("QUERYGEN_PROVIDER") or "").strip().lower()
    if not provider:
        for name in ("gemini", "groq", "openrouter"):
            if _first_env(PROVIDERS[name]["key_env"]):
                provider = name
                break
        else:
            provider = "anthropic" if os.getenv("ANTHROPIC_API_KEY") else ""
    if not provider:
        raise RuntimeError(
            "Belum ada API key LLM di .env. Opsi gratis: (1) Gemini: ambil key di https://aistudio.google.com/apikey lalu "
            "isi GEMINI_API_KEY; (2) Ollama lokal: QUERYGEN_PROVIDER=ollama + QUERYGEN_MODEL=<model>; (3) mode manual: "
            "export_manual_prompts() lalu tempel ke chat LLM mana pun."
        )
    if provider == "anthropic":
        return AnthropicBackend()
    if provider not in PROVIDERS:
        raise RuntimeError(f"QUERYGEN_PROVIDER '{provider}' tidak dikenal. Pilihan: {', '.join(PROVIDERS)}, anthropic")
    cfg = PROVIDERS[provider]
    key = _first_env(cfg["key_env"])
    if cfg["key_env"] and not key:
        raise RuntimeError(f"{' atau '.join(cfg['key_env'])} belum diisi di .env (provider '{provider}').")
    interval = os.getenv("QUERYGEN_MIN_INTERVAL")
    return OpenAICompatibleBackend(
        base_url=os.getenv("QUERYGEN_BASE_URL") or cfg["base_url"], api_key=key,
        model=os.getenv("QUERYGEN_MODEL") or cfg["model"], extra=cfg["extra"],
        min_interval=float(interval) if interval else cfg["min_interval"],
    )
    
# ──────────────────────────────────────────────────────────────────────────
# GENERATE
# ──────────────────────────────────────────────────────────────────────────

def _load(path: Path) -> List[Dict[str, Any]]:
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} belum ada. Jalankan groundtruth.export_query_template() dulu.")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _save(path: Path, entries: List[Dict[str, Any]]) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)                       # tulis atomik: file template tidak rusak kalau proses terhenti


def _by_book(entries: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for e in entries:
        out[e["source_file"]].append(e)
    return out


def _norm(q: str) -> str:
    return " ".join(normalize_words(q))


def _apply(entry: Dict[str, Any], query: str, issues: List[str]) -> None:
    entry["query"] = query
    entry["gen_status"] = "ok" if not issues else "perlu_dicek"
    entry["gen_issues"] = issues


def generate_queries(
    backend=None,
    template_path: Path = TEMPLATE_PATH,
    books: Optional[Sequence[str]] = None,
    max_retries: int = 2,
    overwrite: bool = False,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Isi field `query` di template dengan LLM. Aman dijalankan ulang: slot yang sudah terisi dilewati
    (overwrite=False), dan file disimpan setelah tiap buku, jadi kalau terhenti tinggal jalankan lagi."""
    backend = backend or default_backend()
    entries = _load(template_path)
    seen = {_norm(e["query"]) for e in entries if e.get("query")}
    stats = {"books": 0, "generated": 0, "need_check": 0, "skipped": 0}

    for book, group in _by_book(entries).items():
        if books and book not in books:
            continue
        pending = [e for e in group if (overwrite or not e.get("query")) and e["evidence_texts"]]
        stats["skipped"] += len(group) - len(pending)
        if not pending:
            continue
        if overwrite:
            seen -= {_norm(e["query"]) for e in pending if e.get("query")}

        feedback: Dict[str, Any] = {}
        last: Dict[str, str] = {}
        todo = list(pending)
        for attempt in range(max_retries + 1):
            if not todo:
                break
            got = parse_response(backend(SYSTEM_PROMPT, build_book_prompt(book, todo, feedback)))
            failed = []
            for e in todo:
                q = got.get(e["query_id"])
                issues = check_query(q, e, seen) if q else ["tidak ada di jawaban LLM"]
                if q:
                    last[e["query_id"]] = q
                if issues:
                    feedback[e["query_id"]] = (q or "", issues)
                    failed.append(e)
                else:
                    _apply(e, q, [])
                    seen.add(_norm(q))
            todo = failed
            if verbose and failed:
                print(f"[querygen] {book[:40]}: percobaan {attempt + 1}, {len(failed)} slot belum lolos cek")

        for e in todo:                                       # tetap gagal -> simpan percobaan terakhir, tandai
            _apply(e, last.get(e["query_id"], ""), feedback[e["query_id"]][1])
            if e["query"]:
                seen.add(_norm(e["query"]))
        _save(template_path, entries)
        stats["books"] += 1
        stats["generated"] += len(pending)
        stats["need_check"] += len(todo)
        if verbose:
            print(f"[querygen] ✓ {book[:48]:48s} {len(pending) - len(todo)}/{len(pending)} lolos cek")

    print(f"[querygen] Selesai: {stats['generated']} query dibuat ({stats['need_check']} perlu dicek manual), "
          f"{stats['skipped']} slot dilewati. -> {template_path}")
    return stats


# ──────────────────────────────────────────────────────────────────────────
# MODE MANUAL (tempel ke chat LLM apa pun)
# ──────────────────────────────────────────────────────────────────────────

def export_manual_prompts(template_path: Path = TEMPLATE_PATH, out_dir: Path = MANUAL_DIR) -> Path:
    """Tulis satu file prompt per buku (system + user) untuk ditempel ke chat LLM mana pun."""
    entries = _load(template_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for book, group in _by_book(entries).items():
        pending = [e for e in group if not e.get("query") and e["evidence_texts"]]
        if not pending:
            continue
        code = pending[0]["query_id"].split("-")[0]
        (out_dir / f"{code}.prompt.txt").write_text(
            f"{SYSTEM_PROMPT}\n\n=====\n\n{build_book_prompt(book, pending)}\n", encoding="utf-8")
        n += 1
    print(f"[querygen] {n} file prompt -> {out_dir}. Tempel isi tiap file ke LLM, simpan JAWABANNYA sebagai "
          f"<kode>.response.txt (mis. B01.response.txt) di folder yang sama, lalu import_manual_responses().")
    return out_dir


def import_manual_responses(template_path: Path = TEMPLATE_PATH, in_dir: Path = MANUAL_DIR) -> Dict[str, int]:
    """Baca <kode>.response.txt dari mode manual, cek mutu, dan isi template."""
    entries = _load(template_path)
    seen = {_norm(e["query"]) for e in entries if e.get("query")}
    by_id = {e["query_id"]: e for e in entries}
    stats = {"files": 0, "ok": 0, "need_check": 0, "missing": 0}
    for fp in sorted(Path(in_dir).glob("*.response.txt")):
        stats["files"] += 1
        for qid, q in parse_response(fp.read_text(encoding="utf-8")).items():
            e = by_id.get(qid)
            if e is None or e.get("query"):
                continue
            issues = check_query(q, e, seen)
            _apply(e, q, issues)
            seen.add(_norm(q))
            stats["need_check" if issues else "ok"] += 1
    stats["missing"] = sum(1 for e in entries if e["evidence_texts"] and not e.get("query"))
    _save(template_path, entries)
    print(f"[querygen] Impor: {stats['ok']} lolos, {stats['need_check']} perlu dicek, {stats['missing']} slot masih kosong.")
    return stats


# ──────────────────────────────────────────────────────────────────────────
# AUDIT + REVIEW (seleksi manual)
# ──────────────────────────────────────────────────────────────────────────

def _corpus_blocks():
    """Semua paragraf (>= 150 karakter, bukan deskripsi gambar) dari 26 buku untuk uji kemiripan leksikal."""
    import groundtruth
    from cleaning import load_dataset

    rows = []
    for doc in load_dataset(verbose=False):
        for b in groundtruth._blocks(doc.text):
            if len(b["text"]) >= 150 and b["problem"] not in ("format/visual", "deskripsi-vlm"):
                rows.append((doc.source_file, b["text"]))
    return rows


def audit_queries(template_path: Path = TEMPLATE_PATH, out_csv: Path = REVIEW_PATH) -> "Any":
    """Buat query_review.csv untuk seleksi manual. Selain cek mutu per query, dipakai TF-IDF seluruh korpus untuk:
      * ambigu_lintas_buku : evidence punya padanan hampir kembar di BUKU LAIN (kemiripan TF-IDF paragraf-vs-paragraf
                             >= AMBIGUITY_SIM). Ground truth hanya menandai span di buku sumber, jadi sistem yang
                             menemukan padanan itu di buku lain akan dinilai salah -> pertimbangkan ganti evidence.
      * peringkat_evidence : peringkat evidence di antara semua paragraf korpus menurut kemiripan leksikal dgn query
                             (informasi seberapa 'sulit' secara leksikal; bukan tolok ukur benar/salah)
    """
    import numpy as np
    import pandas as pd
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
    except ImportError as e:                                    # sklearn ikut terpasang bersama sentence-transformers
        raise ImportError("audit_queries membutuhkan scikit-learn (pip install scikit-learn)") from e

    entries = [e for e in _load(template_path) if e.get("query")]
    books_txt = _corpus_blocks()
    corpus = [t for _, t in books_txt]
    corpus_book = np.array([b for b, _ in books_txt])
    index_by_key = {(b, t): i for i, (b, t) in enumerate(books_txt)}

    vec = TfidfVectorizer(sublinear_tf=True, strip_accents="unicode", lowercase=True)
    X = vec.fit_transform(corpus)
    Q = vec.transform([e["query"] for e in entries])
    q_sims = (Q @ X.T).toarray()

    rows, seen = [], set()
    for qi, e in enumerate(entries):
        ev_idx = [index_by_key[(e["source_file"], t)] for t in e["evidence_texts"] if (e["source_file"], t) in index_by_key]

        rank = -1
        if ev_idx:
            s = q_sims[qi]
            rank = int((s > max(s[i] for i in ev_idx)).sum()) + 1

        pad_sim, pad_book = 0.0, ""
        for i in ev_idx:                                        # padanan evidence di buku lain (paragraf vs paragraf)
            sim = (X[i] @ X.T).toarray()[0]
            sim[corpus_book == e["source_file"]] = -1
            j = int(sim.argmax())
            if sim[j] > pad_sim:
                pad_sim, pad_book = float(sim[j]), str(corpus_book[j])

        issues = list(dict.fromkeys(list(e.get("gen_issues") or []) + check_query(e["query"], e, set(seen))))
        seen.add(_norm(e["query"]))
        if pad_sim >= AMBIGUITY_SIM:
            issues.append(f"ambigu_lintas_buku (padanan di {pad_book[:40]}, sim {pad_sim:.2f})")
        if ev_idx and rank > 50:
            issues.append(f"evidence peringkat {rank} secara leksikal (sulit)")
        rows.append({
            "query_id": e["query_id"], "source_file": e["source_file"], "query_type": e["query_type"],
            "query": e["query"], "masalah": " | ".join(issues), "peringkat_evidence_tfidf": rank,
            "sim_padanan_buku_lain": round(pad_sim, 3), "buku_padanan": pad_book,
            "konteks": e.get("context", ""), "halaman": e.get("page"),
            "evidence": " ⏎ ".join(_compact(t)[:350] for t in e["evidence_texts"]),
            "keep (1/0)": "", "query_revisi": "",
        })
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    n_flag = int((df["masalah"] != "").sum())
    n_amb = int(df["masalah"].str.contains("ambigu_lintas_buku").sum())
    print(f"[querygen] Review: {len(df)} query, {n_flag} bermasalah ({n_amb} ambigu lintas buku) -> {out_csv}")
    print("[querygen] Buka di Excel: isi 'keep (1/0)' = 0 untuk menolak, atau tulis perbaikan di 'query_revisi'; "
          "lalu apply_review().")
    return df


def apply_review(csv_path: Path = REVIEW_PATH, template_path: Path = TEMPLATE_PATH) -> Dict[str, int]:
    """Terapkan hasil seleksi manual: query_revisi menggantikan query; keep=0 (tanpa revisi) mengosongkan query
    supaya bisa dibuat ulang lewat generate_queries()."""
    entries = _load(template_path)
    by_id = {e["query_id"]: e for e in entries}
    stats = {"direvisi": 0, "ditolak": 0, "diterima": 0}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            e = by_id.get(r["query_id"])
            if e is None:
                continue
            revised, keep = (r.get("query_revisi") or "").strip(), (r.get("keep (1/0)") or "").strip()
            if revised:
                e["query"], e["gen_status"], e["gen_issues"] = revised, "revisi_manual", []
                stats["direvisi"] += 1
            elif keep == "0":
                e["query"], e["gen_status"], e["gen_issues"] = "", "ditolak", []
                stats["ditolak"] += 1
            else:
                if e.get("gen_status") == "perlu_dicek" and keep == "1":
                    e["gen_status"], e["gen_issues"] = "diterima_manual", []
                stats["diterima"] += 1
    _save(template_path, entries)
    print(f"[querygen] Review diterapkan: {stats}. Query yang ditolak dikosongkan -> jalankan generate_queries() lagi.")
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Pembuat query ground truth (dibantu LLM)")
    ap.add_argument("perintah", choices=["generate", "export", "import", "audit", "apply"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()
    if a.perintah == "generate":
        if a.model:
            os.environ["QUERYGEN_MODEL"] = a.model
        generate_queries(default_backend(), overwrite=a.overwrite)
    elif a.perintah == "export":
        export_manual_prompts()
    elif a.perintah == "import":
        import_manual_responses()
    elif a.perintah == "audit":
        audit_queries()
    else:
        apply_review()
