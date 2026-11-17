"""
cleaning.py
===========
Gabungan dari `parser.py` + `cleaning.py` versi lama.

Tanggung jawab modul ini:
1. PARSING   -> menemukan file hasil ekstraksi (*_FINAL_PAGINATED.md) di dalam
                folder `dataset/`, membaca isinya, dan menebak metadata
                (mata_pelajaran, kelas) dari nama file/folder.
2. CLEANING  -> membersihkan noise hasil ekstraksi PDF->Markdown:
                - menstandarkan level heading Markdown (MarkdownHeaderCleaner)
                - membuang noise pada level teks per-chunk (ChunkContentCleaner),
                  dipakai nanti oleh chunking.py setelah proses chunking.

Modul ini TIDAK melakukan chunking ataupun ekstraksi PDF -> MD (sudah dianggap selesai).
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

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import config

# ──────────────────────────────────────────────────────────────────────────
# METADATA HEURISTICS (pengganti Halaman_materi_buku.txt config lama)
# ──────────────────────────────────────────────────────────────────────────

SUBJECT_KEYWORDS: Dict[str, str] = {
    "biologi": "Biologi",
    "fisika": "Fisika",
    "kimia": "Kimia",
    "dasar-kimia": "Kimia",
    "matematika": "Matematika",
    "bahasa indonesia": "Bahasa Indonesia",
    "b indonesia": "Bahasa Indonesia",
    "bahasa inggris": "Bahasa Inggris",
    "b inggris": "Bahasa Inggris",
    "inggris": "Bahasa Inggris",
    "geografi": "Geografi",
    "ekonomi": "Ekonomi",
    "sejarah": "Sejarah",
    "sosiologi": "Sosiologi",
    "informatika": "Informatika",
    "antropologi": "Antropologi",
    "ppkn": "PPKn",
    "pendidikan pancasila": "Pendidikan Pancasila",
    "seni budaya": "Seni Budaya",
    "senbud": "Seni Budaya",
    "prakarya": "Prakarya dan Kewirausahaan",
    "pjok": "PJOK",
    "islam": "Pendidikan Agama Islam",
    "katolik": "Pendidikan Agama Katolik",
    "kristen": "Pendidikan Agama Kristen",
    "hindu": "Pendidikan Agama Hindu",
    "buddha": "Pendidikan Agama Buddha",
    "khonghucu": "Pendidikan Agama Khonghucu",
    "ips": "IPS",
    "ipa": "IPA",
}

_ROMAN_KELAS = {"x": 10, "xi": 11, "xii": 12}


def normalize_subject(subject: Optional[str]) -> Optional[str]:
    if not subject:
        return subject
    key = subject.strip().lower()
    return SUBJECT_KEYWORDS.get(key, subject.strip().title())


def parse_metadata_from_filename(path: Path) -> Dict[str, Any]:
    """Menebak mata_pelajaran & kelas dari nama file + nama folder induk.

    Heuristik regex sederhana (menggantikan dependency ke file konfigurasi
    Halaman_materi_buku.txt pada kode lama) supaya pipeline ini tetap generik
    untuk dataset mapel apa pun yang ditaruh di folder `dataset/`.
    """
    haystack = f"{path.parent.name} {path.stem}".lower()
    haystack = re.sub(r"[_\-]+", " ", haystack)
    haystack = re.sub(r"\s+", " ", haystack).strip()

    kelas: Optional[int] = None
    m = re.search(r"\bkelas[\s_-]+(xii|xi|x|10|11|12)(?=[\s_-]|$)", haystack)
    if not m:
        m = re.search(r"\bkls[\s_-]+(xii|xi|x|10|11|12)(?=[\s_-]|$)", haystack)
    if m:
        token = m.group(1)
        kelas = int(token) if token.isdigit() else _ROMAN_KELAS.get(token)

    mata_pelajaran: Optional[str] = None
    for keyword, label in SUBJECT_KEYWORDS.items():
        if keyword in haystack:
            mata_pelajaran = label
            break

    return {
        "mata_pelajaran": normalize_subject(mata_pelajaran),
        "kelas": kelas,
    }


# ──────────────────────────────────────────────────────────────────────────
# MARKDOWN HEADER CLEANER
# (menstandarkan level heading BAB / huruf / angka / halaman)
# ──────────────────────────────────────────────────────────────────────────

class MarkdownHeaderCleaner:
    """Menstandarkan hierarki header Markdown hasil ekstraksi PDF."""

    HEADER_RE = re.compile(r"^\s*(?P<hashes>#{1,6})\s*(?P<title>[^\n\r]+?)\s*$")
    RE_CHAPTER = re.compile(r"^bab\s+\d+\b", re.IGNORECASE)
    RE_LETTER = re.compile(r"^[A-Z]\.\s*\S")
    RE_DIGIT = re.compile(r"^\d+\.\s*\S?")
    RE_LOWER = re.compile(r"^[a-z]\.\s*\S")
    RE_PAGE = re.compile(
        r"^(?:\[(?:HALAMAN|PAGE)[_\s-]*\d+\]"
        r"|📄\s*Halaman\s+\d+"
        r"|.*Halaman\s+\d+\s*$"
        r")",
        re.IGNORECASE,
    )
    RE_ALT = re.compile(r"^alternatif\s+penyelesaian\b", re.IGNORECASE)

    def __init__(self) -> None:
        self._last_struct_level = 0
        self._last_heading_level = 0
        self.header_count = 0
        self.changed_count = 0

    def _classify(self, title: str) -> str:
        t = title.strip()
        if self.RE_PAGE.match(t):
            return "PAGE"
        if self.RE_CHAPTER.match(t):
            return "CHAPTER"
        if self.RE_LETTER.match(t):
            return "LETTER"
        if self.RE_DIGIT.match(t):
            return "DIGIT"
        if self.RE_LOWER.match(t):
            return "LOWER"
        if self.RE_ALT.match(t):
            return "ALT"
        return "OTHER"

    def _target_level(self, kind: str) -> Tuple[int, bool, bool]:
        if kind == "CHAPTER":
            return 1, True, True
        if kind == "LETTER":
            return 2, True, True
        if kind == "DIGIT":
            return 3, True, True
        if kind == "LOWER":
            return 4, True, True
        if kind == "PAGE":
            return 5, False, False
        if kind == "ALT":
            base = self._last_heading_level or self._last_struct_level or 2
            level = min(max(base + 1, (self._last_struct_level or 2) + 1), 6)
            return level, False, True
        base_struct = self._last_struct_level or 2
        return min(base_struct + 1, 6), False, True

    def fix_markdown_headers(self, text: str) -> Tuple[str, int, int]:
        self._last_struct_level = 0
        self._last_heading_level = 0
        self.header_count = 0
        self.changed_count = 0
        out_lines: List[str] = []

        for line in text.splitlines(keepends=True):
            m = self.HEADER_RE.match(line)
            if not m:
                out_lines.append(line)
                continue

            self.header_count += 1
            title = m.group("title").rstrip()
            kind = self._classify(title)
            target, upd_struct, upd_heading = self._target_level(kind)

            new_line = (
                f"{'#' * target} {title}\n" if line.endswith("\n") else f"{'#' * target} {title}"
            )
            if new_line != line:
                self.changed_count += 1
            out_lines.append(new_line)

            if upd_struct:
                self._last_struct_level = target
            if upd_heading:
                self._last_heading_level = target

        return "".join(out_lines), self.header_count, self.changed_count


# ──────────────────────────────────────────────────────────────────────────
# CHUNK CONTENT CLEANER
# (dipakai chunking.py SETELAH teks dipecah jadi chunk)
# ──────────────────────────────────────────────────────────────────────────

class ChunkContentCleaner:
    """Membersihkan noise pada level teks chunk (gambar, tabel, url, glyph noise, dll)."""

    VISUAL_SEPARATOR_RE = re.compile(r"(?m)^\s*---+\s*$")
    BLOCKQUOTE_RE = re.compile(r"(?m)^>\s*")
    MARKDOWN_IMAGE_RE = re.compile(r"!\[.*?\]\(.*?\)")
    URL_RE = re.compile(
        r"(?:https?://\S+|www\.\S+|\b[\w.-]+\.(?:com|id|org|net|co|io|edu|gov)\S*)",
        re.IGNORECASE,
    )
    MARKDOWN_LINK_RE = re.compile(r"\[([^\]]*)\]\((?:https?://|www\.)[^)]*\)")
    HTML_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
    HORIZONTAL_RULE_LINE_RE = re.compile(r"(?m)^\s*-{3,}\s*$")
    MULTISPACE_RE = re.compile(r"[ \t]{2,}")
    MANY_NEWLINES_RE = re.compile(r"\n{3,}")

    COVER_ISBN_RE = re.compile(r"\bISBN\b", re.IGNORECASE)
    COVER_MINISTRY_RE = re.compile(r"Kementerian", re.IGNORECASE)

    GLYPH_CODE_RE = re.compile(r"(?:/g\d+)+")
    LONG_UNDERSCORE_RE = re.compile(r"_{5,}")
    LONG_DOT_RE = re.compile(r"\.{5,}")
    LONG_DASH_RE = re.compile(r"-{5,}")

    PAGE_ONLY_RE = re.compile(r"^\s*(?:halaman|page)?\s*\d+\s*$", re.IGNORECASE)

    FORM_FILLER_RATIO = 0.15
    MAX_FILLER_RATIO = 0.35
    MIN_COMPACT_LEN_FOR_FORM = 15
    MIN_GLYPH_COUNT = 20
    MAX_GLYPH_RATIO = 0.20
    MAX_GLYPH_COUNT = 30
    MIN_TOTAL_CHARS_FOR_SYMBOLS = 30
    MIN_MEANINGFUL_RATIO = 0.20
    MIN_ALNUM_COUNT = 20

    FORM_KEYWORDS = [
        "menurut saya", "saya akan", "nama :", "nama:", "kelas :", "kelas:",
        "student 1", "student 2", "answer:", "jawaban:", "pertanyaan:",
        "what is the communicative purpose",
    ]

    NON_SUBSTANTIVE_PATTERNS = [
        r"^ayo\s+.*", r"^mari\s+.*", r"^diskusikan\s+.*", r"^kerjakan\s+.*",
        r"^jawablah\s+.*", r"^isilah\s+.*",
    ]

    @classmethod
    def _normalize_unicode(cls, text: str) -> str:
        return unicodedata.normalize("NFKC", text)

    @classmethod
    def _remove_glyph_noise(cls, text: str) -> str:
        return cls.GLYPH_CODE_RE.sub(" ", text)

    @classmethod
    def _clean_filler_symbols(cls, text: str) -> str:
        text = cls.LONG_UNDERSCORE_RE.sub(" ", text)
        text = cls.LONG_DOT_RE.sub(" ", text)
        text = cls.LONG_DASH_RE.sub(" ", text)
        return text

    @classmethod
    def _is_mostly_form_or_blank(cls, text: str) -> bool:
        if not text or not text.strip():
            return True
        raw = text.strip()
        lower = raw.lower()
        total_chars = len(raw)
        filler_chars = raw.count("_") + raw.count(".") + raw.count("-")
        filler_ratio = filler_chars / max(total_chars, 1)
        has_form_keyword = any(k in lower for k in cls.FORM_KEYWORDS)
        if has_form_keyword and filler_ratio > cls.FORM_FILLER_RATIO:
            return True
        if filler_ratio > cls.MAX_FILLER_RATIO:
            return True
        without_fillers = cls._clean_filler_symbols(raw)
        compact = re.sub(r"[\s\-_.|:;]+", "", without_fillers)
        if len(compact) < cls.MIN_COMPACT_LEN_FOR_FORM and filler_ratio > cls.FORM_FILLER_RATIO:
            return True
        return False

    @classmethod
    def _is_glyph_noise_heavy(cls, text: str) -> bool:
        if not text or not text.strip():
            return True
        raw = text.strip()
        glyph_matches = cls.GLYPH_CODE_RE.findall(raw)
        if not glyph_matches:
            return False
        glyph_text = "".join(glyph_matches)
        glyph_ratio = len(glyph_text) / max(len(raw), 1)
        glyph_count = len(re.findall(r"/g\d+", raw))
        normal_words = re.findall(r"[A-Za-zÀ-ÿ]{3,}", raw)
        normal_word_count = len(normal_words)
        if glyph_count >= cls.MIN_GLYPH_COUNT and glyph_ratio > cls.MAX_GLYPH_RATIO:
            return True
        if glyph_count >= cls.MAX_GLYPH_COUNT and glyph_count > normal_word_count:
            return True
        return False

    @classmethod
    def _is_mostly_symbols(cls, text: str) -> bool:
        if not text or not text.strip():
            return True
        raw = text.strip()
        total = len(raw)
        letters_or_digits = sum(ch.isalnum() for ch in raw)
        meaningful_ratio = letters_or_digits / max(total, 1)
        return total > cls.MIN_TOTAL_CHARS_FOR_SYMBOLS and meaningful_ratio < cls.MIN_MEANINGFUL_RATIO

    @classmethod
    def _is_page_or_footer_noise(cls, text: str) -> bool:
        cleaned = text.strip()
        if cls.PAGE_ONLY_RE.match(cleaned):
            return True
        compact = re.sub(r"[\s\-_.|:;]+", "", cleaned)
        return bool(compact) and compact.isdigit()

    @classmethod
    def _is_non_substantive_instruction(cls, text: str) -> bool:
        cleaned = text.strip().lower()
        if len(cleaned.split()) > 20:
            return False
        return any(re.match(p, cleaned) for p in cls.NON_SUBSTANTIVE_PATTERNS)

    @classmethod
    def clean_text(cls, text: str) -> str:
        if not text:
            return ""
        cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
        cleaned = cls._normalize_unicode(cleaned)
        cleaned = cls.VISUAL_SEPARATOR_RE.sub("", cleaned)
        cleaned = cls.MARKDOWN_IMAGE_RE.sub("", cleaned)
        cleaned = cls.MARKDOWN_LINK_RE.sub(r"\1", cleaned)
        cleaned = cls.URL_RE.sub("", cleaned)
        cleaned = cls.HTML_BR_RE.sub("\n", cleaned)
        cleaned = cls.BLOCKQUOTE_RE.sub("", cleaned)
        cleaned = cls.HORIZONTAL_RULE_LINE_RE.sub("", cleaned)
        cleaned = cls._remove_glyph_noise(cleaned)
        cleaned = cls._clean_filler_symbols(cleaned)
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)

        lines = []
        for line in cleaned.split("\n"):
            line = line.strip()
            if not line:
                continue
            if cls._is_page_or_footer_noise(line):
                continue
            if cls._is_mostly_form_or_blank(line):
                continue
            line = cls.MULTISPACE_RE.sub(" ", line).strip()
            if line:
                lines.append(line)

        cleaned = "\n".join(lines)
        cleaned = cls.MANY_NEWLINES_RE.sub("\n\n", cleaned)
        cleaned = cleaned.strip(" \t\n-")
        return cleaned.strip()

    @classmethod
    def should_skip_chunk(cls, text: str) -> bool:
        if not text:
            return True
        if cls._is_mostly_form_or_blank(text):
            return True
        if cls._is_glyph_noise_heavy(text):
            return True
        cleaned = cls.clean_text(text)
        if not cleaned:
            return True
        if cls.COVER_ISBN_RE.search(cleaned) and cls.COVER_MINISTRY_RE.search(cleaned):
            return True
        compact = re.sub(r"[\s\-_.|:;]+", "", cleaned)
        if not compact:
            return True
        if cls._is_mostly_symbols(cleaned):
            return True
        if cls._is_non_substantive_instruction(cleaned):
            return True
        alnum_count = sum(ch.isalnum() for ch in cleaned)
        return alnum_count < cls.MIN_ALNUM_COUNT


# ──────────────────────────────────────────────────────────────────────────
# DOCUMENT LOADER (parsing)
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class CleanedDocument:
    source_file: str
    text: str
    mata_pelajaran: Optional[str]
    kelas: Optional[int]
    path: str


def _source_name(path: Path) -> str:
    return path.stem.replace("_FINAL_PAGINATED", "")


def is_teacher_book(name: str) -> bool:
    """True kalau nama file menandakan Buku Guru (token 'BG' berdiri sendiri / 'panduan guru')."""
    flat = re.sub(r"[_\-\s]+", " ", name)
    return bool(re.search(r"(?<![A-Za-z])BG(?![A-Za-z])", flat)) or "panduan guru" in flat.lower()


def suggest_book_list(dataset_dir: Path = config.DATASET_DIR, pattern: str = config.FILE_PATTERN) -> List[str]:
    """Aturan default pemilihan buku: kelas == config.DATASET_KELAS dan bukan buku guru."""
    names = []
    for f in sorted(dataset_dir.glob(pattern)):
        name = _source_name(f)
        if parse_metadata_from_filename(f)["kelas"] == config.DATASET_KELAS and not is_teacher_book(name):
            names.append(name)
    return names


def load_book_list(dataset_dir: Path = config.DATASET_DIR, pattern: str = config.FILE_PATTERN) -> List[str]:
    """Baca config.BOOKS_FILE. Kalau belum ada, dibuat dari suggest_book_list() lalu dipakai."""
    path = config.BOOKS_FILE
    if not path.exists():
        names = suggest_book_list(dataset_dir, pattern)
        header = (
            "# Daftar buku (source_file) yang dipakai sebagai knowledge base, 1 nama per baris.\n"
            "# Dibuat otomatis (kelas 10 & bukan buku guru). EDIT file ini sesuai buku yang ingin dipakai;\n"
            "# baris berawalan # diabaikan.\n"
        )
        path.write_text(header + "\n".join(names) + "\n", encoding="utf-8")
        print(f"[cleaning] {path.name} belum ada -> dibuat otomatis dengan {len(names)} buku. Periksa & edit.")
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")]


def discover_documents(
    dataset_dir: Path = config.DATASET_DIR,
    pattern: str = config.FILE_PATTERN,
    books: Optional[List[str]] = None,
) -> List[Path]:
    """File markdown yang dipakai. `books=None` -> pakai daftar di config.BOOKS_FILE."""
    files = sorted(dataset_dir.glob(pattern))
    if books is None:
        books = load_book_list(dataset_dir, pattern)
    wanted = set(books)
    selected = [f for f in files if _source_name(f) in wanted]

    missing = sorted(wanted - {_source_name(f) for f in selected})
    if missing:
        print(f"[cleaning] ⚠ {len(missing)} buku di {config.BOOKS_FILE.name} tidak ditemukan di dataset: {missing}")
    if config.EXPECTED_N_BOOKS is not None and len(selected) != config.EXPECTED_N_BOOKS:
        print(
            f"[cleaning] ⚠⚠ Jumlah buku terpakai = {len(selected)}, config.EXPECTED_N_BOOKS = {config.EXPECTED_N_BOOKS}. "
            f"Sesuaikan {config.BOOKS_FILE.name} atau config."
        )
    return selected


# Artefak ekstraksi PDF: ligatur "fi", "fl", "ffi" dst. terbaca sebagai karakter CJK (mis. "昀椀sik" = "fisik").
# Ditemukan di 6 dari 26 buku yang diperiksa (~400 kemunculan); tanpa perbaikan, kata tsb tidak cocok dgn query biasa.
_LIGATURE_ARTIFACTS = [("昀케", "ffi"), ("昀椀", "fi"), ("昀氀", "fl"), ("昀昀", "ff"), ("昀", "f")]


def fix_extraction_artifacts(text: str) -> str:
    for bad, good in _LIGATURE_ARTIFACTS:
        text = text.replace(bad, good)
    return text


def load_and_clean_document(md_path: Path) -> CleanedDocument:
    raw_text = fix_extraction_artifacts(md_path.read_text(encoding="utf-8", errors="ignore"))
    cleaner = MarkdownHeaderCleaner()
    cleaned_text, n_headers, n_changed = cleaner.fix_markdown_headers(raw_text)
    meta = parse_metadata_from_filename(md_path)
    return CleanedDocument(
        source_file=_source_name(md_path),
        text=cleaned_text,
        mata_pelajaran=meta["mata_pelajaran"],
        kelas=meta["kelas"],
        path=str(md_path),
    )


def load_dataset(
    dataset_dir: Path = config.DATASET_DIR,
    pattern: str = config.FILE_PATTERN,
    verbose: bool = True,
    books: Optional[List[str]] = None,
) -> Iterator[CleanedDocument]:
    """Generator dokumen yang sudah diparse + header-nya distandarkan.

    Cleaning noise per-chunk (ChunkContentCleaner) SENGAJA belum dilakukan di sini
    karena itu baru relevan setelah teks dipecah jadi chunk (lihat chunking.py).
    """
    files = discover_documents(dataset_dir, pattern, books=books)
    if verbose:
        print(f"[cleaning] {len(files)} dokumen terpilih (daftar: {config.BOOKS_FILE.name}) dari '{dataset_dir}'")

    for f in files:
        try:
            doc = load_and_clean_document(f)
            if verbose:
                print(
                    f"  ✅ {doc.source_file} | mapel={doc.mata_pelajaran or '-'} "
                    f"| kelas={doc.kelas or '-'} | {len(doc.text)} chars"
                )
            yield doc
        except Exception as e:
            if verbose:
                print(f"  ❌ Gagal memuat {f.name}: {e}")


if __name__ == "__main__":
    docs = list(load_dataset())
    print(f"\nTotal dokumen berhasil dibaca & dibersihkan: {len(docs)}")
