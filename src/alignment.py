"""
alignment.py
============
Memetakan sebuah potongan teks (chunk hasil chunking, atau kutipan *evidence* ground truth)
ke posisi karakter [char_start, char_end) di teks dokumen yang sudah dibersihkan (`doc.text`).

Kenapa perlu: ground truth di skripsi ditentukan pada level *span* di dokumen sumber, bukan
level chunk, dan chunk dianggap relevan kalau irisannya dengan span cukup besar. Itu hanya
bisa dihitung kalau setiap chunk tahu posisinya di dokumen.

Cara kerja: teks dibandingkan pada level kata yang dinormalisasi (NFKC, lowercase, hanya
huruf/angka), jadi tahan terhadap perbedaan spasi/baris baru, tanda markdown, dan
pembersihan karakter noise per-chunk. Awal dan akhir chunk dicari lewat "jangkar" 5 kata;
chunk hasil penggabungan (header di tengah dibuang) tetap terpetakan lewat jangkar awal+akhir.

Koordinat karakter selalu relatif terhadap `doc.text` hasil `cleaning.load_dataset()`
(deterministik untuk dataset + daftar buku yang sama).
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

_WORD_RE = re.compile(r"\S+")
_STRIP_RE = re.compile(r"[\W_]+")

Span = Tuple[int, int]


def normalize_word(w: str) -> str:
    return _STRIP_RE.sub("", unicodedata.normalize("NFKC", w).lower())


def normalize_words(text: str) -> List[str]:
    out = []
    for m in _WORD_RE.finditer(text or ""):
        n = normalize_word(m.group())
        if n:
            out.append(n)
    return out


class DocIndex:
    """Indeks k-gram kata untuk satu dokumen, supaya pencarian posisi cepat."""

    def __init__(self, text: str, k: int = 5):
        self.text = text
        self.k = k
        self.words: List[str] = []
        self.starts: List[int] = []
        self.ends: List[int] = []
        for m in _WORD_RE.finditer(text):
            n = normalize_word(m.group())
            if n:
                self.words.append(n)
                self.starts.append(m.start())
                self.ends.append(m.end())
        self._index: Dict[Tuple[str, ...], List[int]] = defaultdict(list)
        for i in range(len(self.words) - k + 1):
            self._index[tuple(self.words[i : i + k])].append(i)

    # ── pencarian n-gram ────────────────────────────────────────────────
    def _find_all(self, gram: Tuple[str, ...], lo: int, hi: Optional[int] = None, limit: int = 10) -> List[int]:
        hi = len(self.words) if hi is None else hi
        if len(gram) == self.k:
            pos = self._index.get(gram, [])
            out = []
            for p in pos[bisect_left(pos, lo) :]:
                if p > hi:
                    break
                out.append(p)
                if len(out) >= limit:
                    break
            return out
        n = len(gram)
        out = []
        for i in range(lo, min(hi, len(self.words) - n) + 1):
            if tuple(self.words[i : i + n]) == gram:
                out.append(i)
                if len(out) >= limit:
                    break
        return out

    def _score(self, cw: Sequence[str], s: int, e: int) -> float:
        """Kemiripan kata chunk vs rentang dokumen [s, e]: irisan / max(panjang keduanya).
        (Penalti kalau rentang kelebihan kata; < 1.0 selalu berarti BUKAN kecocokan persis.)"""
        span_words = self.words[s : e + 1]
        if not cw or not span_words:
            return 0.0
        common = sum((Counter(cw) & Counter(span_words)).values())
        return min(common / max(len(cw), len(span_words)), 0.999)

    # ── API utama ───────────────────────────────────────────────────────
    def locate_words(self, cw: List[str], lo: int = 0) -> Optional[Tuple[int, int, float]]:
        """Cari rentang kata [s, e] untuk urutan kata ternormalisasi `cw`, dimulai dari indeks `lo`.
        Return (s, e, skor) di mana skor = fraksi kata chunk yang ada di rentang tsb, atau None."""
        n = len(cw)
        if n == 0:
            return None
        k = min(self.k, n)
        best: Optional[Tuple[int, int, float]] = None

        for shift in (0, k, 2 * k):                      # jangkar awal; geser kalau kata awal berubah
            if shift + k > n:
                break
            for p in self._find_all(tuple(cw[shift : shift + k]), lo + 0):
                s = p - shift
                if s < 0:
                    continue
                if self.words[s : s + n] == list(cw):    # cocok persis
                    return s, s + n - 1, 1.0
                e = self._find_end(cw, s, n, k)
                if e is None:
                    continue
                sc = self._score(cw, s, e)
                if best is None or sc > best[2]:
                    best = (s, e, sc)
                if sc >= 0.9:
                    return best
            if best is not None and best[2] >= 0.6:
                break
        return best if best is not None and best[2] >= 0.6 else None

    def _find_end(self, cw: Sequence[str], s: int, n: int, k: int) -> Optional[int]:
        for shift in (0, k, 2 * k):                      # jangkar akhir; geser kalau kata akhir berubah
            if shift + k > n:
                break
            gram = tuple(cw[n - shift - k : n - shift])
            expected = s + n - shift - k
            cands = self._find_all(gram, s, hi=s + 2 * n + 200, limit=50)
            if cands:
                p = min(cands, key=lambda x: abs(x - expected))
                return p + k - 1 + shift
        return None

    def to_chars(self, s: int, e: int) -> Span:
        e = min(e, len(self.words) - 1)
        return self.starts[s], self.ends[e]

    def locate_text(self, text: str, lo: int = 0) -> Optional[Tuple[int, int, float]]:
        """Seperti locate_words tapi menerima teks mentah; return (char_start, char_end, skor)."""
        r = self.locate_words(normalize_words(text), lo)
        if r is None:
            return None
        s, e, sc = r
        cs, ce = self.to_chars(s, e)
        return cs, ce, sc


def align_chunk_texts(doc_text: str, texts: Sequence[str], index: Optional[DocIndex] = None):
    """Petakan daftar chunk (urut seperti di dokumen) ke posisi karakter.

    Return (spans, stats). spans[i] = (char_start, char_end) atau None bila gagal dipetakan.
    """
    index = index or DocIndex(doc_text)
    spans: List[Optional[Span]] = []
    lo = 0
    exact = 0
    scores = []
    for t in texts:
        cw = normalize_words(t)
        r = index.locate_words(cw, lo)
        if r is None:
            spans.append(None)
            continue
        s, e, sc = r
        spans.append(index.to_chars(s, e))
        scores.append(sc)
        exact += sc >= 0.999
        lo = max(lo, s + 1)       # chunk berikutnya mulai SETELAH awal chunk ini (overlap boleh, posisi awal sama tidak)
    stats = {
        "n_chunks": len(texts),
        "n_aligned": sum(sp is not None for sp in spans),
        "n_exact": int(exact),
        "mean_score": float(sum(scores) / len(scores)) if scores else 0.0,
    }
    stats["rate"] = stats["n_aligned"] / stats["n_chunks"] if stats["n_chunks"] else 1.0
    return spans, stats


def overlap_chars(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))
