# AITF RAG — Chunking x Retrieval Experiment Pipeline

Pipeline penelitian untuk membandingkan **3 strategi chunking** x **6 metode retrieval**
(18 kombinasi total), dibangun berdasarkan kode AITF sebelumnya.

## Struktur Kode

```
config.py            konfigurasi terpusat (path, model, parameter chunking/retrieval/eval)
main.ipynb            notebook full pipeline (jalankan semua tahap di bawah secara berurutan)
requirements.txt
.env.example          contoh isi .env (2 cluster Qdrant: QDRANT_URL_1/_2, QDRANT_API_KEY_1/_2; ANTHROPIC_API_KEY)
Skrispii_api_key.txt   API key Qdrant Cloud kamu (dibaca otomatis oleh config.py sbg fallback)

src/
  cleaning.py          parsing file hasil ekstraksi + pembersihan noise (gabungan parser.py + cleaning.py lama)
  chunking.py           3 strategi chunking: semantic, hierarchical, hybrid
  ingestion.py           embedding (dense BGE-M3 + sparse SPLADE) + upsert ke Qdrant (3 collection, routing per cluster)
  retrieval.py           6 metode retrieval: sparse, dense, hybrid, sparse_reranker, dense_reranker, hybrid_reranker
  alignment.py           memetakan chunk / kutipan ground truth ke posisi karakter di dokumen
  groundtruth.py         pilih evidence per slot, span ground truth, lembar validasi guru, Cohen's Kappa
  querygen.py            generate query dengan LLM, cek mutu otomatis, audit & seleksi manual
  evaluation.py          HitRate@5, Precision@5, Recall@5, MRR, nDCG@5 untuk 18 kombinasi (hasil per query)
  significance.py        Friedman, Nemenyi, Wilcoxon (koreksi Holm)
  diagnostics.py         laporan chunking (hybrid vs hierarchical) & pemotongan 512 token
  visualization.py       heatmap & bar chart perbandingan hasil evaluasi

dataset_books.txt      daftar buku yang dipakai (1 nama per baris)
ground_truth/          queries_template.json, queries.json (query + span), lembar guru, laporan Kappa  (TIDAK di-ignore git)
tests/                 test dengan model/LLM palsu: test_pipeline_e2e.py, test_querygen.py

dataset/               taruh folder hasil ekstraksi di sini (lihat dataset/README.md)
result/                SEMUA output pipeline (chunks, qdrant db, hasil evaluasi, plots)
```

Modul di `src/` otomatis menambahkan root project (tempat `config.py`) ke `sys.path` saat
di-import (lihat blok "path bootstrap" di awal tiap file), jadi `import config` &
import antar-modul (mis. `from cleaning import ...`) tetap jalan meski dijalankan dari
`main.ipynb` di root, ataupun dieksekusi langsung sebagai skrip (`python src/chunking.py`).

## Cara Pakai

1. `pip install -r requirements.txt`
2. Taruh folder hasil ekstraksi (`*_FINAL_PAGINATED.md`) ke dalam `dataset/`
3. (Opsional, kalau mau pakai Qdrant Cloud, bukan mode lokal) salin `.env.example` jadi `.env` dan isi:
   `QDRANT_URL_1` + `QDRANT_API_KEY_1` untuk cluster 1 (koleksi `hierarchical` dan `hybrid`), serta
   `QDRANT_URL_2` + `QDRANT_API_KEY_2` untuk cluster 2 (koleksi `semantic`). Pemetaan strategi -> cluster ada di
   `config.QDRANT_CLUSTER_OF`. Jalankan `ingestion.check_qdrant_connections()` untuk mengecek koneksi tiap strategi
   (tidak mencetak API key).
4. Cek `dataset_books.txt` (daftar buku yang dipakai)
5. Buka & jalankan `main.ipynb` dari atas ke bawah
6. (Opsional) `python tests/test_pipeline_e2e.py`, `test_querygen.py`, `test_qdrant_routing.py` untuk memastikan logika pipeline jalan di komputermu; semuanya memakai model/LLM/Qdrant palsu di salinan sementara, jadi tidak menyentuh dataset, result, maupun .env asli

## Catatan Desain Penting

- **Sparse retrieval pakai SPLADE** (`naver/splade-cocondenser-ensembledistil`), BM25 sudah dihapus sesuai permintaan.
- **Dense retrieval pakai BGE-M3** (`BAAI/bge-m3`), dipakai juga sebagai embedder untuk breakpoint semantic chunking supaya representasi semantic konsisten di seluruh pipeline.
- **Reranker** pakai CrossEncoder `BAAI/bge-reranker-base`.
- **Ingestion memakai konfigurasi identik** (model, ukuran vector, named-vector) untuk ketiga collection (`semantic`, `hierarchical`, `hybrid`) — yang membedakan hanya isi chunk-nya, supaya perbandingan retrieval adil.
- **Vector DB**: default Qdrant lokal (`result/qdrant_db/`, tanpa server). Dengan `.env` dua cluster, `get_qdrant_client(<collection>)` memilih cluster per koleksi dan menyimpan client-nya (hierarchical + hybrid berbagi client cluster 1, semantic memakai cluster 2). Kalau salah satu `QDRANT_URL_<n>` kosong padahal strateginya dipakai, pipeline berhenti dengan pesan yang jelas, tidak diam-diam jatuh ke mode lokal. Mode satu cluster lama (`QDRANT_URL` + `QDRANT_API_KEY`) tetap didukung.
- **Evaluasi** memakai satu set query (7 per buku) dengan ground truth berupa *span* di dokumen sumber, dipakai sama untuk semua 18 konfigurasi (lihat bagian "Alur Ground Truth & Evaluasi"). Pseudo-labeling self-retrieval yang lama sudah dihapus.
- **Retrieval depth 20, evaluasi Top-5** (`config.RETRIEVE_K_DEFAULT`, `TOP_K_DEFAULT`). Hybrid mengambil 20 dari dense + 20 dari sparse, fusi RRF (k=60) dipotong 20; reranker menyusun ulang ke-20 kandidat, lalu 5 teratas dinilai.
- **ID chunk deterministik** (uuid5 dari collection + file + indeks chunk), jadi ingestion ulang tidak mengubah ID.
- **Buku yang dipakai** ditentukan `dataset_books.txt`. Jumlah buku ikut daftar itu (set `config.EXPECTED_N_BOOKS` kalau ingin dipaksa ke angka tertentu).
- Proses **ekstraksi PDF → Markdown tidak termasuk** dalam pipeline ini (dianggap sudah selesai / ada di folder `dataset/`).

## Alur Ground Truth & Evaluasi

1. `groundtruth.export_query_template()` -> `ground_truth/queries_template.json`: 7 slot per buku (fakta 2, definisi 2, hubungan 1, bagian tertentu 1, konteks luas 1), masing-masing berisi paragraf evidence + judul bab/subbab + halaman. Ketujuh slot satu buku disebar ke zona berbeda di buku.
2. `querygen.generate_queries(querygen.AnthropicBackend())` mengisi field `query` (butuh `ANTHROPIC_API_KEY` di `.env`). Alternatif: `CallableBackend(fn)` untuk LLM lain, atau mode manual (`export_manual_prompts()` -> tempel ke chat LLM -> `import_manual_responses()`).
3. `querygen.audit_queries()` -> `ground_truth/query_review.csv`. Periksa kolom `masalah`, isi `keep (1/0)` / `query_revisi`, lalu `querygen.apply_review()`; query yang ditolak dibuat ulang dengan `generate_queries()`.
4. `groundtruth.build_queries()` -> `ground_truth/queries.json`: kutipan dipetakan ke span karakter, komposisi divalidasi.
5. `groundtruth.export_teacher_sheet()` -> `teacher_sheet.csv` (buta, ~25% query + distraktor). Setelah guru mengisi `teacher_label` (1/0): `groundtruth.compute_kappa()`; item yang tidak sesuai ada di `kappa_disagreements.csv`.
6. `evaluation.run_full_evaluation()` -> `result/per_query_results.csv` (1 baris per query x konfigurasi) dan `result/evaluation_results.csv` (rata-rata).
7. `significance.run_significance()` -> `result/evaluation/significance/` (Friedman, Nemenyi, Wilcoxon + Holm).

**Cara kerja pembuat query.** Evidence dipilih dulu secara otomatis (paragraf penjelasan materi; deskripsi gambar hasil VLM, soal/latihan, daftar, front/back matter, dan paragraf terlalu pendek/panjang dibuang), lalu LLM menulis satu pertanyaan per slot dari paragraf itu. Konsekuensinya jawaban pasti ada di evidence, sehingga span ground truth otomatis diketahui. Tiap query dicek: 6-40 kata, berakhir `?`, tidak merujuk "paragraf/teks di atas", tidak menyalin >= 7 kata berurutan dari paragraf, nyambung ke isi paragraf, tidak kembar, dan untuk tipe `bagian_tertentu` menyebut topik bagian. Prompt dan definisi tipe ada di `querygen.py` (`SYSTEM_PROMPT`, `TYPE_GUIDE`) dan bisa disesuaikan dengan definisi di skripsi.

**Asumsi yang perlu kamu cek.** (1) Query ditulis dalam Bahasa Indonesia, termasuk untuk buku Bahasa Inggris. (2) Pencarian dilakukan di seluruh korpus (tidak difilter per buku), jadi evidence yang punya padanan hampir kembar di buku lain ditandai `ambigu_lintas_buku` di file review (pada korpus uji yang kuperiksa ~3% slot, terutama pasangan semester 1/2 dan IPS vs Sejarah). (3) Pembuatan query dibantu AI tetapi seleksi akhirnya manual.

**Definisi relevansi.** Chunk relevan bila irisan karakternya dengan span ground truth >= `RELEVANCE_MIN_OVERLAP` (0.5) x min(panjang chunk, panjang span). Recall@5 = chunk relevan di Top-5 / semua chunk relevan di koleksi itu untuk query tsb. Query yang tidak punya chunk relevan di suatu koleksi tetap dihitung (skor 0) dan ditandai `n_relevant = 0`, supaya himpunan query identik di semua konfigurasi.

## Penilaian Relevansi: Manusia vs LLM Judge

`src/llm_judge.py` menilai lembar yang sama (`teacher_sheet.csv`) dengan LLM, lalu membandingkannya dengan dua penilai manusia (dosen dan mahasiswa). Langkah-langkahnya ada di `main.ipynb` (bagian "Penilaian relevansi: manusia vs LLM judge"). Test: `python tests/test_llm_judge.py` (LLM palsu, tanpa API key).

## Hal yang perlu diputuskan sebelum menjalankan eksperimen

- **Batas 512 token**: SPLADE dan reranker memotong input di 512 token, sedangkan `MAX_TOKENS` = 1000 (hitungan tiktoken). Jalankan `diagnostics.truncation_report()` setelah chunking; kalau banyak chunk terpotong, turunkan `config.MAX_TOKENS` lalu ulangi chunking, atau tulis sebagai keterbatasan.
- **Hybrid vs hierarchical**: kalau `diagnostics.chunking_report()` menunjukkan hybrid hampir identik dengan hierarchical, turunkan `config.HYBRID_SEMANTIC_MIN_TOKENS` (atau `MAX_TOKENS`) supaya pemecahan semantic benar-benar aktif.

## Definisi 3 Strategi Chunking

| Strategi | Cara kerja |
|---|---|
| `semantic` | Memecah dokumen jadi kalimat, lalu mengelompokkan kalimat berdasarkan titik potong (breakpoint) *cosine distance* antar embedding kalimat berurutan (percentile-based semantic chunking). Tidak memperhatikan struktur heading. |
| `hierarchical` | Memecah dokumen mengikuti struktur heading Markdown (BAB / sub-bab / halaman), mempertahankan metadata `chapter`/`section`/`subsection`/`page`. |
| `hybrid` | Memecah dulu berdasarkan struktur heading (seperti `hierarchical`), lalu setiap segmen yang masih terlalu panjang (> `MAX_TOKENS`) dipecah lagi secara semantic (seperti `semantic`), bukan dipotong buta berdasar jumlah token. |

Ketiga strategi memakai pembersihan chunk & token-stabilization (split chunk kepanjangan, gabung chunk kependekan) yang sama, supaya perbandingan di tahap retrieval adil.

## Definisi 6 Metode Retrieval

| Metode | Cara kerja |
|---|---|
| `sparse` | SPLADE saja |
| `dense` | BGE-M3 saja |
| `hybrid` | dense + sparse difusi dengan Reciprocal Rank Fusion (RRF) |
| `sparse_reranker` | `sparse` → di-rerank ulang dengan CrossEncoder |
| `dense_reranker` | `dense` → di-rerank ulang dengan CrossEncoder |
| `hybrid_reranker` | `hybrid` → di-rerank ulang dengan CrossEncoder |
