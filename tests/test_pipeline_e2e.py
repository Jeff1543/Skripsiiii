"""Test end-to-end pipeline dengan model PALSU (tanpa unduh model HF) di atas dataset sintetis.

Dijalankan di SALINAN SEMENTARA project (dataset/, result/, ground_truth/ asli tidak tersentuh):
    python tests/test_pipeline_e2e.py
Butuh: qdrant-client, tiktoken, scikit-learn, scikit-posthocs (hanya untuk pembanding), tqdm.
"""
import sys, os, json, random, re, shutil, tempfile
from pathlib import Path
_SRC_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(tempfile.mkdtemp(prefix="pipeline_test_")) / "p"
shutil.copytree(_SRC_ROOT, ROOT, ignore=shutil.ignore_patterns(
    "dataset", "result", "ground_truth", ".env", "*.ipynb", "__pycache__", "dataset_books.txt", "*_api_key.txt"))
(ROOT / "dataset").mkdir(exist_ok=True)
print("[test] bekerja di salinan sementara:", ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
import fakes
import numpy as np, pandas as pd

import config

# ───────────── dataset sintetis
rng = random.Random(7)
FILLER = ("siswa dapat memahami konsep ini melalui pengamatan dan diskusi kelompok di dalam kelas "
          "sehingga hasil belajar meningkat secara bertahap dan berkelanjutan").split()
def sentence(kw=None):
    ws = rng.sample(FILLER, 9)
    if kw: ws.insert(rng.randrange(len(ws)), kw)
    return " ".join(ws).capitalize() + "."
def paragraph(kws, n=7):
    sents = [sentence() for _ in range(n)]
    for kw in kws: sents[rng.randrange(n)] = sentence(kw)
    sents[0] = f"{kws[0].capitalize()} adalah konsep penting yang dipelajari siswa pada bab ini dan dibahas dengan contoh."
    return " ".join(sents)

def make_book(name, folder_title, n_chap=3, long_segment=False):
    d = ROOT / "dataset" / f"output_multimodal_{folder_title}"; d.mkdir(parents=True, exist_ok=True)
    lines, page, kwid = [], 1, 0
    for c in range(1, n_chap + 1):
        lines += [f"# BAB {c} Topik {c}", ""]
        for sec in "AB":
            lines += [f"## {sec}. Bagian {sec}", ""]
            for sub in (1, 2):
                lines += [f"### {sub}. Subbagian {sub}", ""]
                for _ in range(3):
                    kwid += 1
                    lines += [f"# 📄 Halaman {page}", ""]; page += 1
                    kws = [f"kw{abs(hash(name)) % 997}x{kwid}a", f"kw{abs(hash(name)) % 997}x{kwid}b"]
                    lines += [paragraph(kws), ""]
                if long_segment and c == 1 and sec == "A" and sub == 1:
                    kwid += 1
                    kws = [f"kwlong{kwid}a", f"kwlong{kwid}b"]
                    lines += [" ".join(paragraph(kws, 12) for _ in range(14)), ""]
    (d / f"{folder_title}_FINAL_PAGINATED.md").write_text("\n".join(lines), encoding="utf-8")

for t in ("Kelas X Matematika BS press", "Kelas X Sejarah BS press", "Kelas X Seni Budaya BS Sem 1 press"):
    make_book(t, t, long_segment=(t.endswith("Sejarah BS press")))
make_book("g", "Kelas X Matematika BG press")      # buku guru -> harus dikeluarkan
make_book("h", "Kelas XI Fisika BS press")          # kelas 11 -> harus dikeluarkan

# ───────────── 1. daftar buku
import cleaning
if config.BOOKS_FILE.exists(): config.BOOKS_FILE.unlink()
docs = list(cleaning.load_dataset(verbose=False))
names = sorted(d.source_file for d in docs)
print("buku terpilih:", names)
assert names == sorted(["Kelas X Matematika BS press", "Kelas X Sejarah BS press", "Kelas X Seni Budaya BS Sem 1 press"]), names
assert cleaning.is_teacher_book("Kelas X Matematika BG press") and not cleaning.is_teacher_book("Kelas 10 Islam BS press")
assert cleaning.is_teacher_book("Prakarya-Kerajinan-BG-KLS-X")

# ───────────── 2. chunking (embedder palsu)
import chunking
chunking._embedder = fakes.FakeDense()
config.HYBRID_SEMANTIC_MIN_TOKENS = config.MAX_TOKENS
res = {}
for st in config.CHUNKING_STRATEGIES:
    res[st] = chunking.run_chunking(st, verbose=False)
    a = res[st]["stats"]["alignment"]
    print(st, res[st]["total_chunks"], "alignment", a)
    assert a["rate"] >= 0.98, (st, a)
print("hybrid stats:", res["hybrid"]["stats"]["hybrid"])
assert res["hybrid"]["stats"]["hybrid"]["semantic_splits"] >= 1       # segmen panjang dipecah semantic

# posisi benar? teks dokumen pada [char_start:char_end] harus memuat kata awal & akhir chunk
docmap = {d.source_file: d.text for d in cleaning.load_dataset(verbose=False)}
bad = 0
for st in config.CHUNKING_STRATEGIES:
    for fp in (config.CHUNKS_DIR / st).glob("*.jsonl"):
        for line in fp.read_text(encoding="utf-8").splitlines():
            o = json.loads(line); m = o["metadata"]
            if m["char_start"] is None: continue
            seg = docmap[m["source_file"]][m["char_start"]:m["char_end"]]
            w = re.findall(r"\w+", o["page_content"])
            if not (w[0].lower() in seg.lower() and w[-1].lower() in seg.lower()): bad += 1
assert bad == 0, bad

import diagnostics
rep = diagnostics.chunking_report()

# ───────────── 3. ground truth
import groundtruth
if groundtruth.TEMPLATE_PATH.exists(): groundtruth.TEMPLATE_PATH.unlink()
groundtruth.export_query_template()
tpl = json.loads(groundtruth.TEMPLATE_PATH.read_text(encoding="utf-8"))
assert len(tpl) == 21 and all(e["evidence_texts"] for e in tpl), [e["query_id"] for e in tpl if not e["evidence_texts"]]
assert [len(e["evidence_texts"]) for e in tpl[:7]] == [1, 1, 1, 1, 2, 1, 3]
for e in tpl:
    kws = re.findall(r"\bkw\w+?x?\d+[ab]?\b|\bkwlong\d+[ab]\b", " ".join(e["evidence_texts"]))
    e["query"] = "Jelaskan " + " dan ".join(dict.fromkeys(kws[:2])) + f" ({e['query_id']})"
groundtruth.TEMPLATE_PATH.write_text(json.dumps(tpl, ensure_ascii=False, indent=2), encoding="utf-8")
report = groundtruth.build_queries()
assert report["ok"], report["issues"]
queries = groundtruth.load_queries()
assert len(queries) == 21

# validasi mendeteksi masalah
broken = json.loads(json.dumps(queries)); broken.pop()
assert not groundtruth.validate_queries(broken)["ok"]

# ───────────── 4. ingestion + retrieval dengan Qdrant lokal
from qdrant_client import QdrantClient
shutil.rmtree(config.QDRANT_LOCAL_PATH, ignore_errors=True)
client = QdrantClient(path=str(config.QDRANT_LOCAL_PATH))
import ingestion, retrieval
dense, splade, rer = fakes.FakeDense(), fakes.FakeSplade(), fakes.FakeReranker()
for mod in (ingestion, retrieval):
    mod.get_qdrant_client = lambda *a, **k: client
    mod.get_dense_model = lambda: dense
    mod.get_splade_model = lambda: splade
retrieval.get_reranker = lambda: rer

counts = ingestion.ingest_all()
print("ingested:", counts)
ids1 = sorted(str(p.id) for p in client.scroll(config.COLLECTIONS["hybrid"], limit=10000)[0])
ingestion.ingest_strategy("hybrid", recreate=True, client=client)
ids2 = sorted(str(p.id) for p in client.scroll(config.COLLECTIONS["hybrid"], limit=10000)[0])
assert ids1 == ids2, "ID chunk harus deterministik"

# depth 20 / top-5
r = retrieval.retrieve(config.COLLECTIONS["hybrid"], queries[0]["query"], "hybrid_reranker", client=client)
assert len(r) == 5
calls = []
orig = retrieval.hybrid_search
retrieval.hybrid_search = lambda c, q, top_k, client=None: (calls.append(top_k) or orig(c, q, top_k=top_k, client=client))
retrieval.retrieve(config.COLLECTIONS["hybrid"], queries[0]["query"], "hybrid", client=client)
assert calls == [20], calls
retrieval.hybrid_search = orig

# ───────────── 5. evaluasi
import evaluation
cov = evaluation.relevance_coverage(queries); print(cov.to_string(index=False))
agg = evaluation.run_full_evaluation(queries=queries, client=client)
print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
pq = evaluation.load_per_query()
assert len(pq) == 21 * 18 and pq.groupby(["chunking", "retrieval"]).size().eq(21).all()
assert set(pq.columns) >= {"hit@5", "precision@5", "recall@5", "mrr", "ndcg@5", "retrieved"}
d = agg[agg.retrieval.isin(["sparse", "hybrid_reranker"])]
assert (d["hit@5"] > 0.7).all(), d       # query berisi kata kunci unik -> metode lexical harus menemukan (dense palsu lemah, sengaja tidak dites)
assert (agg["n_no_relevant"] == 0).all()

# metrik: uji tangan
rel = {("a", 1), ("a", 2)}
assert evaluation.hit_at_k(rel, [("a", 9), ("a", 1)], 5) == 1
assert abs(evaluation.precision_at_k(rel, [("a", 1), ("a", 9), ("a", 2), ("a", 8), ("a", 7)], 5) - 0.4) < 1e-9
assert abs(evaluation.recall_at_k(rel, [("a", 1), ("a", 9)], 5) - 0.5) < 1e-9
assert abs(evaluation.mrr(rel, [("a", 9), ("a", 2)]) - 0.5) < 1e-9
assert abs(evaluation.ndcg_at_k(rel, [("a", 1), ("a", 2), ("a", 9)], 5) - 1.0) < 1e-9
dcg = 1 / np.log2(3); idcg = 1 + 1 / np.log2(3)
assert abs(evaluation.ndcg_at_k(rel, [("a", 9), ("a", 1), ("a", 2)], 5) - ((dcg + 1 / np.log2(4)) / idcg)) < 1e-9

# relevansi overlap: chunk besar yang memuat span & chunk kecil di dalam span -> relevan; chunk jauh -> tidak
q = {"source_file": "b", "spans": [{"char_start": 1000, "char_end": 1300}]}
tbl = {"b": [(0, 0, 5000), (1, 1050, 1100), (2, 2000, 2500), (3, 1200, 2000)]}
assert evaluation.relevant_chunks(q, tbl) == {("b", 0), ("b", 1)}, evaluation.relevant_chunks(q, tbl)

# ───────────── 6. signifikansi
import significance
out = significance.run_significance(pq)
fr = out["friedman"]; assert len(fr) == 5 and np.isfinite(fr["p"]).all()
w = significance.wide_matrix(pq, "ndcg@5")
from scikit_posthocs import posthoc_nemenyi_friedman
mine = significance.nemenyi(w)
ref = posthoc_nemenyi_friedman(w.values)
ref.index = ref.columns = w.columns
assert np.allclose(mine.values, ref.values, atol=1e-6), np.abs(mine.values - ref.values).max()
assert len(out["wilcoxon"]) == 5 * len(significance.planned_pairs())
# Holm
assert np.allclose(significance.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
print("planned pairs:", len(significance.planned_pairs()))

# ───────────── 7. lembar guru + Kappa
import csv
info = groundtruth.export_teacher_sheet(queries)
print(info)
key = json.loads(groundtruth.TEACHER_KEY_PATH.read_text())
rows = list(csv.DictReader(open(groundtruth.TEACHER_SHEET_PATH, encoding="utf-8-sig")))
rg = random.Random(1)
labels = []
for r_ in rows:
    gt = key[r_["item_id"]]["ground_truth_label"]
    lab = gt if rg.random() > 0.15 else 1 - gt
    r_["teacher_label"] = str(lab); labels.append((gt, lab))
with open(groundtruth.TEACHER_SHEET_PATH, "w", encoding="utf-8-sig", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
kap = groundtruth.compute_kappa()
from sklearn.metrics import cohen_kappa_score
ref_k = cohen_kappa_score([a for a, _ in labels], [b for _, b in labels])
assert abs(kap["kappa"] - round(ref_k, 4)) < 1e-9, (kap, ref_k)
client.close()
print("\nSEMUA TEST LULUS")
