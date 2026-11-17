"""Test pembuat query (querygen.py) dengan LLM PALSU di atas dataset sintetis; jalan di salinan sementara project.
    python tests/test_querygen.py
Butuh: scikit-learn (untuk audit). Tidak butuh API key / internet."""
import sys, os, json, random, re, shutil, tempfile, threading, csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(tempfile.mkdtemp(prefix="querygen_test_")) / "p"
shutil.copytree(_SRC_ROOT, ROOT, ignore=shutil.ignore_patterns(
    "dataset", "result", "ground_truth", ".env", "*.ipynb", "__pycache__", "dataset_books.txt", "*_api_key.txt"))
(ROOT / "dataset").mkdir(exist_ok=True)
print("[test] bekerja di salinan sementara:", ROOT)
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import config, cleaning, groundtruth, querygen
import pandas as pd

# ───────────── dataset sintetis (3 buku + 1 buku KEMBAR dari Matematika untuk menguji deteksi ambigu)
rng = random.Random(11)
FILLER = ["".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(5, 9))) for _ in range(1500)]
def sentence(kw=None):
    ws = rng.sample(FILLER, 9)
    if kw: ws.insert(rng.randrange(len(ws)), kw)
    return " ".join(ws).capitalize() + "."
def paragraph(kws, n=7):
    sents = [sentence() for _ in range(n)]
    for kw, i in zip(kws[1:], rng.sample(range(1, n), len(kws) - 1)): sents[i] = sentence(kw)   # tiap kata kunci di kalimat berbeda
    sents[0] = f"{kws[0].capitalize()} adalah konsep penting yang dipelajari siswa pada bab ini dan dibahas dengan contoh."
    return " ".join(sents)

def make_book(title, tag):
    d = ROOT / "dataset" / f"output_multimodal_{title}"; d.mkdir(parents=True, exist_ok=True)
    lines, page, kwid = [], 1, 0
    for c in range(1, 4):
        lines += [f"# BAB {c} Topik {c}", ""]
        for sec in "AB":
            lines += [f"## {sec}. Bagian {sec}", ""]
            for sub in (1, 2):
                lines += [f"### {sub}. Subbagian {sub}", ""]
                for _ in range(3):
                    kwid += 1
                    lines += [f"# 📄 Halaman {page}", ""]; page += 1
                    lines += [paragraph([f"kw{tag}x{kwid}a", f"kw{tag}x{kwid}b"]), ""]
    text = "\n".join(lines)
    (d / f"{title}_FINAL_PAGINATED.md").write_text(text, encoding="utf-8")
    return text

for t, tag in (("Kelas X Matematika BS press", "mat"), ("Kelas X Sejarah BS press", "sej"), ("Kelas X Seni Budaya BS Sem 1 press", "sen")):
    txt = make_book(t, tag)
twin = ROOT / "dataset" / "output_multimodal_Kelas X Prakarya BS press"; twin.mkdir()
(twin / "Kelas X Prakarya BS press_FINAL_PAGINATED.md").write_text(
    (ROOT / "dataset" / "output_multimodal_Kelas X Matematika BS press" / "Kelas X Matematika BS press_FINAL_PAGINATED.md").read_text(encoding="utf-8"), encoding="utf-8")

books = [d.source_file for d in cleaning.load_dataset(verbose=False)]
assert len(books) == 4, books
N = 4 * config.QUERIES_PER_BOOK

# ───────────── LLM palsu: membaca prompt, menulis query dari kata kunci unik di paragraf
SLOT_RE = re.compile(r"### Slot (\S+) \| tipe: (\w+)(.*?)(?=\n### Slot |\nTulis tepat)", re.S)
def parse_prompt(user):
    book = re.match(r"Buku: (.*?)(?: \(mata pelajaran|\n)", user).group(1)
    out = []
    for qid, qtype, body in SLOT_RE.findall(user):
        loc = re.search(r"Lokasi: (.*?)(?: \(hlm|\n)", body)
        paras = re.findall(r'"""\n(.*?)\n"""', body, re.S)
        out.append({"id": qid, "type": qtype, "loc": loc.group(1) if loc else "", "text": " ".join(paras),
                    "rejected": "DITOLAK" in body, "book": book})
    return out

def good_query(s):
    kws = list(dict.fromkeys(k.lower() for k in re.findall(r"\bkw\w+?x\d+[ab]\b", s["text"], re.I)))[:2]
    title = s["loc"].split(" > ")[-1]
    return f"Bagaimana hubungan antara {kws[0]} dan {kws[1]} dalam pembahasan {title} pada buku {s['book']}?"

class FakeLLM:
    def __init__(self, mode="flaky"): self.calls, self.mode = 0, mode
    def __call__(self, system, user):
        self.calls += 1
        slots = parse_prompt(user)
        res = []
        for i, s in enumerate(slots):
            if self.mode == "flaky" and not s["rejected"] and i in (0, 1, 2):
                if i == 0:   res.append({"query_id": s["id"], "query": " ".join(s["text"].split()[:12]) + " benar?"})   # menyalin
                elif i == 1: res.append({"query_id": s["id"], "query": "Apa isi paragraf di atas?"})                    # merujuk dokumen
                # i == 2: slot dihilangkan dari jawaban
                continue
            if self.mode == "stubborn" and i == 0:
                res.append({"query_id": s["id"], "query": "Apa itu konsep?"}); continue                               # selalu buruk
            res.append({"query_id": s["id"], "query": good_query(s)})
        body = json.dumps(res, ensure_ascii=False)
        return "Berikut hasilnya:\n```json\n" + body + "\n```" if self.mode != "plain" else body

# ───────────── 1. parse_response
q = [{"query_id": "B01-Q1", "query": "Apa?"}]
js = json.dumps(q)
assert querygen.parse_response(js) == {"B01-Q1": "Apa?"}
assert querygen.parse_response("```json\n" + js + "\n```") == {"B01-Q1": "Apa?"}
assert querygen.parse_response("Tentu, ini hasilnya:\n" + js + "\nSemoga membantu") == {"B01-Q1": "Apa?"}
assert querygen.parse_response(json.dumps({"queries": q})) == {"B01-Q1": "Apa?"}
assert querygen.parse_response(json.dumps({"B01-Q1": "Apa?"})) == {"B01-Q1": "Apa?"}
assert querygen.parse_response("bukan json sama sekali") == {}

# ───────────── 2. template + check_query
groundtruth.export_query_template(overwrite=True)
tpl = json.loads(querygen.TEMPLATE_PATH.read_text(encoding="utf-8"))
assert len(tpl) == N and all(e["evidence_texts"] and e["context"] for e in tpl)
e0 = next(e for e in tpl if e["query_type"] == "bagian_tertentu")
ev_sent = e0["evidence_texts"][0].split(". ")[1]
kws = [k.lower() for k in re.findall(r"\bkw\w+?x\d+[ab]\b", e0["evidence_texts"][0], re.I)][:2]
title = e0["context"].split(" > ")[-1]
ok_q = f"Bagaimana hubungan antara {kws[0]} dan {kws[1]} dalam pembahasan {title}?"
assert querygen.check_query(ok_q, e0, set()) == [], querygen.check_query(ok_q, e0, set())
bad = {
    "Apa itu?": ["panjang"],
    "Bagaimana hubungan antara " + kws[0] + " dan " + kws[1] + " dalam pembahasan " + title: ["tanda tanya"],
    "Apa isi paragraf di atas yang menyebut " + kws[0] + " dan " + kws[1] + " pada bagian " + title + "?": ["merujuk"],
    ev_sent + "?": ["menyalin"],
    "Mengapa matahari terbit dari timur dan terbenam di barat setiap hari sepanjang tahun?": ["berkaitan"],
}
for qq, frag in bad.items():
    iss = querygen.check_query(qq, e0, set())
    assert any(f in " ".join(iss) for f in frag), (qq, iss)
assert "kembar" in " ".join(querygen.check_query(ok_q, e0, {querygen._norm(ok_q)}))
no_title = f"Bagaimana hubungan antara {kws[0]} dan {kws[1]} dalam materi bab ini secara umum saja?"
assert "judul bagian" in " ".join(querygen.check_query(no_title, e0, set()))

# prompt memuat semua slot, panduan tipe, lokasi, paragraf, dan umpan balik
bk = [e for e in tpl if e["source_file"] == books[0]]
pr = querygen.build_book_prompt(books[0], bk, feedback={bk[0]["query_id"]: ("q lama", ["menyalin"])})
for e in bk: assert e["query_id"] in pr
assert all(g[:25] in pr for g in querygen.TYPE_GUIDE.values()) and "Lokasi:" in pr and "DITOLAK" in pr and "q lama" in pr

# ───────────── 3. generate_queries: retry + penanda perlu_dicek + resumable
llm = FakeLLM("flaky")
st = querygen.generate_queries(querygen.CallableBackend(llm), verbose=False)
tpl = json.loads(querygen.TEMPLATE_PATH.read_text(encoding="utf-8"))
assert all(e["query"] and e["gen_status"] == "ok" for e in tpl), [(e["query_id"], e["gen_status"], e["gen_issues"]) for e in tpl if e["gen_status"] != "ok"]
assert llm.calls == 2 * 4, llm.calls              # tiap buku: 1 panggilan + 1 retry untuk 3 slot yang ditolak
assert st["generated"] == N and st["need_check"] == 0
assert len({querygen._norm(e["query"]) for e in tpl}) == N
llm2 = FakeLLM("flaky"); st2 = querygen.generate_queries(querygen.CallableBackend(llm2), verbose=False)
assert llm2.calls == 0 and st2["skipped"] == N     # dijalankan ulang -> tidak ada yang dibuat lagi

# slot yang selalu gagal -> query terakhir disimpan, ditandai perlu_dicek
for e in tpl: e["query"], e["gen_status"], e["gen_issues"] = "", "", []
querygen.TEMPLATE_PATH.write_text(json.dumps(tpl, ensure_ascii=False), encoding="utf-8")
llm3 = FakeLLM("stubborn")
st3 = querygen.generate_queries(querygen.CallableBackend(llm3), max_retries=2, verbose=False)
tpl = json.loads(querygen.TEMPLATE_PATH.read_text(encoding="utf-8"))
flag = [e for e in tpl if e["gen_status"] == "perlu_dicek"]
assert len(flag) == 4 and st3["need_check"] == 4 and llm3.calls == 4 * 3, (len(flag), st3, llm3.calls)
assert all(e["query"] == "Apa itu konsep?" and e["gen_issues"] for e in flag)

# ───────────── 4. AnthropicBackend lewat server HTTP lokal (retry 529, header, body, error 400)
log = []
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        log.append({"path": self.path, "key": self.headers.get("x-api-key"), "ver": self.headers.get("anthropic-version"), "body": body})
        if body["messages"][0]["content"] == "kena-400":
            self.send_response(400); self.end_headers(); self.wfile.write(b'{"error":"bad"}'); return
        if len(log) == 1:
            self.send_response(529); self.end_headers(); self.wfile.write(b'{"error":"overloaded"}'); return
        self.send_response(200); self.send_header("content-type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"content": [{"type": "text", "text": '[{"query_id":"X","query":"ok?"}]'}]}).encode())
srv = ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}"
be = querygen.AnthropicBackend(model="model-uji", api_key="kunci-uji", base_url=url, backoff=0.01)
assert be("SISTEM", "pengguna") == '[{"query_id":"X","query":"ok?"}]'
assert len(log) == 2 and log[1]["path"] == "/v1/messages" and log[1]["key"] == "kunci-uji" and log[1]["ver"] == "2023-06-01"
assert log[1]["body"]["model"] == "model-uji" and log[1]["body"]["system"] == "SISTEM" and log[1]["body"]["messages"] == [{"role": "user", "content": "pengguna"}]
try: be("S", "kena-400"); raise SystemExit("seharusnya error")
except RuntimeError as ex: assert "400" in str(ex)
srv.shutdown()
os.environ.pop("ANTHROPIC_API_KEY", None)
try: querygen.AnthropicBackend(); raise SystemExit("seharusnya error tanpa kunci")
except RuntimeError as ex: assert "ANTHROPIC_API_KEY" in str(ex)

# ───────────── 5. mode manual: ekspor prompt -> (LLM palsu menjawab) -> impor
for e in tpl: e["query"], e["gen_status"], e["gen_issues"] = "", "", []
querygen.TEMPLATE_PATH.write_text(json.dumps(tpl, ensure_ascii=False), encoding="utf-8")
d = querygen.export_manual_prompts()
files = sorted(d.glob("*.prompt.txt")); assert len(files) == 4
for fp in files:
    user = fp.read_text(encoding="utf-8").split("\n\n=====\n\n", 1)[1]
    fp.with_name(fp.name.replace(".prompt.txt", ".response.txt")).write_text(FakeLLM("plain")("", user), encoding="utf-8")
ms = querygen.import_manual_responses()
assert ms == {"files": 4, "ok": N, "need_check": 0, "missing": 0}, ms

# ───────────── 6. audit: buku kembar harus ditandai ambigu lintas buku
df = querygen.audit_queries()
assert len(df) == N and {"masalah", "peringkat_evidence_tfidf", "sim_padanan_buku_lain", "keep (1/0)", "query_revisi"} <= set(df.columns)
twins = df[df.source_file.isin(["Kelas X Matematika BS press", "Kelas X Prakarya BS press"])]
others = df[~df.source_file.isin(twins.source_file)]
assert twins["masalah"].str.contains("ambigu_lintas_buku").all(), twins[["query_id", "masalah", "sim_padanan_buku_lain"]]
assert not others["masalah"].str.contains("ambigu_lintas_buku").any()
assert (df["peringkat_evidence_tfidf"] >= 1).all()
assert (others["sim_padanan_buku_lain"] < 0.3).all() and (twins["sim_padanan_buku_lain"] > 0.99).all()
assert (others["peringkat_evidence_tfidf"] <= 3).mean() > 0.9        # query berisi kata kunci unik -> evidence teratas

# ───────────── 7. apply_review: tolak / revisi / terima
rows = list(csv.DictReader(open(querygen.REVIEW_PATH, encoding="utf-8-sig")))
rows[0]["keep (1/0)"] = "0"
rows[1]["query_revisi"] = "Pertanyaan hasil revisi manual yang cukup panjang?"
rows[2]["keep (1/0)"] = "1"
with open(querygen.REVIEW_PATH, "w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
rs = querygen.apply_review()
t2 = {e["query_id"]: e for e in json.loads(querygen.TEMPLATE_PATH.read_text(encoding="utf-8"))}
assert rs["ditolak"] == 1 and rs["direvisi"] == 1
assert t2[rows[0]["query_id"]]["query"] == "" and t2[rows[0]["query_id"]]["gen_status"] == "ditolak"
assert t2[rows[1]["query_id"]]["query"].startswith("Pertanyaan hasil revisi") and t2[rows[1]["query_id"]]["gen_status"] == "revisi_manual"
querygen.generate_queries(querygen.CallableBackend(FakeLLM("plain")), verbose=False)   # hanya slot yang ditolak dibuat ulang
t3 = {e["query_id"]: e for e in json.loads(querygen.TEMPLATE_PATH.read_text(encoding="utf-8"))}
assert t3[rows[0]["query_id"]]["query"] and t3[rows[1]["query_id"]]["query"].startswith("Pertanyaan hasil revisi")

# ───────────── 8. rantai penuh -> queries.json lolos validasi
rep = groundtruth.build_queries()
assert rep["ok"], rep["issues"]
assert len(groundtruth.load_queries()) == N
print("\nSEMUA TEST QUERYGEN LULUS")
