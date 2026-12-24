"""Test llm_judge.py dengan LLM PALSU dan lembar sintetis. Tidak butuh API key / internet.
    python tests/test_llm_judge.py"""
import sys, json, csv, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import llm_judge as lj

tmp = Path(tempfile.mkdtemp(prefix="judge_test_"))
N = 12
key = {f"T{i:03d}": {"query_id": f"Q{i}", "ground_truth_label": i % 2} for i in range(1, N + 1)}
(tmp / "key.json").write_text(json.dumps(key))
def sheet(path, labels):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["item_id", "query", "candidate_text", "teacher_label", "catatan"]); w.writeheader()
        for i in range(1, N + 1):
            w.writerow({"item_id": f"T{i:03d}", "query": f"pertanyaan {i}", "candidate_text": f"konteks {i}",
                        "teacher_label": labels(i), "catatan": ""})
sheet(tmp / "blank.csv", lambda i: "")
sheet(tmp / "a.csv", lambda i: i % 2)                       # dosen: persis sesuai kunci
sheet(tmp / "b.csv", lambda i: (i % 2) if i != 3 else 0)    # mahasiswa: beda di T003 (kunci=1)

# parse_label
assert lj.parse_label("1") == 1 and lj.parse_label(" 0\n") == 0 and lj.parse_label("Jawaban: 1.") == 1
assert lj.parse_label("tidak tahu") is None and lj.parse_label("0,5") is None

# LLM palsu: benar kecuali T005 (kunci=1 -> dijawab 0); satu jawaban pertama rusak untuk menguji ulang
calls = {"n": 0}
def fake(system, user):
    calls["n"] += 1
    if calls["n"] == 1:
        return "hmm"
    i = int(user.split("PERTANYAAN:\npertanyaan ")[1].split("\n")[0])
    return "0" if i == 5 else str(i % 2)

out = tmp / "llm.csv"
lj.run_llm_judge(fake, sheet_path=tmp / "a.csv", out_path=out, model_name="fake")
n_after_first = calls["n"]
lj.run_llm_judge(fake, sheet_path=tmp / "a.csv", out_path=out, model_name="fake")     # resume: tidak memanggil lagi
assert calls["n"] == n_after_first, "resume harus melewati item yang sudah dinilai"

# validasi apa adanya: guru persis sesuai kunci, mahasiswa beda di T003, LLM salah di T005
sheet(tmp / "guru.csv", lambda i: i % 2)
sheet(tmp / "mhs.csv", lambda i: (i % 2) if i != 3 else 0)
hasil = tmp / "hasil.csv"
rows = lj.validasi_apa_adanya(tmp / "guru.csv", tmp / "mhs.csv", out, tmp / "key.json", hasil)
r = {x["perbandingan"]: x for x in rows}
assert len(rows) == 6 and hasil.exists()
assert r["Guru vs ground truth awal"]["agreement"] == 1.0 and r["Guru vs ground truth awal"]["kappa"] == 1.0
assert abs(r["Guru vs mahasiswa"]["agreement"] - 11 / 12) < 1e-3
l = r["LLM vs guru"]
assert (l["TP"], l["TN"], l["FP"], l["FN"]) == (5, 6, 0, 1), l
assert l["precision"] == 1.0 and abs(l["recall"] - 5 / 6) < 1e-3 and abs(l["agreement"] - 11 / 12) < 1e-3
# lembar kosong ditolak
try:
    lj.validasi_apa_adanya(tmp / "blank.csv", tmp / "mhs.csv", out, tmp / "key.json", hasil)
    raise SystemExit("seharusnya error: lembar kosong")
except ValueError:
    pass
print("[test] llm_judge OK")
