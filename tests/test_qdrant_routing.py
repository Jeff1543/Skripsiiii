"""Test routing Qdrant 2 cluster (.env) tanpa koneksi sungguhan: QdrantClient diganti perekam.
    python tests/test_qdrant_routing.py"""
import sys, os, io, shutil, tempfile, contextlib, types
from pathlib import Path

_SRC_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(tempfile.mkdtemp(prefix="qdrant_route_")) / "p"
shutil.copytree(_SRC_ROOT, ROOT, ignore=shutil.ignore_patterns(
    "dataset", "result", "ground_truth", ".env", "*.ipynb", "__pycache__", "dataset_books.txt", "*_api_key.txt"))
for k in list(os.environ):
    if k.startswith("QDRANT_"): del os.environ[k]

# .env persis seperti format yang dipakai: spasi di sekitar "=", satu nilai bertanda kutip, satu dengan port
(ROOT / ".env").write_text('''# ─────────────────
# QDRANT CLUSTER 1
# hierarchical + hybrid
# ─────────────────
QDRANT_URL_1 = https://aaaa1111.us-west-1-0.aws.cloud.qdrant.io:6333
QDRANT_API_KEY_1 = kunci-satu

# QDRANT CLUSTER 2
# semantic
QDRANT_URL_2 = "https://bbbb2222.australia-southeast1-0.gcp.cloud.qdrant.io"
QDRANT_API_KEY_2 = "kunci-dua"
''', encoding="utf-8")
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests")]
import fakes                                   # torch palsu + model palsu
import qdrant_client

made = []
class RecClient:
    def __init__(self, url=None, api_key=None, timeout=None, path=None):
        self.url, self.api_key, self.path = url, api_key, path
        self.exists = {"hierarchical": True, "hybrid": True, "semantic": False}
        made.append(self)
    def collection_exists(self, name): return self.exists[name]
    def count(self, name, exact=True): return types.SimpleNamespace(count=123)
    def query_points(self, **kw):
        self.last_query = kw
        return types.SimpleNamespace(points=[])
qdrant_client.QdrantClient = RecClient

import config, ingestion, retrieval

# ───────────── 1. nilai .env terbaca benar (spasi & tanda kutip dibuang)
assert config.qdrant_settings("hierarchical") == ("https://aaaa1111.us-west-1-0.aws.cloud.qdrant.io:6333", "kunci-satu")
assert config.qdrant_settings("hybrid") == ("https://aaaa1111.us-west-1-0.aws.cloud.qdrant.io:6333", "kunci-satu")
assert config.qdrant_settings("semantic") == ("https://bbbb2222.australia-southeast1-0.gcp.cloud.qdrant.io", "kunci-dua")

# ───────────── 2. routing + cache: hierarchical & hybrid berbagi client cluster 1, semantic client cluster 2
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    c_h = ingestion.get_qdrant_client("hierarchical")
    c_y = ingestion.get_qdrant_client("hybrid")
    c_s = ingestion.get_qdrant_client("semantic")
    assert ingestion.get_qdrant_client("semantic") is c_s
assert c_h is c_y and c_h is not c_s and len(made) == 2
assert "aaaa1111" in c_h.url and c_h.api_key == "kunci-satu"
assert "bbbb2222" in c_s.url and c_s.api_key == "kunci-dua"
assert "kunci-" not in buf.getvalue(), "API key tidak boleh tercetak"

# tanpa nama collection pada mode dua cluster -> galat yang jelas (bukan diam-diam salah cluster)
try: ingestion.get_qdrant_client(); raise SystemExit("seharusnya error")
except RuntimeError as e: assert "per koleksi" in str(e)

# ───────────── 3. retrieval memilih client sesuai collection
retrieval.get_dense_model = lambda: fakes.FakeDense()
retrieval.get_qdrant_client = ingestion.get_qdrant_client
retrieval.dense_search("semantic", "apa itu fotosintesis?", top_k=3)
retrieval.dense_search("hybrid", "apa itu fotosintesis?", top_k=3)
assert c_s.last_query["collection_name"] == "semantic" and c_y.last_query["collection_name"] == "hybrid"

# ───────────── 4. check_qdrant_connections: tampil per strategi, tanpa API key
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rows = ingestion.check_qdrant_connections()
by = {r["strategy"]: r for r in rows}
assert by["hierarchical"]["cluster"] == 1 and by["semantic"]["cluster"] == 2
assert by["hybrid"]["exists"] and by["hybrid"]["points"] == 123 and not by["semantic"]["exists"]
assert by["semantic"]["server"] == "bbbb2222.australia-southeast1-0.gcp.cloud.qdrant.io"
assert "kunci-" not in buf.getvalue() and all(r["status"] == "OK" for r in rows)

# ───────────── 5. cluster 2 belum diisi -> galat jelas untuk semantic, cluster 1 tetap jalan
saved = os.environ.pop("QDRANT_URL_2")
ingestion._qdrant_clients.clear()
try:
    with contextlib.redirect_stdout(io.StringIO()): ingestion.get_qdrant_client("semantic")
    raise SystemExit("seharusnya error")
except RuntimeError as e: assert "QDRANT_URL_2" in str(e) and "semantic" in str(e)
with contextlib.redirect_stdout(io.StringIO()): ingestion.get_qdrant_client("hybrid")
os.environ["QDRANT_URL_2"] = saved

# ───────────── 6. mode satu cluster (legacy) dan mode lokal
for k in ("QDRANT_URL_1", "QDRANT_URL_2", "QDRANT_API_KEY_1", "QDRANT_API_KEY_2"): os.environ.pop(k, None)
ingestion._qdrant_clients.clear(); made.clear()
os.environ["QDRANT_URL"] = "https://legacy.example:6333/"; os.environ["QDRANT_API_KEY"] = "kunci-lama"
with contextlib.redirect_stdout(io.StringIO()):
    a, b = ingestion.get_qdrant_client("semantic"), ingestion.get_qdrant_client("hybrid")
    z = ingestion.get_qdrant_client()
assert a is b is z and a.url == "https://legacy.example:6333" and a.api_key == "kunci-lama" and len(made) == 1
for k in ("QDRANT_URL", "QDRANT_API_KEY"): os.environ.pop(k)
ingestion._qdrant_clients.clear(); made.clear()
with contextlib.redirect_stdout(io.StringIO()):
    l1, l2 = ingestion.get_qdrant_client("semantic"), ingestion.get_qdrant_client("hybrid")
assert l1 is l2 and l1.path and l1.url is None and len(made) == 1       # lokal: satu client dipakai bersama
print("\nSEMUA TEST ROUTING QDRANT LULUS")
