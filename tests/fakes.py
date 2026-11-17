"""Model palsu deterministik supaya logika pipeline bisa diuji tanpa download model HF."""
import hashlib, re, sys, types
import numpy as np
import scipy.stats, sklearn.metrics, scikit_posthocs  # impor dulu sebelum torch palsu dipasang

# ---- torch palsu (ingestion.py meng-import torch di level modul)
torch = types.ModuleType("torch")
class _Cuda:
    @staticmethod
    def is_available(): return False
    @staticmethod
    def empty_cache(): pass
torch.cuda = _Cuda()
def _no_grad():
    def deco(f): return f
    return deco
torch.no_grad = _no_grad
class Tensor: pass
torch.Tensor = Tensor
sys.modules["torch"] = torch

def _h(w, mod):
    return int(hashlib.md5(w.encode()).hexdigest(), 16) % mod

def _words(t):
    return re.findall(r"\w+", t.lower())

class FakeDense:
    def encode(self, texts, batch_size=8, show_progress_bar=False, normalize_embeddings=True):
        if isinstance(texts, str): texts = [texts]
        out = np.zeros((len(texts), 1024), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in _words(t): out[i, _h(w, 1024)] += 1.0
            n = np.linalg.norm(out[i]) or 1.0
            out[i] /= n
        return out

class FakeSplade:
    def encode(self, texts, max_length=512):
        from qdrant_client.http import models as qm
        res = []
        for t in texts:
            d = {}
            for w in _words(t): d[_h(w, 30000)] = d.get(_h(w, 30000), 0) + 1.0
            idx = sorted(d); res.append(qm.SparseVector(indices=idx, values=[float(np.log1p(d[i])) for i in idx]))
        return res

class FakeReranker:
    def predict(self, pairs, batch_size=16, show_progress_bar=False):
        sc = []
        for q, d in pairs:
            qw, dw = set(_words(q)), set(_words(d))
            sc.append(len(qw & dw) / (len(qw) or 1))
        return np.array(sc)
