"""Distribution check of a prefill path: feed N tokens of real text, then teacher-force the next M tokens and keep
their logits. Run once with Q4E_NO_BB=1 (--save ref.npy) and once without (--ref ref.npy): prints the mean and max
KL divergence between the two, the agreement of the top token and the text's mean log-probability in both.
    python kltest.py N [--m 32] [--save f.npy | --ref f.npy]"""
import argparse, ctypes, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "py"))
import q4server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int); ap.add_argument("--m", type=int, default=32)
ap.add_argument("--save"); ap.add_argument("--ref")
ap.add_argument("--text", default="code")
a = ap.parse_args()
MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
os.environ.setdefault("Q4E_OVERRIDE", r"C:\Users\silve\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf")
e = q4server.Engine(os.path.join(HERE, "..", "..", "bin", "q4e.dll"), MODEL, 32768, 0,
                    os.path.join(HERE, "..", "..", "work", "route_stats.bin"), 0, verbose=False)
L = e.lib
L.q4e_api_step_logits.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_float)]
L.q4e_api_feed_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
L.q4e_api_n_vocab.argtypes = [ctypes.c_void_p]; L.q4e_api_n_vocab.restype = ctypes.c_uint32
V = L.q4e_api_n_vocab(e.e)
tok = q4server.q4tok.Q4Tokenizer(MODEL)
if a.text == "code":
    text = "".join(open(os.path.join(HERE, "..", "..", "src", f), encoding="utf-8", errors="replace").read()
                   for f in ("engine.c", "gpu.cu", "cpu_moe.c", "model.c", "ref.c", "quant.c", "gguf.c", "ngram.c"))
else:
    text = open(a.text, encoding="utf-8", errors="replace").read()
ids = tok.encode(text)[:a.n + a.m + 1]
arr = (ctypes.c_int32 * a.n)(*ids[:a.n])
L.q4e_api_feed_all(e.e, arr, a.n)
lg = np.zeros((a.m, V), dtype=np.float32)
buf = (ctypes.c_float * V)()
for j in range(a.m):
    L.q4e_api_step_logits(e.e, ids[a.n + j], buf)
    lg[j] = np.frombuffer(buf, dtype=np.float32)
def logsm(x):
    x = x - x.max(axis=-1, keepdims=True); return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))
lp = logsm(lg.astype(np.float64))
nxt = np.array(ids[a.n + 1:a.n + a.m + 1])
print("log-prob media del testo: %.4f" % lp[np.arange(a.m), nxt].mean())
if a.save:
    np.save(a.save, lg)
if a.ref:
    r = logsm(np.load(a.ref).astype(np.float64))
    kl = (np.exp(r) * (r - lp)).sum(axis=-1)
    print("rispetto al riferimento: KL media %.2e, max %.2e; token più probabile uguale in %d di %d; log-prob media del riferimento %.4f"
          % (kl.mean(), kl.max(), int((r.argmax(-1) == lp.argmax(-1)).sum()), a.m, r[np.arange(a.m), nxt].mean()))
