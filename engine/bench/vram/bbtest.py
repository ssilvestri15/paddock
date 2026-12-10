"""Big batches against the small ones: same long prompt, greedy continuation and prefill speed.
    python bbtest.py N [--out f.json] [--ref f.json]     (Q4E_NO_BB=1 in the environment: the old path)"""
import argparse, ctypes, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "py"))
import q4server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("n", type=int)
ap.add_argument("--gen", type=int, default=48)
ap.add_argument("--out"); ap.add_argument("--ref")
a = ap.parse_args()
MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
os.environ.setdefault("Q4E_OVERRIDE", r"C:\Users\silve\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf")
e = q4server.Engine(os.path.join(HERE, "..", "..", "bin", "q4e.dll"), MODEL, 32768, 0,
                    os.path.join(HERE, "..", "..", "work", "route_stats.bin"), 0, verbose=False)
tok = q4server.q4tok.Q4Tokenizer(MODEL)
text = "".join(open(os.path.join(HERE, "..", "..", "src", f), encoding="utf-8", errors="replace").read()
               for f in ("engine.c", "gpu.cu", "cpu_moe.c", "model.c", "ref.c", "quant.c"))
ids = tok.encode(text)[:a.n]
L = e.lib
st0 = e.stats()
t = time.time()
arr = (ctypes.c_int32 * len(ids))(*ids)
nxt = L.q4e_api_feed(e.e, arr, len(ids), 0.0, 1.0, 1, 1)
dt = time.time() - t
st = [x - y for x, y in zip(e.stats(), st0)]
out = [nxt]; p = ctypes.c_float()
for _ in range(a.gen - 1):
    nxt = L.q4e_api_step(e.e, nxt, 0.0, 1.0, 1, 1, ctypes.byref(p)); out.append(nxt)
mode = "vecchio" if os.environ.get("Q4E_NO_BB") == "1" else "nuovo"
print("%s: %d token in %.1f s = %.0f tok/s | esperti CPU %.1f s, attesa GPU %.1f s, n-gram %.1f s, esperti in VRAM %.0f%%" %
      (mode, len(ids), dt, len(ids) / dt, st[2], st[3], st[4], 100 * st[6] / max(1, st[5])))
print("seguito:", tok.decode(out)[:200].replace("\n", "\\n"))
if a.ref:
    ref = json.load(open(a.ref))["tokens"]
    same = next((i for i, (x, y) in enumerate(zip(ref, out)) if x != y), min(len(ref), len(out)))
    print("token uguali al percorso vecchio: %d di %d" % (same, len(out)))
if a.out:
    json.dump({"tokens": out, "tok_s": len(ids) / dt}, open(a.out, "w"))
