"""Where prefill time goes today: loads the engine (paddock must be closed: it needs the VRAM), feeds prompts of
several lengths from the start and prints the engine's own counters for each.

    python prefill.py [--lengths 512,2048,8192]"""
import argparse, ctypes, os, random, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "py"))
import q4server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", default=r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
ap.add_argument("--lengths", default="512,2048,8192")
ap.add_argument("--ctx", type=int, default=32768)
a = ap.parse_args()
e = q4server.Engine(os.path.join(HERE, "..", "..", "bin", "q4e.dll"), a.model, a.ctx, 0,
                    os.path.join(HERE, "..", "..", "work", "route_stats.bin"), 0, verbose=True)
tok = q4server.q4tok.Q4Tokenizer(a.model)
# real text, so that the routing looks like a real prompt: the engine's own sources, tokenized
text = "".join(open(os.path.join(HERE, "..", "..", "src", f), encoding="utf-8", errors="replace").read()
               for f in ("engine.c", "gpu.cu", "cpu_moe.c", "model.c"))
ids = tok.encode(text)
print("token disponibili:", len(ids))
out = (ctypes.c_double * 9)()
for n in [int(x) for x in a.lengths.split(",")]:
    e.lib.q4e_api_reset(e.e)
    e.lib.q4e_api_stats(e.e, out); before = list(out)
    t = time.time()
    arr = (ctypes.c_int32 * n)(*ids[:n])
    e.lib.q4e_api_feed(e.e, arr, n, 0.0, 1.0, 1, 1)
    t = time.time() - t
    e.lib.q4e_api_stats(e.e, out)
    d = [x - y for x, y in zip(out, before)]
    print("%6d token: %.1f s, %.0f tok/s | lavoro esperti CPU %.1f s, attesa GPU %.1f s, n-gram %.1f s, "
          "esperti calcolati in VRAM %.0f%%" % (n, t, n / t, d[2], d[3], d[4], 100 * d[6] / max(1, d[5])), flush=True)
