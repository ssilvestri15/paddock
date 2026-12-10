"""paddock on the tests of llama-bench: pp512 and pp2048 (prefill from an empty context) and tg128 (generation
after a short prompt), each repeated; prints mean ± standard deviation and the VRAM peak. Run with paddock closed.
    python llamacmp.py [--reps 3]
llama.cpp side, same model file, same machine:
    llama-bench -m <gguf> -ngl 99 -ncmoe N -fa on -p 512,2048 -n 128 -r 3"""
import argparse, ctypes, os, statistics, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__))
H = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(H, "py"))
import q4server  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3); a = ap.parse_args()
MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
os.environ.setdefault("Q4E_EXPERTS", "1100")
peak = [0]; stop = []
def poll():
    while not stop:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        peak[0] = max(peak[0], int(out.split()[0])); time.sleep(1)
threading.Thread(target=poll, daemon=True).start()
e = q4server.Engine(os.path.join(H, "bin", "q4e.dll"), MODEL, 32768, 0, os.path.join(H, "work", "route_stats.bin"), 0, verbose=False)
tok = q4server.q4tok.Q4Tokenizer(MODEL); L = e.lib
L.q4e_api_feed_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
text = "".join(open(os.path.join(H, "src", f), encoding="utf-8", errors="replace").read() for f in ("engine.c", "gpu.cu", "cpu_moe.c", "ref.c"))
ids = tok.encode(text)
res = {}
for n in (512, 2048):
    r = []
    for k in range(a.reps + 1):                       # the first run warms the page cache, as llama-bench's warm-up
        L.q4e_api_reset(e.e)
        chunk = ids[k * 97:k * 97 + n]
        arr = (ctypes.c_int32 * n)(*chunk)
        t = time.time(); L.q4e_api_feed_all(e.e, arr, n); dt = time.time() - t
        if k: r.append(n / dt)
    res["pp%d" % n] = r
prompt = tok.encode("<|im_start|>user\nScrivi in C una funzione che ordina un array di interi con il quicksort e spiega ogni passaggio.<|im_end|>\n<|im_start|>assistant\n")
r = []
for k in range(a.reps + 1):
    L.q4e_api_reset(e.e)
    arr = (ctypes.c_int32 * len(prompt))(*prompt)
    nxt = L.q4e_api_feed(e.e, arr, len(prompt), 0.0, 1.0, 1, 1)
    p = ctypes.c_float(); t = time.time()
    for _ in range(128): nxt = L.q4e_api_step(e.e, nxt, 0.0, 1.0, 1, 1, ctypes.byref(p))
    if k: r.append(128 / (time.time() - t))
res["tg128"] = r
stop.append(1)
for k, v in res.items():
    print("%s: %.1f ± %.1f tok/s" % (k, statistics.mean(v), statistics.stdev(v) if len(v) > 1 else 0))
print("VRAM picco: %d MiB" % peak[0])
