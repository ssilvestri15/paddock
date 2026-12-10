"""One A/B measurement (run by ab.py): 5 decodes of 256 tokens, a 2048-token prefill, VRAM; prints JSON."""
import ctypes, json, os, subprocess, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "py"))
import q4server  # noqa: E402
H = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
os.environ.setdefault("Q4E_OVERRIDE", r"C:\Users\silve\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf")
def vram(): return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.split()[0])
e = q4server.Engine(os.path.join(H, "bin", "q4e.dll"), MODEL, 32768, 0, os.path.join(H, "work", "route_stats.bin"), 0, verbose=False)
tok = q4server.q4tok.Q4Tokenizer(MODEL); L = e.lib
L.q4e_api_feed_all.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
prompt = tok.encode("<|im_start|>user\nScrivi in C una funzione che ordina un array di interi con il quicksort e spiega ogni passaggio.<|im_end|>\n<|im_start|>assistant\n")
dec = []
for r in range(5):
    L.q4e_api_reset(e.e)
    arr = (ctypes.c_int32 * len(prompt))(*prompt)
    nxt = L.q4e_api_feed(e.e, arr, len(prompt), 0.0, 1.0, 1, 1)
    t = time.time(); p = ctypes.c_float()
    for _ in range(255): nxt = L.q4e_api_step(e.e, nxt, 0.0, 1.0, 1, 1, ctypes.byref(p))
    dec.append(round(255 / (time.time() - t), 2))
text = "".join(open(os.path.join(H, "src", f), encoding="utf-8", errors="replace").read() for f in ("engine.c", "gpu.cu", "cpu_moe.c"))
ids = tok.encode(text)[:2048]
L.q4e_api_reset(e.e)
arr = (ctypes.c_int32 * 2048)(*ids)
t = time.time(); L.q4e_api_feed_all(e.e, arr, 2048); pre = 2048 / (time.time() - t)
print(json.dumps({"dec": dec, "pre": round(pre, 1), "vram": vram()}))
