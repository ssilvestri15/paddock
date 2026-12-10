"""VRAM, prefill and decode speed of the engine, with the settings paddock uses (paddock must be closed).

    python bench.py [--reserve MB] [--dll ../../bin/q4e.dll] [--out run.json] [--ref ref.json]

Prints the VRAM taken (nvidia-smi, the desktop runs on the integrated GPU, so the engine is all of it), prefill
speed at 512 and 2048 tokens and decode speed over 256 greedy tokens after a 512-token prompt (median of 3).
With --ref, compares the greedy tokens with an earlier run: the first divergence is printed."""
import argparse, ctypes, json, os, statistics, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "py"))
import q4server  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("-m", "--model", default=r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
ap.add_argument("--override", default=r"C:\Users\silve\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf")
ap.add_argument("--dll", default=os.path.join(HERE, "..", "..", "bin", "q4e.dll"))
ap.add_argument("--reserve", type=int, default=0, help="MB of VRAM left free after the expert cache (0: engine default)")
ap.add_argument("--ctx", type=int, default=32768)
ap.add_argument("--lengths", default="512,2048")
ap.add_argument("--gen", type=int, default=256)
ap.add_argument("--out", default=None)
ap.add_argument("--ref", default=None)
a = ap.parse_args()
if a.override:
    os.environ["Q4E_OVERRIDE"] = a.override


def vram_mb():
    try:
        return int(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0])
    except Exception:  # noqa: BLE001
        return -1


v0 = vram_mb()
t = time.time()
e = q4server.Engine(a.dll, a.model, a.ctx, 0, os.path.join(HERE, "..", "..", "work", "route_stats.bin"), a.reserve, verbose=True)
res = {"reserve": a.reserve, "load_s": round(time.time() - t, 1), "vram_mb": vram_mb() - v0}
tok = q4server.q4tok.Q4Tokenizer(a.model)
text = "".join(open(os.path.join(HERE, "..", "..", "src", f), encoding="utf-8", errors="replace").read()
               for f in ("engine.c", "gpu.cu", "cpu_moe.c", "model.c"))
ids = tok.encode(text)
L = e.lib
for n in [int(x) for x in a.lengths.split(",")]:
    L.q4e_api_reset(e.e)
    arr = (ctypes.c_int32 * n)(*ids[:n])
    t = time.time(); L.q4e_api_feed(e.e, arr, n, 0.0, 1.0, 1, 1); dt = time.time() - t
    res["prefill_%d" % n] = round(n / dt, 1)
    print("prefill %d: %.1f tok/s" % (n, n / dt), flush=True)
res["vram_after_prefill_mb"] = vram_mb() - v0
prompt = tok.encode("<|im_start|>user\nScrivi in C una funzione che ordina un array di interi con il quicksort e "
                    "spiega ogni passaggio.<|im_end|>\n<|im_start|>assistant\n")
runs, toks = [], None
for r in range(3):
    L.q4e_api_reset(e.e)
    arr = (ctypes.c_int32 * len(prompt))(*prompt)
    nxt = L.q4e_api_feed(e.e, arr, len(prompt), 0.0, 1.0, 1, 1)
    out = [nxt]
    p = ctypes.c_float()
    t = time.time()
    e.pending = []
    for _ in range(a.gen - 1):
        nxt = e.step(nxt, (0.0, 1.0, 1, 1))     # with MTP: two tokens per verify when the draft is right
        out.append(nxt)
    runs.append((a.gen - 1) / (time.time() - t))
    toks = out
res["decode"] = round(statistics.median(runs), 1)
res["decode_runs"] = [round(x, 1) for x in runs]
res["vram_peak_mb"] = vram_mb() - v0
res["tokens"] = toks
print(json.dumps({k: v for k, v in res.items() if k != "tokens"}), flush=True)
print("testo:", tok.decode(toks)[:300].replace("\n", " "))
if a.ref:
    ref = json.load(open(a.ref))["tokens"]
    same = next((i for i, (x, y) in enumerate(zip(ref, toks)) if x != y), min(len(ref), len(toks)))
    print("token uguali al riferimento: %d di %d" % (same, len(toks)))
if a.out:
    json.dump(res, open(a.out, "w"))
