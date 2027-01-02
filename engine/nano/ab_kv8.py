"""Decode speed of the two kinds of attention caches, taking turns in one process from the same state (a snapshot goes
from one to the other): bf16 and FP8 with as many experts in VRAM as fit next to each, and FP8 with bf16's number."""
import ctypes, os, statistics, sys, time
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "py"))
import q4nano
import torch, nano_ref as R, nano_gen as G, nano_one as NO
nano = os.path.expanduser("~/models/nemochonk/nano")
torch.set_num_threads(1)
tok = R.Tekken(os.path.join(nano, "tekken.json"))
g = NO.Fused(nano, max_pos=131072, threads=12, mexp=nano + "_m")
print(g.prepare(gpu_experts=32, ram_gb=float(os.environ.get("RAM", "14"))), flush=True)
g.lib.nano_set_skip(7)
ids = tok.encode(open(os.path.join(here, "..", "..", "analisi-motore-qwen4.md"), encoding="utf-8").read())
CTX, N = int(os.environ.get("CTX", "3000")), 40
lg = g.feed(ids[:CTX]); first = G.argmax(lg); snap = g.snapshot()
# the same tokens are fed in every turn (the model's own, from the first one), so that the experts are the same
seq, t = [], first
for _ in range(N): seq.append(t); t = G.argmax(g.step([t]))
res, st = {}, (ctypes.c_double * 4)()
CASES = [("bf16", "0", 23), ("fp8", "1", 32), ("fp8", "1", 23)]
for r in range(int(os.environ.get("ROUNDS", "4"))):
    for name, kv8, per in CASES if r % 2 == 0 else CASES[::-1]:
        os.environ["NANO_KV8"] = kv8
        g._gx_off(); g.sK = g.sV = g.sI = g.sC = None; g._kv_alloc(); g._kvc = (); torch.cuda.empty_cache(); g._gx_on(per)
        for k in range(3):                                          # the first one warms up
            g.restore(snap); torch.cuda.synchronize(); g.lib.nano_token_stats(st); t0 = time.perf_counter()
            for t in seq: g.step([t])
            ms = (time.perf_counter() - t0) / N * 1e3; g.lib.nano_token_stats(st)
            if k: res.setdefault((name, per), []).append((ms, st[1] / N * 1e3, st[0] / N * 1e3, g.gx_now))
for (name, per), v in res.items():
    m = [statistics.median(x[i] for x in v) for i in range(4)]
    print(f"{name:5s} {m[3]:.0f} esperti per strato: {1e3 / m[0]:.1f} tok/s (da {1e3 / max(x[0] for x in v):.1f} a {1e3 / min(x[0] for x in v):.1f}); "
          f"esperti CPU {m[1]:.1f} ms, attesa GPU {m[2]:.1f} ms per token", flush=True)
g.lib.nano_io_free()
