"""The FP8 attention caches, without the model: the decode kernels (nano_mq_decode) against the PyTorch path on random
keys and values, the bytes written by both, the two formats through a snapshot piece, and the time per layer."""
import time, types
import torch
import nano_graph as NG, nano_one as NO

D, N, torch_ = "cuda", 6000, torch.manual_seed(1)
ok = bad = 0


def check(name, good, more=""):
    global ok, bad
    ok, bad = ok + bool(good), bad + (not good)
    print(("ok   " if good else "ERRATO ") + name, more)


def caches(kv8, n):
    g = types.SimpleNamespace(kv8=kv8, dev=D, _q8=NG.Graphed._q8, _dq8=NG.Graphed._dq8)
    dt = torch.uint8 if kv8 else torch.bfloat16
    g.sK, g.sV, g.sI = ({0: torch.zeros(n, c, dtype=dt, device=D)} for c in (256, 256, 128))
    g.sC = {0: torch.zeros(n, 5, device=D)} if kv8 else {}
    for f in ("_kv_put", "_kv_get", "_kv_copy", "_kv_paste"):
        setattr(g, f, types.MethodType(getattr(NG.Graphed, f), g))
    return g


def decode(g, q, k, v, ik, iq, iw, pos):
    w = [torch.zeros(g.sK[0].shape[0], device=D), torch.zeros(2048, dtype=torch.int32, device=D), torch.zeros(1, dtype=torch.int32, device=D),
         torch.zeros(32 * (32 + 4096), device=D), torch.zeros(4096, device=D)]
    p = torch.tensor(pos, device=D)
    t = [x.contiguous() for x in (q, k, v, ik, iq, iw)]
    NO._ck(NO._G.nano_mq_decode(*(x.data_ptr() for x in t), g.sK[0].data_ptr(), g.sV[0].data_ptr(), g.sI[0].data_ptr(),
                                g.sC[0].data_ptr() if g.kv8 else None, p.data_ptr(), *(x.data_ptr() for x in w),
                                torch.cuda.current_stream().cuda_stream), "mq_decode")
    torch.cuda.synchronize()
    return w[4].reshape(16, 256)


def plain(g, q, iq, iw, pos):
    K, V, I = (g._kv_get(0, slice(0, pos + 1), n) for n in "KVI")
    if pos + 1 > 2048:
        sc = (iw[:, None] * torch.relu(iq.reshape(4, 128) @ I.T)).sum(0)
        top = torch.topk(sc, 2048).indices
        K, V = K[top], V[top]
    return torch.softmax(q.reshape(16, 256) @ K.T / 16, -1) @ V


r = lambda n, c: torch.randn(n, c, device=D) * torch.exp(2 * torch.randn(n, 1, device=D))       # sizes that vary by row
x = torch.randn(50, 128, device=D) * 10.0 ** torch.linspace(-30, 4, 50, device=D)[:, None]
b, s = NG.Graphed._q8(x)
e = ((NG.Graphed._dq8(b, s) - x).abs().amax(1) / x.abs().amax(1)).max().item()
check("errore di arrotondamento", e <= 1 / 16, "%.4f del massimo" % e)
check("riga nulla", not NG.Graphed._dq8(*NG.Graphed._q8(torch.zeros(2, 128, device=D))).any())

k, v, ik = r(N, 256), r(N, 256), r(N, 128)
q, iq, iw = torch.randn(4096, device=D) / 2, torch.randn(512, device=D), torch.rand(4, device=D)
for kv8 in (False, True):
    for pos in (0, 700, 2047, 2048, N - 1):
        g = caches(kv8, N)
        g._kv_put(0, slice(0, pos + 1), k[:pos + 1], v[:pos + 1], ik[:pos + 1])
        want = [x[0][pos].clone() for x in (g.sK, g.sV, g.sI) + ((g.sC,) if kv8 else ())]
        for x in (g.sK, g.sV, g.sI):
            x[0][pos] = 0                                       # the kernel writes this position itself
        o = decode(g, q, k[pos], v[pos], ik[pos], iq, iw, pos)
        same = all(torch.equal(a[0][pos], w) for a, w in zip((g.sK, g.sV, g.sI, g.sC), want))
        p = plain(g, q, iq, iw, pos)
        d = ((o - p).norm() / p.norm()).item()
        check("%s posizione %d" % ("fp8 " if kv8 else "bf16", pos), same and d < 1e-4, "scrittura %s, differenza %.1e" % ("uguale" if same else "DIVERSA", d))

a, b8 = caches(False, N), caches(True, N)
a._kv_put(0, slice(0, N), k, v, ik); b8._kv_put(0, slice(0, N), a.sK[0], a.sV[0], a.sI[0])
c = caches(True, N); c._kv_paste(0, 0, N, a._kv_copy(0, 0, N))
check("chat salvata a 16 bit, ripresa a 8", all(torch.equal(x[0], y[0]) for x, y in ((b8.sK, c.sK), (b8.sV, c.sV), (b8.sI, c.sI), (b8.sC, c.sC))))
d = caches(False, N); d._kv_paste(0, 0, N, b8._kv_copy(0, 0, N))
check("chat salvata a 8 bit, ripresa a 16", torch.equal(d.sK[0].float(), b8._kv_get(0, slice(None), "K").bfloat16().float()))

M = 131072
for n in (2000, 30000, 120000):
    for kv8 in (False, True):
        g = caches(kv8, M)
        for t in range(0, n, N):
            g._kv_put(0, slice(t, min(n, t + N)), k[:n - t], v[:n - t], ik[:n - t])
        w = [torch.zeros(M, device=D), torch.zeros(2048, dtype=torch.int32, device=D), torch.zeros(1, dtype=torch.int32, device=D),
             torch.zeros(32 * (32 + 4096), device=D), torch.zeros(4096, device=D)]
        p = torch.tensor(n, device=D); best = 1e9
        for _ in range(12):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(40):
                NO._G.nano_mq_decode(*(x.data_ptr() for x in (q, k[0], v[0], ik[0], iq, iw)), g.sK[0].data_ptr(), g.sV[0].data_ptr(),
                                     g.sI[0].data_ptr(), g.sC[0].data_ptr() if kv8 else None, p.data_ptr(), *(x.data_ptr() for x in w),
                                     torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize(); best = min(best, (time.perf_counter() - t0) / 40)
        print("%7d posizioni, %s: %.3f ms per strato" % (n, "fp8 " if kv8 else "bf16", best * 1e3))
        del g, w
print("%d ok, %d errati" % (ok, bad))
raise SystemExit(bad > 0)
