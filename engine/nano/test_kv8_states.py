"""A chat saved to disk (q4nstate) and taken up again with the FP8 attention caches, on the real model: saved in FP8,
and saved in bf16 by an older paddock. The next tokens must be those of the chat that never stopped, within the noise of
the engine (the last reading, without any saving, shows it)."""
import os, sys, tempfile
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "py"))
import q4nano, q4nstate
import torch, nano_ref as R, nano_gen as G, nano_one as NO
nano = os.path.expanduser("~/models/nemochonk/nano")
torch.set_num_threads(1)
tok = R.Tekken(os.path.join(nano, "tekken.json"))
g = NO.Fused(nano, max_pos=131072, threads=12, mexp=nano + "_m")
print(g.prepare(gpu_experts=16, ram_gb=float(os.environ.get("RAM", "11"))), flush=True)
ids = tok.encode(open(os.path.join(here, "..", "..", "analisi-motore-qwen4.md"), encoding="utf-8").read())[:2640]
N0 = 2600                                                  # above 2048: the DSA selection is at work


def kind(kv8):
    os.environ["NANO_KV8"] = "1" if kv8 else "0"
    g._gx_off(); g.reset(); g.sK = None; g._kv_alloc(); g._gx_on(16)


def go(lg):                                                # the rest of the text, one token at a time
    out = [torch.log_softmax(lg.float().view(-1), -1).cpu()]
    for t in ids[N0:]:
        out.append(torch.log_softmax(g.step([t]).float().view(-1), -1).cpu())
    return torch.stack(out)


def say(name, a, b):
    kl = (a.exp() * (a - b)).sum(-1).mean().item()
    print("%-42s KL %.5f  stesso token %d/%d" % (name, kl, (a.argmax(-1) == b.argmax(-1)).sum(), len(a)), flush=True)


with tempfile.TemporaryDirectory() as d:
    saved = {}
    for kv8 in (False, True):
        kind(kv8)
        lg = g.feed(ids[:N0]).clone()
        st = q4nstate.NanoStates(os.path.join(d, str(int(kv8))), 1 << 32, "prova")
        st.save((ids[:N0], g.snapshot(), lg), force=True); st.flush()
        print("salvata a %d bit: %.1f MB" % (8 if kv8 else 16, st.info()["bytes"] / 1e6), flush=True)
        saved[kv8] = st
    ref = go(lg)
    for kv8 in (True, False):
        g.reset(); g._kvc = ()
        for x in (g.sK, g.sV, g.sI, g.sC):
            for t in x.values(): t.zero_()
        got, snap, lg = saved[kv8].load(saved[kv8].candidates(0)[0][0])
        assert got == ids[:N0]
        g.restore(snap)
        say("ripresa da disco, salvata a %d bit" % (8 if kv8 else 16), ref, go(lg.to(g.dev)))
    g.reset()
    say("riletta da capo", ref, go(g.feed(ids[:N0]).clone()))
g.lib.nano_io_free()
