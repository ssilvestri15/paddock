"""Quality of the FP8 attention caches against the bf16 ones, in one process: the last SC tokens of a long context
(CTX tokens, so the DSA selection is at work) scored after reading it with each kind of cache. NLL, agreement of the
most likely token and KL from the first bf16 reading; the second bf16 reading shows the noise of the measure."""
import math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "py"))
import q4nano                                     # sets paddock's own settings for Nano
import torch, nano_ref as R, nano_fast as NF, nano_one as NO
here = os.path.dirname(os.path.abspath(__file__))
nano = os.path.expanduser("~/models/nemochonk/nano")
CTX, SC = int(os.environ.get("CTX", "5000")), int(os.environ.get("SC", "1200"))
torch.set_num_threads(1)
tok = R.Tekken(os.path.join(nano, "tekken.json"))
g = NO.Fused(nano, max_pos=16384, threads=12, mexp=os.path.join(nano + "_m"))
print(g.prepare(gpu_experts=0, ram_gb=float(os.environ.get("RAM", "11"))), flush=True)
g._drop_graphs()
read = lambda p: open(os.path.join(here, *p), encoding="utf-8").read()
texts = {"inglese/misto": read(("..", "bench", "eval", "heldout_v1.txt")), "italiano": read(("..", "..", "analisi-motore-qwen4.md")),
         "codice": read(("..", "py", "q4agent.py"))}
for name in os.environ.get("TXT", "inglese/misto,italiano,codice").split(","):
    ids = tok.encode(texts[name])[:CTX]
    ref = None
    for mode in ("0", "0", "1"):
        os.environ["NANO_KV8"] = mode
        g.reset(); g.sK = None; g._kv_alloc()
        t0 = time.time(); n0 = len(ids) - SC
        g.feed(ids[:n0])
        nll = kl = same = 0.0; lps = []; m = 0
        for s in range(n0, len(ids) - 1, 200):
            part = ids[s:min(s + 200, len(ids) - 1)]
            lp = torch.log_softmax(g.step(part, all_logits=True).float(), -1)
            tgt = torch.tensor(ids[s + 1:s + 1 + len(part)], device=lp.device)
            nll -= lp.gather(1, tgt[:, None]).sum().item(); m += len(part)
            if ref is None:
                lps.append(lp.half().cpu())
            else:
                r = ref[len(lps)].to(lp.device).float(); lps.append(None)
                kl += (r.exp() * (r - lp)).sum().item(); same += (r.argmax(-1) == lp.argmax(-1)).sum().item()
        first = ref is None
        if first: ref = lps
        print(f"{name:14s} {'fp8 ' if mode == '1' else 'bf16'} NLL {nll / m:.4f}" + ("" if first else f"  KL {kl / m:.5f}  stesso token {same / m * 100:.2f}%")
              + f"  ({m} token su {len(ids)}, {time.time() - t0:.0f} s)", flush=True)
g.lib.nano_io_free()
