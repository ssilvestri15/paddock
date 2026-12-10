"""Shared system-prompt checkpoint: two different chats with the same long system prompt. The second one must
restore the first one's checkpoint and give the same first token as a cold run (paddock must be closed)."""
import os, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "py"))
import q4server, q4sched  # noqa: E402

MODEL = r"C:\Users\silve\models\qwen4\gguf\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
os.environ["Q4E_OVERRIDE"] = r"C:\Users\silve\models\qwen4\sc117\sc117-overlay-IQ4_XS.gguf"
e = q4server.Engine(os.path.join(HERE, "..", "..", "bin", "q4e.dll"), MODEL, 32768, 0,
                    os.path.join(HERE, "..", "..", "work", "route_stats.bin"), 0, verbose=False)
tok = q4server.q4tok.Q4Tokenizer(MODEL)
e.cache = q4sched.StateCache(tempfile.mkdtemp(prefix="q4ckpt"), 2 << 30)
e.cache.tag = "test"
e.turn_end, e.newline_ids = tok.im_end, set(tok.encode("\n"))
system = "Sei un assistente. Regole:\n" + "".join("%d. Rispondi sempre in italiano, in modo preciso e breve, citando le fonti.\n" % i for i in range(60))
chat = lambda q: tok.encode("<|im_start|>system\n" + system + "<|im_end|>\n<|im_start|>user\n" + q + "<|im_end|>\n<|im_start|>assistant\n")
smp = (0.0, 1.0, 1, 1)
a, b = chat("Quanto fa 2+2?"), chat("Qual è la capitale della Francia?")
t = time.time(); na, fa = e.prefill(a, smp); ta = time.time() - t
print("chat A: %d token, letti %d, %.1f s, voci in cache %d" % (len(a), fa, ta, len(e.cache.entries)))
t = time.time(); nb, fb = e.prefill(b, smp); tb = time.time() - t
print("chat B: %d token, letti %d, ripristinati %d, %.1f s" % (len(b), fb, e.restored, tb))
e.lib.q4e_api_reset(e.e); e.hist = []; c = e.cache; e.cache = None
nb0, _ = e.prefill(b, smp)
print("primo token di B: con checkpoint %d, a freddo %d -> %s" % (nb, nb0, "uguale" if nb == nb0 else "DIVERSO"))
e.cache = c
t = time.time(); na2, fa2 = e.prefill(a, smp); print("chat A di nuovo: letti %d, ripristinati %d, %.1f s, primo token %s" %
                                                     (fa2, e.restored, time.time() - t, "uguale" if na2 == na else "DIVERSO"))
