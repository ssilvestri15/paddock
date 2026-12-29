"""Voice input for the GUI: Whisper on the CPU (int8), in a child process.

The server starts the child the first time someone speaks and stops it after a while without use, so the model
(about 2 GB of RAM) is not held while the engine works on its own. The GPU is left to the engine.

The child reads one JSON request per line on stdin ({"path": audio file, "language": "it" or "", "mode": "" or
"live" or "phrase"}) and writes one JSON line per answer ({"text": ..., "seconds": ...} or {"error": ...}).

Live dictation: Whisper's encoder always hears a 30 s window, about 5 s of CPU however short the audio. For the
GUI's live text the window is cut to the audio heard (mode "live": the audio plus 1.5 s; "phrase", a phrase the
user ended with a pause: at least 8 s), which brings one update to about a second. The shorter window makes
Whisper repeat itself at the end, so the tokens are capped by the length of the audio and repeats are cut.
"""
import glob, json, os, re, subprocess, sys, tempfile, threading, time

DEFAULT_MODEL = "openai/whisper-large-v3-turbo"
IDLE_STOP = 600          # seconds without use before the child exits and frees its memory


def resolve(model):
    """A local folder for model: the folder itself, or its snapshot in the Hugging Face cache. None if missing
    (the server never downloads it)."""
    if model and os.path.isdir(model):
        return model
    home = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
    hits = glob.glob(os.path.join(home, "models--" + model.replace("/", "--"), "snapshots", "*", "model.safetensors"))
    return os.path.dirname(max(hits, key=os.path.getmtime)) if hits else None


class Voice:
    def __init__(self, model=DEFAULT_MODEL, threads=0):
        self.model = model
        self.path = resolve(model)
        self.threads = threads
        self.proc = None
        self.lock = threading.Lock()
        self.last = 0.0
        self.state = "off"           # off, loading, ready
        threading.Thread(target=self._reaper, daemon=True).start()

    def info(self):
        return {"available": bool(self.path), "model": self.model.split("/")[-1], "state": self.state}

    def _start(self):
        self.state = "loading"
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        self.proc = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--serve", self.path,
                                      str(self.threads)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, encoding="utf-8", creationflags=flags)
        line = self.proc.stdout.readline()          # {"ready": true} once the model is in memory
        if not line or not json.loads(line).get("ready"):
            self._stop()
            raise RuntimeError("il modello di trascrizione non si è avviato")
        self.state = "ready"

    def _stop(self):
        p, self.proc, self.state = self.proc, None, "off"
        if p and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(5)
            except Exception:  # noqa: BLE001
                p.kill()

    def _reaper(self):
        while True:
            time.sleep(30)
            with self.lock:
                if self.proc and time.time() - self.last > IDLE_STOP:
                    self._stop()

    def warm(self):
        """Loads the model in the background (the GUI calls this when the microphone starts)."""
        def go():
            with self.lock:
                if self.path and not (self.proc and self.proc.poll() is None):
                    try:
                        self._start()
                    except Exception:  # noqa: BLE001
                        pass
                self.last = time.time()
        threading.Thread(target=go, daemon=True).start()

    def transcribe(self, audio, language="it", mode=""):
        if not self.path:
            raise RuntimeError("manca il modello di trascrizione %s" % self.model)
        fd, tmp = tempfile.mkstemp(suffix=".audio")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(audio)
            with self.lock:
                if not (self.proc and self.proc.poll() is None):
                    self._start()
                self.last = time.time()
                self.proc.stdin.write(json.dumps({"path": tmp, "language": language, "mode": mode}) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
                self.last = time.time()
            if not line:
                self._stop()
                raise RuntimeError("il processo di trascrizione si è chiuso")
            d = json.loads(line)
            if "error" in d:
                raise RuntimeError(d["error"])
            return d
        finally:
            os.remove(tmp)


# ---------- child process ----------
def _load_audio(path):
    import av, numpy as np
    with av.open(path) as f:
        rs = av.AudioResampler(format="flt", layout="mono", rate=16000)
        out = []
        for frame in f.decode(audio=0):
            for r in rs.resample(frame):
                out.append(r.to_ndarray().reshape(-1))
        for r in rs.resample(None):
            out.append(r.to_ndarray().reshape(-1))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)


def _cut_repeats(t):
    """Text without the loop a short window makes Whisper fall into: a run of the same word, or the start again."""
    t = re.sub(r"\b(\w+)(?:[\s,.;:!?]+\1\b){2,}", r"\1", t, flags=re.I)
    t = re.sub(r"(\b\w.{5,}?)(?:[\s,.;:!?]+\1){2,}(?=\W|$)", r"\1", t, flags=re.I | re.S)    # a fragment said again and again
    k = min(18, len(t) // 2)
    if k >= 6:
        i = t.lower().find(t[:k].lower(), k)
        if i > 0:
            t = t[:i].rstrip(" ,;")
    return t.strip()


def serve(path, threads):
    # torchaudio is not needed (PyAV decodes the audio), and an install that does not match torch breaks the
    # import of transformers: hide it.
    sys.modules["torchaudio"] = None
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    torch.set_num_threads(threads or max(1, min(16, (os.cpu_count() or 8) - 4)))
    proc = WhisperProcessor.from_pretrained(path)
    model = WhisperForConditionalGeneration.from_pretrained(path, torch_dtype=torch.float32,
                                                            attn_implementation="sdpa").eval()
    # int8 weights for the linear layers: about twice as fast on the CPU, same transcripts in our tests
    model = torch.ao.quantization.quantize_dynamic(model, {torch.nn.Linear}, dtype=torch.qint8)
    from transformers.modeling_outputs import BaseModelOutput
    import numpy as np
    enc = model.model.encoder
    full_pos, full_n = enc.embed_positions.weight.data, enc.config.max_source_positions

    def window(n):         # the encoder's window, in positions (1 = 20 ms): its check and its position table follow
        enc.config.max_source_positions = n
        enc.embed_positions.weight.data = full_pos[:n]
        enc.embed_positions.num_embeddings = n

    def short(wav, lang, mode):
        sec = len(wav) / 16000
        total = sec + 1.5 if mode == "live" else max(sec + 2.0, 8.0)
        wav = np.concatenate([wav, np.zeros(int(16000 * total) - len(wav), dtype=np.float32)])
        n = min(full_n, len(wav) // 320)
        feats = proc(wav, sampling_rate=16000, return_tensors="pt").input_features[:, :, :2 * n]
        try:
            window(n)
            with torch.inference_mode():
                hid = enc(feats).last_hidden_state
                ids = model.generate(encoder_outputs=BaseModelOutput(last_hidden_state=hid), language=lang or None,
                                     task="transcribe", max_new_tokens=int(8 * sec) + 8)
        finally:
            window(full_n)
        return _cut_repeats(proc.batch_decode(ids, skip_special_tokens=True)[0])

    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        try:
            req = json.loads(line)
            t0 = time.time()
            wav = _load_audio(req["path"])
            if len(wav) < 1600:
                print(json.dumps({"text": "", "seconds": 0, "audio": 0}), flush=True)
                continue
            if req.get("mode") in ("live", "phrase") and len(wav) <= 26 * 16000:
                text = short(wav, req.get("language"), req["mode"])
                print(json.dumps({"text": text, "seconds": round(time.time() - t0, 2),
                                  "audio": round(len(wav) / 16000, 1)}, ensure_ascii=False), flush=True)
                continue
            texts = []
            for i in range(0, len(wav), 30 * 16000):          # Whisper hears 30 s at a time
                feats = proc(wav[i:i + 30 * 16000], sampling_rate=16000, return_tensors="pt").input_features
                with torch.inference_mode():
                    ids = model.generate(feats, language=req.get("language") or None, task="transcribe",
                                         max_new_tokens=440)
                texts.append(proc.batch_decode(ids, skip_special_tokens=True)[0].strip())
            print(json.dumps({"text": " ".join(t for t in texts if t), "seconds": round(time.time() - t0, 2),
                              "audio": round(len(wav) / 16000, 1)}, ensure_ascii=False), flush=True)
        except Exception as ex:  # noqa: BLE001
            print(json.dumps({"error": "%s: %s" % (type(ex).__name__, ex)}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--serve":
        serve(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:        # a quick test: python q4voice.py file.wav
        v = Voice()
        print(v.transcribe(open(sys.argv[1], "rb").read()))
