"""OpenAI-compatible HTTP server for the q4e hybrid engine (bin/q4e.dll).

    python py/q4server.py -m MODEL.gguf [--port 8080] [--expert-stats work/route_stats.bin]

Endpoints: GET /v1/models, POST /v1/chat/completions, POST /v1/completions (both with "stream").
GUI: http://HOST:PORT/ -- chat, a ds4-style agent with subagents and Windows tools, and a team mode
(py/ui/index.html, py/q4agent.py, py/q4wintools.py, /api/*).
One engine, requests served one at a time. The token history of the last request is kept: a new
prompt that extends it (the usual multi-turn chat) only feeds the new tokens.
"""
import argparse, urllib.parse, codecs, re, ctypes, json, os, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import q4tok  # noqa: E402
import q4agent, q4sched  # noqa: E402

import jinja2  # noqa: E402


def _prefix_tail(s, pat):
    """Length of the longest suffix of s that is a proper prefix of pat."""
    for k in range(min(len(pat) - 1, len(s)), 0, -1):
        if s.endswith(pat[:k]):
            return k
    return 0


class Engine:
    def __init__(self, dll, model, ctx, threads, expert_stats, vram_reserve_mb, verbose=True):
        os.add_dll_directory(os.path.dirname(os.path.abspath(dll)))
        self.lib = ctypes.CDLL(os.path.abspath(dll))
        L = self.lib
        L.q4e_api_new.restype = ctypes.c_void_p
        L.q4e_api_new.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_int]
        for f in ("q4e_api_free", "q4e_api_reset"):
            getattr(L, f).argtypes = [ctypes.c_void_p]
        L.q4e_api_pos.argtypes = [ctypes.c_void_p]; L.q4e_api_pos.restype = ctypes.c_uint32
        L.q4e_api_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
                                   ctypes.POINTER(ctypes.c_float)]
        L.q4e_api_step.restype = ctypes.c_int32
        L.q4e_api_feed.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_float,
                                   ctypes.c_uint32, ctypes.c_uint32]
        L.q4e_api_feed.restype = ctypes.c_int32
        L.q4e_api_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        L.q4e_api_step_spec.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32,
                                        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
        L.q4e_api_step_spec.restype = ctypes.c_int
        L.q4e_api_mtp.argtypes = [ctypes.c_void_p]; L.q4e_api_mtp.restype = ctypes.c_int
        q4sched.bind_state_api(L)
        self.e = L.q4e_api_new(model.encode(), ctx, threads, (expert_stats or "").encode(), vram_reserve_mb, 1 if verbose else 0)
        if not self.e:
            raise RuntimeError("engine creation failed")
        self.ctx = ctx
        self.hist = []          # tokens fed so far
        self.pending = []       # MTP: token sampled ahead (its predecessor is already fed and in hist)
        self.mtp = bool(L.q4e_api_mtp(self.e))
        self.lock = threading.Lock()
        self.cache = None         # q4sched.StateCache: sequence states of other conversations
        self.restored = 0         # tokens the last prefill took from the cache instead of feeding them

    def pos(self):
        return self.lib.q4e_api_pos(self.e)

    def stats(self):
        a = (ctypes.c_double * 9)()
        self.lib.q4e_api_stats(self.e, a)
        return list(a)

    def prefill(self, tokens, smp, cancel=None):
        """Brings the engine to the state after `tokens`; returns the next sampled token.
        Feeds only what the engine does not hold yet: the tokens after its current sequence when that is a prefix,
        otherwise the current sequence is saved to the state cache and the longest cached prefix is restored."""
        if self.e is None:
            raise RuntimeError("the engine was reloaded")
        h = self.hist
        extends = len(h) < len(tokens) and tokens[:len(h)] == h
        self.restored = 0
        ent = self.cache.best(tokens, len(h) if extends else 0) if self.cache else None
        if ent is not None and not extends:
            self.cache.save(self)             # swap the current conversation out
        self.pending = []
        if ent is not None and self.cache.load(self, ent):
            self.restored = ent["n"]
            new = tokens[ent["n"]:]
        elif extends and self.hist == h:
            new = tokens[len(h):]
        else:
            if self.cache and len(h) and not extends:
                self.cache.save(self)
            self.lib.q4e_api_reset(self.e)
            self.hist = []
            new = tokens
        if cancel is None:
            arr = (ctypes.c_int32 * len(new))(*new)
            nxt = self.lib.q4e_api_feed(self.e, arr, len(new), *smp)
            self.hist = list(tokens)
            return nxt, len(new)
        # background work: feed in blocks, so that interactive work waiting behind it can preempt it
        base, nxt = len(tokens) - len(new), None
        for i in range(0, len(new), self.PREEMPT_CHUNK):
            if cancel.is_set():
                self.hist = list(tokens[:base + i])
                return None, i
            part = new[i:i + self.PREEMPT_CHUNK]
            arr = (ctypes.c_int32 * len(part))(*part)
            nxt = self.lib.q4e_api_feed(self.e, arr, len(part), *smp)
        self.hist = list(tokens)
        return nxt, len(new)

    PREEMPT_CHUNK = 512

    def step(self, tok, smp):
        if self.pending:                      # MTP: already fed, already sampled
            return self.pending.pop(0)
        if self.mtp:
            out = (ctypes.c_int32 * 2)(); pr = (ctypes.c_float * 2)()
            n = self.lib.q4e_api_step_spec(self.e, tok, smp[0], smp[1], smp[2], smp[3], out, pr)
            self.hist.append(tok)
            if n == 2:
                self.hist.append(out[0])
                self.pending = [out[1]]
            return out[0]
        p = ctypes.c_float()
        nxt = self.lib.q4e_api_step(self.e, tok, smp[0], smp[1], smp[2], smp[3], ctypes.byref(p))
        self.hist.append(tok)
        return nxt


class Server:
    def __init__(self, args):
        self.args = args
        self.tok = q4tok.Q4Tokenizer(args.model)
        env = jinja2.Environment(trim_blocks=False, lstrip_blocks=False, keep_trailing_newline=True)

        def raise_exception(msg):
            raise ValueError(msg)
        env.globals["raise_exception"] = raise_exception
        env.filters["tojson"] = lambda v, indent=None, ensure_ascii=False: json.dumps(v, indent=indent, ensure_ascii=ensure_ascii)
        # HF's {% generation %} blocks only mark assistant tokens for training masks
        tpl = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", self.tok.chat_template)
        self.template = env.from_string(tpl)
        self.variant = args.variant if args.uncensored else "normal"
        self._set_override_env(self.variant)
        self.sched = q4sched.Scheduler()
        self.cache = q4sched.StateCache(args.kv_cache, int(args.kv_cache_gb * (1 << 30))) if args.kv_cache_gb > 0 else None
        self.engine = self._new_engine()
        self.stop_ids = {self.tok.eos, self.tok.im_end, self.tok.endoftext}
        self.model_name = args.name or os.path.basename(args.model).split("-0000")[0]
        self.agent = q4agent.Agent(self, args.workspace, args.sessions, args.mcp_config, args.skills or ())
        self.agent.idle_compact, self.agent.idle_after = args.idle_compact > 0, args.idle_compact

    def _new_engine(self):
        a = self.args
        e = Engine(a.dll, a.model, a.ctx, a.threads, a.expert_stats, a.vram_reserve)
        if self.cache:            # states are valid only for the same weights and context size
            self.cache.tag = "%s|%s|%s|%d|mtp%d" % (os.path.basename(a.model), self.variant, a.override or "", a.ctx, e.mtp)
            e.cache = self.cache
        return e

    def _set_override_env(self, variant):
        """The engine reads Q4E_OVERRIDE when it loads: --override always, plus --uncensored in that variant."""
        parts = [p for p in (self.args.override, self.args.uncensored if variant == "uncensored" else None) if p]
        if parts:
            os.environ["Q4E_OVERRIDE"] = ";".join(parts)
        else:
            os.environ.pop("Q4E_OVERRIDE", None)

    def set_variant(self, variant):
        """Reloads the engine with or without the uncensored overlay (tensors are replaced at load time)."""
        if variant == self.variant:
            return
        old = self.engine
        with self.sched.use(q4sched.INTERACTIVE, "cambio variante"), old.lock:
            if self.cache:
                self.cache.save(old)
            old.lib.q4e_api_free(old.e)
            old.e = None
            prev = self.variant
            self.variant = variant
            self._set_override_env(variant)
            try:
                self.engine = self._new_engine()
            except Exception:
                self.variant = prev
                self._set_override_env(prev)      # put the previous variant back
                self.engine = self._new_engine()
                raise

    def render(self, req):
        kw = {"messages": req["messages"], "add_generation_prompt": True}
        if req.get("tools"):
            kw["tools"] = req["tools"]
        eff = req.get("reasoning_effort")
        if eff is None and isinstance(req.get("reasoning"), dict):
            eff = req["reasoning"].get("effort")
        if eff in ("minimal", "none"):
            eff = "off"
        if eff == "medium":
            eff = "high"
        if eff is not None:
            kw["reasoning_effort"] = eff
        ctk = req.get("chat_template_kwargs") or {}
        kw.update(ctk)
        return self.template.render(**kw)

    def generate(self, prompt_ids, req, emit):
        """Runs one generation; emit(kind, text) gets 'reasoning'/'content' deltas. Returns (finish, n_prompt, n_gen, timings)."""
        e = self.engine
        temp = float(req.get("temperature", 0.7) if req.get("temperature") is not None else 0.7)
        top_p = float(req.get("top_p", 0.95) if req.get("top_p") is not None else 0.95)
        top_k = int(req.get("top_k", 40) or 0)
        seed = int(req.get("seed", int(time.time() * 1000) & 0x7FFFFFFF) or 0)
        smp = (temp, top_p, min(top_k, 256), seed)
        max_new = int(req.get("max_tokens") or req.get("max_completion_tokens") or 4096)
        max_new = max(1, min(max_new, self.args.ctx - len(prompt_ids) - 1))
        if len(prompt_ids) >= self.args.ctx - 1:
            raise ValueError(f"prompt of {len(prompt_ids)} tokens does not fit the context of {self.args.ctx}")
        stops = req.get("stop") or []
        if isinstance(stops, str):
            stops = [stops]
        thinking = req.get("_thinking", False)
        t0 = time.time()
        nxt, fed = e.prefill(prompt_ids, smp)
        t1 = time.time()
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        text = ""         # output of the current section, for stop strings
        n = 0
        finish = "length"
        pending = ""      # text held back while it could be the start of a stop string / </think>
        mode = "reasoning" if thinking else "content"

        def flush(s, final=False):
            nonlocal pending, mode, text, finish
            pending += s
            while True:
                if mode == "reasoning":
                    i = pending.find("</think>")
                    if i >= 0:
                        if i:
                            emit("reasoning", pending[:i])
                        pending = pending[i + len("</think>"):].lstrip("\n")
                        mode = "content"
                        continue
                    hold = 0 if final else _prefix_tail(pending, "</think>")
                    out = pending[:len(pending) - hold]
                    if out:
                        emit("reasoning", out)
                        pending = pending[len(out):]
                    return False
                # content: stop strings
                text_now = text + pending
                for s_ in stops:
                    k = text_now.find(s_)
                    if k >= 0:
                        cut = k - len(text)
                        if cut > 0:
                            emit("content", pending[:cut])
                        pending = ""
                        finish = "stop"
                        return True
                hold = 0 if final else min(len(pending), max([_prefix_tail(text_now, s_) for s_ in stops] + [0]))
                out = pending[:len(pending) - hold]
                if out:
                    emit("content", out)
                    text += out
                    pending = pending[len(out):]
                return False

        while n < max_new:
            if nxt in self.stop_ids:
                finish = "stop"
                break
            piece = dec.decode(self.tok.token_bytes(nxt))
            n += 1
            if flush(piece):
                break
            nxt = e.step(nxt, smp)
        else:
            pass
        flush(dec.decode(b"", final=True), final=True)
        t2 = time.time()
        return finish, fed, n, (t1 - t0, t2 - t1)


def make_handler(srv):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            if srv.args.verbose:
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % a))

        def _json(self, code, obj):
            b = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(b)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _sse_open(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

        def _sse(self, obj):
            data = ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()

        def _static(self, name, ctype):
            fp = os.path.join(HERE, "ui", name)
            if not os.path.isfile(fp):
                return self._json(404, {"error": {"message": "not found"}})
            with open(fp, "rb") as f:
                b = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._static("index.html", "text/html; charset=utf-8")
            if p == "/api/info":
                return self._json(200, dict(srv.agent.info(), **{
                    "model": srv.model_name, "ctx": srv.args.ctx, "mtp": srv.engine.mtp,
                    "override": srv.args.override, "workspace": srv.agent.workspace,
                    "variant": srv.variant, "uncensored_available": bool(srv.args.uncensored),
                    "sched": srv.sched.status(), "kv_cache": srv.cache.info() if srv.cache else None}))
            if p == "/api/events":
                q = urllib.parse.parse_qs(self.path.partition("?")[2])
                sid = (q.get("session") or [""])[0]
                start = int((q.get("from") or ["0"])[0] or 0)
                r = srv.agent.runs.get(sid)
                self._sse_open()
                try:
                    if r is not None:
                        for d in r.follow(start):
                            if d is None:
                                self.wfile.write(b"3\r\n:\n\n\r\n")       # chunk with an SSE comment: keep-alive
                                self.wfile.flush()
                            else:
                                self._sse(d)
                    self._sse({"type": "end"})
                    self.wfile.write(b"0\r\n\r\n"); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass
                return
            if p == "/api/sessions":
                return self._json(200, {"sessions": srv.agent.list()})
            if p.startswith("/api/sessions/"):
                s = srv.agent.get(p.rsplit("/", 1)[1])
                if not s:
                    return self._json(404, {"error": {"message": "no such session"}})
                return self._json(200, srv.agent.session_json(s))
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                return self._json(200, {"object": "list", "data": [{"id": srv.model_name, "object": "model", "owned_by": "q4e"}]})
            if self.path.rstrip("/") == "/health":
                return self._json(200, {"status": "ok"})
            if self.path.rstrip("/") == "/stats":
                s = srv.engine.stats()
                return self._json(200, {"tokens": s[0], "ms_per_token": 1e3 * s[1] / max(s[0], 1),
                                        "vram_expert_hits": s[6] / max(s[5], 1)})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n) or b"{}")
            except Exception as ex:  # noqa: BLE001
                return self._json(400, {"error": {"message": f"bad JSON: {ex}"}})
            path = self.path.rstrip("/")
            if path.startswith("/api/"):
                return self._api(path, req)
            chat = path in ("/v1/chat/completions", "/chat/completions")
            if not chat and path not in ("/v1/completions", "/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                if chat:
                    prompt = srv.render(req)
                    req["_thinking"] = prompt.endswith("<think>")
                else:
                    prompt = req.get("prompt", "")
                    if isinstance(prompt, list):
                        prompt = prompt[0] if prompt else ""
                ids = srv.tok.encode(prompt)
            except Exception as ex:  # noqa: BLE001
                return self._json(400, {"error": {"message": str(ex)}})
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(req.get("stream"))
            with srv.sched.use(q4sched.INTERACTIVE, "API"), srv.engine.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()

                    def sse(obj):
                        data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False)) + "\n\n").encode()
                        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                        self.wfile.flush()

                    def chunk(delta, finish=None):
                        if chat:
                            return {"id": rid, "object": "chat.completion.chunk", "created": created, "model": srv.model_name,
                                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        return {"id": rid, "object": "text_completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "text": delta.get("content", ""), "finish_reason": finish}]}
                    if chat:
                        sse(chunk({"role": "assistant", "content": ""}))

                    def emit(kind, s):
                        sse(chunk({"reasoning_content": s} if kind == "reasoning" else {"content": s}))
                    try:
                        finish, fed, ng, tm = srv.generate(ids, req, emit)
                    except (BrokenPipeError, ConnectionResetError):
                        return
                    except ValueError as ex:
                        sse({"error": {"message": str(ex)}}); sse("[DONE]"); self.wfile.write(b"0\r\n\r\n"); return
                    last = chunk({}, finish)
                    last["usage"] = {"prompt_tokens": len(ids), "completion_tokens": ng, "total_tokens": len(ids) + ng}
                    sse(last)
                    sse("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    self.wfile.flush()
                else:
                    parts = {"reasoning": [], "content": []}
                    try:
                        finish, fed, ng, tm = srv.generate(ids, req, lambda k, s: parts[k].append(s))
                    except ValueError as ex:
                        return self._json(400, {"error": {"message": str(ex)}})
                    content = "".join(parts["content"])
                    usage = {"prompt_tokens": len(ids), "completion_tokens": ng, "total_tokens": len(ids) + ng}
                    timing = {"prompt_fed": fed, "prompt_s": round(tm[0], 3), "gen_s": round(tm[1], 3),
                              "gen_tok_s": round(ng / tm[1], 2) if tm[1] > 0 else None}
                    if chat:
                        msg = {"role": "assistant", "content": content}
                        if parts["reasoning"]:
                            msg["reasoning_content"] = "".join(parts["reasoning"])
                        body = {"id": rid, "object": "chat.completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "message": msg, "finish_reason": finish}], "usage": usage, "timings": timing}
                    else:
                        body = {"id": rid, "object": "text_completion", "created": created, "model": srv.model_name,
                                "choices": [{"index": 0, "text": content, "finish_reason": finish}], "usage": usage, "timings": timing}
                    self._json(200, body)
        def _api(self, path, req):
            ag = srv.agent
            if path == "/api/approve":
                return self._json(200, {"ok": ag.approve(str(req.get("id", "")), req.get("allow"))})
            if path == "/api/stop":
                return self._json(200, {"ok": ag.stop(str(req.get("session", "")))})
            if path == "/api/delete":
                ag.delete(str(req.get("id", "")))
                return self._json(200, {"ok": True})
            if path == "/api/variant":
                v = req.get("variant")
                if v not in ("normal", "uncensored"):
                    return self._json(400, {"error": {"message": "variant must be normal or uncensored"}})
                if v == "uncensored" and not srv.args.uncensored:
                    return self._json(400, {"error": {"message": "nessun overlay uncensored: avvia il server con --uncensored FILE"}})
                try:
                    t0 = time.time()
                    srv.set_variant(v)        # waits its turn in the scheduler queue
                    return self._json(200, {"ok": True, "variant": srv.variant, "seconds": round(time.time() - t0, 1)})
                except Exception as ex:  # noqa: BLE001
                    return self._json(500, {"error": {"message": "%s: %s" % (type(ex).__name__, ex)}})
            if path == "/api/idle_compact":
                ag.idle_compact = bool(req.get("on"))
                return self._json(200, {"ok": True, "on": ag.idle_compact})
            if path != "/api/send":
                return self._json(404, {"error": {"message": "not found"}})
            msg = str(req.get("message", "")).strip()
            if not msg:
                return self._json(400, {"error": {"message": "empty message"}})
            sid = req.get("session")
            s = ag.get(sid) if sid else None
            if s is None:
                mode = req.get("mode") if req.get("mode") in ("agent", "team") else "chat"
                effort = req.get("effort") if req.get("effort") in ("off", "low", "high", "xhigh") else "off"
                ws = req.get("workspace") or ag.workspace
                if not os.path.isdir(ws):
                    return self._json(400, {"error": {"message": "la cartella di lavoro non esiste: " + ws}})
                s = q4agent.Session(mode, effort, os.path.abspath(ws))
            try:
                ag.start(s, msg, auto_approve=bool(req.get("auto_approve")),
                         temperature=float(req.get("temperature", 0.6)), max_tokens=int(req.get("max_tokens", 4096)))
            except ValueError as ex:
                return self._json(409, {"error": {"message": str(ex)}})
            return self._json(200, {"session": s.id, "mode": s.mode, "effort": s.effort, "workspace": s.workspace,
                                    "title": s.title})
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-m", "--model", required=True)
    ap.add_argument("--dll", default=os.path.join(HERE, "..", "bin", "q4e.dll"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--expert-stats", default=os.path.join(HERE, "..", "work", "route_stats.bin"))
    ap.add_argument("--vram-reserve", type=int, default=0, help="MB of VRAM left free after the expert cache (0: 640)")
    ap.add_argument("--override", default=None, help="overlay GGUF(s) replacing same-named tensors (';'-separated), e.g. an uncensored variant from gguf_overlay.py")
    ap.add_argument("--mtp", action="store_true", help="MTP speculative decoding (same output; faster only where drafts are cheap)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--workspace", default=os.getcwd(), help="default folder of the GUI agent's tools")
    ap.add_argument("--sessions", default=os.path.join(os.path.expanduser("~"), ".paddock", "sessions"),
                    help="where GUI chats are saved")
    ap.add_argument("--uncensored", default=None,
                    help="overlay GGUF of an uncensored variant: the GUI can switch between normal and uncensored "
                         "(the model is reloaded, about a minute)")
    ap.add_argument("--variant", choices=("normal", "uncensored"), default="normal",
                    help="variant loaded at start, when --uncensored is given")
    ap.add_argument("--mcp-config", default=os.path.join(os.path.expanduser("~"), ".paddock", "mcp.json"),
                    help="MCP servers for the agent, in Claude Desktop's format ({\"mcpServers\": {...}})")
    ap.add_argument("--skills", action="append",
                    help="extra folder of skills (folders with a SKILL.md); repeatable. Always searched: "
                         "<workspace>/.paddock/skills and ~/.paddock/skills")
    ap.add_argument("--kv-cache", default=os.path.join(os.path.expanduser("~"), ".paddock", "kv"),
                    help="folder of the engine state cache: conversations the engine switches away from are saved "
                         "here and restored instead of being read again")
    ap.add_argument("--kv-cache-gb", type=float, default=6.0, help="size limit of the state cache (0 turns it off)")
    ap.add_argument("--idle-compact", type=float, default=120,
                    help="seconds without engine work after which big chats are compacted in the background (0: never)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    if args.mtp:
        os.environ["Q4E_MTP"] = "1"
    if args.expert_stats and not os.path.exists(args.expert_stats):
        args.expert_stats = None
    srv = Server(args)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(srv))
    print(f"q4server: {srv.model_name} on http://{args.host}:{args.port}/v1", flush=True)
    print(f"q4server: GUI on http://{args.host}:{args.port}/  (agent workspace: {srv.agent.workspace})", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
