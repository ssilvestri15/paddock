"""Mistral 5 Nano (NemoChonk-Nano-95B-A7B) behind q4server's Engine interface.

The server and the agent speak Qwen4's chat format and Qwen4's token ids everywhere (templates, tool calls, stop ids,
reasoning tags). This adapter keeps that: it receives Qwen4 token ids, renders the conversation they spell in Nano's
own format (mistral-common v15: [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS], [INST], [THINK],
[TOOL_CALLS]name[ARGS]{json}, [TOOL_RESULTS], </s>), runs engine/nano's paged engine, and turns what Nano writes back
into Qwen4 text and ids (</think>, <tool_call><function=...>..., <|im_end|>).

Nano's state is recurrent (GDP layers) and cannot be rewound, so the adapter keeps snapshots of the state at the
start of its last generations: a new request resumes from the longest one its tokens still match.
"""
import codecs, json, os, re, sys, threading, time, traceback

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
NANO = os.path.join(HERE, "..", "nano")
sys.path.insert(0, NANO)
os.environ.setdefault("NANO_CORES", "3")                   # the CPU experts on the P cores and their second threads
# the whole trunk in e2m1 with a bf16 scale per 32 (GEMV against int8 x, dp4a), w2 included: 1.0662 bit/byte
# against 1.0687 with w2 in FP8 (eval_bpb.py), and ~0.9 ms less GPU per token
os.environ.setdefault("GRID", "fp4")
os.environ.setdefault("TRUNK4", "all")
os.environ.setdefault("TRUNK4X", "none")
NANO_POS = int(os.environ.get("NANO_POS", "131072"))        # positions of the attention caches (bf16, 11.5 KB each:
                                                            # 1.41 GB; the experts kept in VRAM make room for them)
NANO_ROOM = 256                                             # positions kept free at the end of the caches
# Mistral recommends min-p 0.005; ds4 uses 0.05 on Nano, which cuts the stray words in other languages
NANO_MIN_P = float(os.environ.get("NANO_MIN_P", "0.05"))
import nano_ref as R, nano_gen as G, nano_graph as NG      # noqa: E402
import nano_one as NO                                       # noqa: E402

import nano_vis                                             # noqa: E402
import q4agent, q4images, q4sched                                     # noqa: E402

BLOCK = re.compile(r"<\|im_start\|>(\w+)\n(.*?)(<\|im_end\|>\n?|$)", re.S)
TOOLS = re.compile(r"\n*# Tools\n\nYou may call one or more functions.*?<tools>\n(.*?)</tools>\n\nIf you choose to call a "
                   r"function, use exactly this format:\n<tool_call>\n<function=\{function-name\}>\n<parameter=\{parameter-name\}>"
                   r"\n\{parameter-value\}\n</parameter>\n</function>\n</tool_call>", re.S)
EFFORT = re.compile(r"^Reasoning effort is set to (\w+)\.")
CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)


_BLOCKED0 = {k: set(v) for k, v in R.BLOCKED.items()}    # the default block, put back after the uncensored variant


def _guard(f):
    """An error of the engine: when it broke the CUDA context (on Windows a launch can fail with "out of memory" with
    GBs free, and then everything fails), it becomes GpuLost and the server starts a new process."""
    def g(self, *a, **k):
        if self.dead:
            raise q4sched.GpuLost(self.dead)
        try:
            return f(self, *a, **k)
        except Exception as ex:
            if self.gpu_ok():
                raise
            self.dead = "%s: %s" % (type(ex).__name__, str(ex).split("\n")[0])
            print("nano: la scheda video non risponde più\n" + traceback.format_exc(), flush=True)
            if self.on_dead:
                self.on_dead()
            raise q4sched.GpuLost(self.dead) from ex
    return g


class NanoEngine:
    MAX_SNAPS = 3
    dead = ""                   # why the GPU context is lost, once it is
    on_dead = None              # called then, once
    always_thinks = True        # with an effort set, it reasons even in a turn opened with empty reasoning

    def __init__(self, nano_dir, qtok, ram_gb=15.5, gpu_experts=0, verbose=True, edit=None, states=None, images=None):
        self.qtok = qtok
        # edit: the abliteration of NemoChonk-Nano-95B-A7B-Uncensored (abliteration_edit.safetensors), applied to the
        # residual writers at load (nano_fast._edit_map). It was made on the model as released, so no expert is
        # blocked with it; without it the default block (BLOCK_EXPERTS) is back
        if edit:
            os.environ["NANO_EDIT"] = edit
            R.BLOCKED.clear()
        else:
            os.environ.pop("NANO_EDIT", None)
            R.BLOCKED.clear(); R.BLOCKED.update(_BLOCKED0)
        self.tk = R.Tekken(os.path.join(nano_dir, "tekken.json"))
        sp = self.tk.special
        self.S = sp
        self._bpe_cache = {}
        # DS4's expert recipe (convert_m.py: up MXFP4 as released, down q2k with imatrix) when converted, decoded with one
        # CUDA graph per token (nano_one.Fused); else the official files through the older engine
        mexp = os.path.join(os.path.dirname(os.path.abspath(nano_dir)), "nano_m")
        if os.path.exists(os.path.join(mexp, "experts_m.json")):
            torch.set_num_threads(1)         # torch's CPU ops are tiny here: its thread pool only competes with the experts'
            self.g = NO.Fused(nano_dir, max_pos=NANO_POS, threads=12, mexp=mexp)
            # experts in VRAM (--nano-gpu-experts, 32 per layer by default): the exact output head lives in mapped host
            # memory, which leaves room for them next to the attention caches
        else:
            self.g = NG.Graphed(nano_dir, max_pos=NANO_POS)
        msg = self.g.prepare(gpu_experts=gpu_experts, ram_gb=ram_gb)
        if hasattr(self.g.lib, "nano_set_skip"):
            self.g.lib.nano_set_skip(7)      # the three lowest-ranked experts are not waited for when still on the disk
        if verbose:
            print("nano: " + msg, flush=True)
            if edit:
                print("nano: variante uncensored, %d matrici modificate (%s)" % (getattr(self.g, "edited", 0), os.path.basename(edit)), flush=True)
            nb = sum(map(len, R.BLOCKED.values()))
            print("nano: %d esperti bloccati su %d layer (BLOCK_EXPERTS)" % (nb, len(R.BLOCKED)) if nb else
                  "nano: nessun esperto bloccato", flush=True)
        self.images = images      # q4images.Images: the pictures the prompts name
        self.img_sha = {}         # key in the ids of a picture's positions -> its digits
        if images is not None:
            with open(os.path.join(nano_dir, "params.json"), encoding="utf-8") as f:
                self.eye = nano_vis.Vision(nano_dir, self.g.w, json.load(f)["vision_encoder"])
            self.image_tokens = self._image_tokens       # its presence says that this engine sees
        self.ctx = self.g.max_pos
        self.hist = []            # Qwen ids, as q4server's Engine keeps them
        self.pending = []         # Qwen ids translated from Nano's output, not handed out yet
        self.nhist = []           # Nano ids fed to the engine
        self.snaps = []           # (Nano ids, state) at the start of recent generations
        self.lock = threading.Lock()
        self.mtp, self.par, self.cache, self.e, self.lib = False, None, None, self, None
        self.restored = 0
        self.turn_end = None
        self.presence = (0.0, [])
        self.n_tok, self.t_dec = 0, 0.0
        self.gen = torch.Generator().manual_seed(int(time.time()))
        self.states = None         # q4nstate.NanoStates: the states of the chats on disk
        if states and states[1] > 0:
            import q4nstate
            # valid only for the same weights and the same way of computing with them
            tag = "|".join(["ns1", os.path.abspath(nano_dir), str(os.path.exists(os.path.join(mexp, "experts_m.json"))), edit or "",
                            str(sorted((k, sorted(v)) for k, v in R.BLOCKED.items()))] + [os.environ[k] for k in ("GRID", "TRUNK4", "TRUNK4X")])
            self.states = q4nstate.NanoStates(states[0], states[1], tag)
        self._plan = (0, [])       # (position in hist, ids): the last translation, handed out from there on
        self._out = None
        self._next = None          # Nano token sampled and not fed yet

    def close(self):
        """Releases VRAM and RAM (the server switches back to Qwen4)."""
        import gc
        if self.states and self.snaps:
            self.states.save(self.snaps[-1], force=True)
            self.states.flush()
        self.g.lib.nano_io_free()
        self.g = None
        self.snaps = []
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------ Engine interface used by q4server / q4agent
    def pos(self):
        return len(self.hist)

    def stats(self):
        return [float(self.n_tok), self.t_dec, 0, 0, 0, 1, 0, 0, 0]

    def set_presence(self, presence, ids=()):
        self.presence = (presence, list(ids))

    def decoder(self, hold, limit):
        hold.release_lock()
        import q4par
        return q4par.Serial(self)

    def _undelivered(self, tokens):
        """A tool call reaches the agent all at once when it is complete, and may be longer than one generation
        (max_tokens): the agent then asks to continue from the part it took. The rest is already here: it is handed
        out, or the model would write the whole call again from its start. Returns the next id, or None."""
        base, ids = self._plan
        k = len(tokens) - base
        if not 0 < k < len(ids) or tokens[:base] != self.hist[:base] or tokens[base:] != ids[:k]:
            return None
        self.hist, self.pending = list(tokens), ids[k + 1:]
        return ids[k]

    def _advance(self, lg):
        x = self._translate(lg)
        self._plan = (len(self.hist), [x] + self.pending)
        return x

    @staticmethod
    def gpu_ok():
        """Whether the CUDA context still works (a full VRAM is not a broken one)."""
        try:
            torch.cuda.synchronize()
            return True
        except Exception:
            return False

    @_guard
    def prefill(self, tokens, smp, cancel=None):
        x = self._undelivered(list(tokens))
        if x is not None:
            self.restored = 0
            return x, 1
        text = self.qtok.decode(list(tokens))
        nano, effort, tools, gen_open = self.render(text)
        nano = self._keep_split(nano)
        nano = self._from_disk(nano)
        self.restored = 0
        n = 0
        for a, b in zip(self.nhist, nano):
            if a != b:
                break
            n += 1
        best = None                       # the longest snapshot this conversation still matches
        for snap in self.snaps:
            ids = snap[0]
            if len(ids) <= len(nano) and nano[:len(ids)] == ids and (best is None or len(ids) > len(best[0])):
                best = snap
        if best is not None and (n < len(self.nhist) or len(best[0]) > n or n == len(nano)):
            self.g.restore(best[1])
            self.nhist = list(best[0])
            self.restored = len(best[0])
        elif n < len(self.nhist):         # the engine went past where this conversation differs, and no snapshot
            self.g.reset()
            self.nhist = []
        new = nano[len(self.nhist):]
        if cancel is not None and cancel.is_set():
            return None, 0
        print("nano: prompt di %d token Nano, %d già nello stato (snapshot %d), da leggere %d" % (
            len(nano), len(self.nhist), self.restored, len(new)), flush=True)
        if new:
            if not self.nhist and self.states:
                # the start every new chat shares (system prompt and tools) is saved on its own
                end = self.S["[/MODEL_SETTINGS]"]
                cut = new.index(end) + 1 if end in new else 0
                if self.states.MIN_TOKENS <= cut < len(new) - 1:
                    lg = self._feed(new[:cut])
                    self.states.save((new[:cut], self.g.snapshot(), lg), prefix=True)
                    new = new[cut:]
            lg = self._feed(new) if len(new) > 1 else self.g.step(new)
        elif best is not None and len(best[0]) == len(nano):
            lg = best[2]
        else:
            self.g.reset()
            lg = self._feed(nano)
        self.nhist = list(nano)
        if not (best is not None and len(best[0]) == len(nano)):
            self.snaps = self.snaps[-(self.MAX_SNAPS - 1):] + [(list(nano), self.g.snapshot(), lg)]
            if self.states:
                self.states.save(self.snaps[-1])
        self.hist = list(tokens)
        self.pending = []
        self._out = Out(self, gen_open, tools)
        self._smp = smp
        return self._advance(lg), len(tokens) - self.restored

    def _image_tokens(self, w, h):
        c, r = nano_vis.grid(w, h)
        return (c + 1) * r

    def _feed(self, ids):
        """The engine's feed, with the pictures among ids looked at first. The encoder needs up to ~1 GB of VRAM for a
        few seconds: the experts kept there leave it until the prompt is read."""
        g, keys = self.g, list(dict.fromkeys(nano_vis.key_of(t) for t in ids if nano_vis.is_img(t)))
        if not keys:
            return g.feed(ids)
        per = getattr(g, "gx_per", 0) if getattr(g, "gx", None) else 0
        if per:
            g._gx_off()
        try:
            g.img_vec = {}
            for k in keys:
                t0 = time.time()
                g.img_vec[k], c, r = self.eye.encode(nano_vis.open_image(self.images.read(self.img_sha[k])))
                print("nano: immagine %s guardata in %.1f s, %d token" % (self.img_sha[k][:8], time.time() - t0, (c + 1) * r), flush=True)
            torch.cuda.empty_cache()
            return g.feed(ids)
        finally:
            g.img_vec = {}
            if per and not g.gx:
                g._gx_on(per)

    def _from_disk(self, nano):
        """When a saved state covers clearly more of this prompt than what is in memory, brings it back as the only
        snapshot. Returns the prompt (with the saved token splits where the bytes are the same)."""
        if not self.states:
            return nano
        def match(ids):                    # tokens of the state ids usable for this prompt
            return len(ids) if len(ids) <= len(nano) and nano[:len(ids)] == ids else 0
        have = max([match(self.nhist)] + [match(s[0]) for s in self.snaps])
        if self.snaps and not match(self.snaps[0][0]) and not match(self.snaps[-1][0]):
            self.states.save(self.snaps[-1], force=True)       # another chat takes its place
        for fn, ids in self.states.candidates(have + 256):
            if len(ids) > len(nano) + 1000 or ids[:64] != nano[:64]:
                continue
            x = self._keep_split(nano, ids)
            if x[:len(ids)] != ids:
                continue
            import nano_fast
            if nano_fast.ram_free() < len(ids) * 11.5 / (1 << 20) + 2.5:      # GB
                print("nano: stato su disco non caricato, poca RAM libera", flush=True)
                return nano
            t = time.time()
            self.snaps = []
            self.g.reset()
            self.nhist = []
            snap = self.states.load(fn)
            if snap is None:
                return nano
            self.snaps = [snap]
            print("nano: stato ripreso dal disco, %d token in %.1f s" % (len(ids), time.time() - t), flush=True)
            return x
        return nano

    def _keep_split(self, nano, h=None):
        """The model may write a text with other tokens than the tokenizer would (the same bytes split elsewhere), and
        the engine would then read again everything after the first difference. Where the prompt has the same special
        tokens and bytes as what the engine already holds, its tokens are kept: returns the prompt with that start."""
        h, by = self.nhist if h is None else h, self.tk.bytes_of
        sp = lambda t: t < self.tk.nspecial or nano_vis.is_img(t)
        n = 0
        for a, b in zip(h, nano):
            if a != b:
                break
            n += 1
        if n == len(h) or n == len(nano):
            return nano
        i, j, a, b = n, n, b"", b""              # a, b: bytes taken from h and from nano and not matched yet
        while i < len(h) or a:
            if not a and not b and sp(h[i]):
                if j >= len(nano) or nano[j] != h[i]:
                    return nano
                i += 1; j += 1
                continue
            if not a:
                if sp(h[i]):
                    return nano
                a = by[h[i]]; i += 1
            if not b:
                if j >= len(nano) or sp(nano[j]):
                    return nano
                b = by[nano[j]]; j += 1
            m = min(len(a), len(b))
            if a[:m] != b[:m]:
                return nano
            a, b = a[m:], b[m:]
        if b:                                    # the engine stopped inside a token of the prompt
            try:
                rest = self.enc(b.decode("utf-8"))
            except UnicodeDecodeError:
                return nano
            return list(h) + rest + nano[j:]
        return list(h) + nano[j:]

    @_guard
    def step(self, tok, smp):
        self.hist.append(tok)
        if self.pending:
            return self.pending.pop(0)
        t0 = time.time()
        lg = self.g.step([self._next])
        self.nhist.append(self._next)
        t1 = time.time()
        self.t_dec += t1 - t0
        r = self._advance(lg)
        # every 200 steps: the engine's time against the wall time between steps (server, adapter, sampling)
        w = self._wall = getattr(self, "_wall", [0, 0.0, 0.0, None, 0.0])
        if w[3] is not None:
            w[0] += 1; w[1] += t1 - t0; w[2] += t0 - w[3]; w[4] += time.time() - t1
        w[3] = time.time()
        if w[0] >= 200:
            print("nano: decode %.1f ms/token nel motore, %.1f campionamento e traduzione, %.1f fuori dall'adattatore" % (
                w[1] / w[0] * 1e3, w[4] / w[0] * 1e3, w[2] / w[0] * 1e3), flush=True)
            w[:] = [0, 0.0, 0.0, w[3], 0.0]
        return r

    def _translate(self, lg):
        """Samples Nano tokens until their translation gives at least one Qwen id; returns the first."""
        call = []                          # the tokens of a tool call: the agent sees nothing until it is complete
        while True:
            x = self._sample(lg)
            self.n_tok += 1
            ids = self._out.feed(x)
            if x == self.tk.eos:
                ids = ids + [self.qtok.im_end]
            if ids:
                self._next = x
                self.pending = ids[1:]
                return ids[0]
            if self.g.pos >= self.g.max_pos - NANO_ROOM:
                # the agent counts the tokens it sees, and it sees none of a call before its end: stop here, or the
                # engine would run past its caches in the middle of it
                print("nano: contesto pieno (%d posizioni), generazione interrotta" % self.g.pos, flush=True)
                self._next = self.tk.eos
                ids = [self.qtok.im_end]
                if self._out.call:
                    self._out.call = None
                    ids = self.qtok.encode("<tool_call>\n(interrupted: no room left in the context for these arguments; "
                                           "write the file in smaller parts)") + ids
                self.pending = ids[1:]
                return ids[0]
            if self._out.call:
                call.append(x)
                if len(call) % q4agent.REP_EVERY == 0 and q4agent._repeat_period(call):
                    # a loop inside the arguments: end the turn with a broken call, which the agent asks to write again
                    print("nano: ripetizione negli argomenti di uno strumento, chiamata interrotta", flush=True)
                    self._out.call = None
                    self._next = self.tk.eos
                    ids = self.qtok.encode("<tool_call>\n(interrupted: the arguments were repeating)") + [self.qtok.im_end]
                    self.pending = ids[1:]
                    return ids[0]
            self.nhist.append(x)
            lg = self.g.step([x])

    def _sample(self, lg):
        temp = self._smp[0] if self._smp else 1.0
        if temp <= 0:
            return G.argmax(lg)
        return G.sample(lg, self.gen, temp=1.0, min_p=NANO_MIN_P)

    # ------------------------------------------------------------ Qwen text -> Nano ids
    def enc(self, s):
        return self.tk.encode(s, bos=False) if s else []

    def _user(self, content):
        """The text of a user turn or a tool result, with its pictures as rows of image positions."""
        ids, at = [], 0
        for m in q4images.SPAN.finditer(content) if self.images is not None else ():
            ids += self.enc(content[at:m.start()])
            at, h = m.end(), m.group(1)
            if self.images.path(h):
                k = nano_vis.key(h)
                self.img_sha[k] = h
                ids += nano_vis.token_ids(*nano_vis.grid(*self.images.size(h)), h, self.S)
                at += content.startswith("\n", at)
            else:
                ids += self.enc("[image no longer available]")
        return ids + self.enc(content[at:])

    def render(self, text):
        """Qwen4 chat text -> (Nano ids, effort, tools, open block kind)."""
        S = self.S
        effort, tools, sys_parts, body = "high", [], [], []
        gen_open = None
        blocks = list(BLOCK.finditer(text))
        for k, m in enumerate(blocks):
            role, content, closed = m.group(1), m.group(2), bool(m.group(3))
            if role == "system":
                e = EFFORT.match(content)
                if e:
                    effort = {"off": None, "low": "low", "xhigh": "max"}.get(e.group(1), "high")   # tekken.json: low/high/max or none
                    content = content[e.end():]
                    t = TOOLS.search(content)
                    if t:
                        for line in t.group(1).splitlines():
                            if line.strip():
                                try:
                                    tools.append(json.loads(line))
                                except ValueError:
                                    pass
                        content = content[:t.start()] + content[t.end():]
                    content = content.strip()
                    if content:
                        sys_parts.append(content)
                    continue
                if not body:
                    sys_parts.append(content.strip())
                else:
                    body += [S["[SYSTEM_PROMPT]"]] + self.enc(content.strip()) + [S["[/SYSTEM_PROMPT]"]]
            elif role == "user":
                body += [S["[INST]"]] + self._user(content) + [S["[/INST]"]]
            elif role == "tool":
                c = content[:-1] if content.endswith("\n") else content
                body += [S["[TOOL_RESULTS]"]] + self._user(c) + [S["[/TOOL_RESULTS]"]]
            elif role == "assistant":
                ids, gen_open = self._assistant(content, closed, tools, effort)
                body += ids
        head = [self.tk.bos]
        if sys_parts:
            head += [S["[SYSTEM_PROMPT]"]] + self.enc("\n\n".join(p for p in sys_parts if p)) + [S["[/SYSTEM_PROMPT]"]]
        if tools:
            head += [S["[AVAILABLE_TOOLS]"]] + self.enc(json.dumps(tools, ensure_ascii=False)) + [S["[/AVAILABLE_TOOLS]"]]
        head += [S["[MODEL_SETTINGS]"]] + self.enc(json.dumps({"reasoning_effort": effort})) + [S["[/MODEL_SETTINGS]"]]
        return head + body, effort, tools, gen_open

    def _assistant(self, content, closed, tools, effort="high"):
        S = self.S
        ids, state = [], "content"
        c = content
        if c.startswith("<think>"):
            c = c[len("<think>"):]
            i = c.find("</think>")
            if i < 0:                          # reasoning still open: the model goes on reasoning
                return [S["[THINK]"]] + self.enc(c), "reasoning"
            r = c[:i].strip("\n")
            if r:
                ids += [S["[THINK]"]] + self.enc(r) + [S["[/THINK]"]]
            elif effort is None:
                # the model reasons whatever its settings say (P([THINK]) ~1 with null, "none" or no settings): without
                # reasoning its turns open with an empty one, the closed turns too, as the engine holds them
                ids += [S["[THINK]"], S["[/THINK]"]]
            c = c[i + len("</think>"):].lstrip("\n")
        j = c.find("<tool_call>")
        text_part, calls_part = (c, "") if j < 0 else (c[:j], c[j:])
        ids += self.enc(text_part.rstrip("\n") if calls_part or closed else text_part)
        if calls_part:
            types = {}
            for t in tools:
                fn = t.get("function", t) if isinstance(t, dict) else {}
                if isinstance(fn, dict) and fn.get("name"):
                    types[fn["name"]] = q4agent.param_types(fn)
            for name, args in q4agent.parse_tool_calls(calls_part, types or {"": {}}):
                ids += [S["[TOOL_CALLS]"]] + self.enc(name) + [S["[ARGS]"]] + self.enc(json.dumps(args, ensure_ascii=False))
            state = "calls"
        if closed:
            ids.append(self.tk.eos)
            return ids, None
        return ids, state


class Out:
    """Nano's output -> Qwen4 ids: text as is, [/THINK] -> </think>, [TOOL_CALLS]name[ARGS]{json} -> Qwen4's XML
    call (emitted when its JSON is complete), </s> -> <|im_end|> (added by the caller)."""

    def __init__(self, eng, gen_open, tools):
        self.e, self.tk, self.S = eng, eng.tk, eng.S
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.call = None                     # [name, args text, in args] while a call is being written
        self.state = gen_open
        self.lead = False

    def q(self, s):
        return self.e.qtok.encode(s) if s else []

    def _flush_call(self):
        name, args, _ = self.call
        self.call = None
        try:
            a = json.loads(args) if args.strip() else {}
        except ValueError:
            a = {"input": args}
        if not isinstance(a, dict):
            a = {"input": a}
        x = "<tool_call>\n<function=%s>\n" % name.strip()
        for k, v in a.items():
            x += "<parameter=%s>\n%s\n</parameter>\n" % (k, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False))
        return self.q(x + "</function>\n</tool_call>")

    def feed(self, x):
        S = self.S
        if x == S["[THINK]"]:
            return []
        if x == S["[/THINK]"]:
            self.lead = True                 # the newlines Nano writes after its reasoning are dropped
            return self.q("\n</think>")
        if x == S["[TOOL_CALLS]"]:
            out = self._flush_call() if self.call else []
            self.call = ["", "", False]
            return out
        if x == S["[ARGS]"] and self.call:
            self.call[2] = True
            return []
        if x == self.tk.eos:
            return self._flush_call() if self.call else []
        if x < self.tk.nspecial:
            return []
        s = self.dec.decode(self.tk.bytes_of.get(x, b""))
        if self.call:
            if self.call[2]:
                self.call[1] += s
                a = self.call[1].strip()
                if a.startswith("{") and a.endswith("}"):
                    try:
                        json.loads(a)
                        return []            # complete: emitted at the next [TOOL_CALLS] or </s>
                    except ValueError:
                        pass
            else:
                self.call[0] += s
            return []
        if self.lead:
            s = s.lstrip("\n")
            if not s:
                return []
            self.lead = False
        return self.q(s)
