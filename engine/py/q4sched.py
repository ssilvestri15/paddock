"""Request scheduling for the single paddock engine, after vLLM.

There is one engine, one GPU and one sequence state at a time, so requests cannot be batched as vLLM does;
what can be borrowed is its scheduler and its KV cache management:

- Scheduler: requests wait in a queue ordered by priority, then arrival (FIFO). An agent turn holds the engine
  only while it generates, not while its tools run or while it waits for the user's approval, so several chats
  and agents interleave on the engine. Background work (idle compaction) has the lowest priority and is
  preempted as soon as interactive work arrives.
- StateCache: like vLLM's swapping of a preempted sequence's KV blocks to CPU memory, and like its prefix
  caching, the engine's sequence state (attention caches up to the current position, recurrent states) is
  written to disk when the engine switches to another conversation, and restored when that conversation comes
  back, instead of feeding all of its tokens again. A state can be restored only for a token list it is an exact
  prefix of: the recurrent layers cannot be rewound to an earlier position.
"""
import ctypes, json, os, threading, time, uuid
from contextlib import contextmanager


class GpuLost(BaseException):
    """The CUDA context of this process is broken: every later call fails, whatever is freed, and only a new process
    works. Not an Exception, so that nothing on the way takes it for the error of a tool or of a subagent."""

INTERACTIVE, BACKGROUND = 0, 1


class Scheduler:
    def __init__(self):
        self.cv = threading.Condition()
        self.queue = []                 # waiting tickets (priority, seq, label)
        self.holder = None
        self.seq = 0
        self.last_busy = time.time()
        self.preempt = threading.Event()   # set while interactive work waits behind background work

    @contextmanager
    def use(self, prio=INTERACTIVE, label="", on_wait=None):
        """Holds the engine for the duration of the block. on_wait(position, holder_label) is called while the
        request waits, each time its position in the queue changes (1 = next)."""
        with self.cv:
            self.seq += 1
            t = (prio, self.seq, label)
            self.queue.append(t)
            self.queue.sort()
            last = None
            while self.holder is not None or self.queue[0] != t:
                if self.holder is not None and self.holder[0] > prio:
                    self.preempt.set()
                pos = self.queue.index(t) + 1
                if on_wait and pos != last:
                    last = pos
                    try:
                        on_wait(pos, self.holder[2] if self.holder else "")
                    except Exception:  # noqa: BLE001
                        pass
                self.cv.wait(0.5)
            self.queue.remove(t)
            self.holder = t
            if prio == INTERACTIVE or not any(q[0] < prio for q in self.queue):
                self.preempt.clear()
        try:
            yield
        finally:
            with self.cv:
                self.holder = None
                self.last_busy = time.time()
                self.cv.notify_all()

    def idle_for(self):
        with self.cv:
            return 0.0 if (self.holder or self.queue) else time.time() - self.last_busy

    def status(self):
        with self.cv:
            return {"busy": self.holder is not None, "holder": self.holder[2] if self.holder else "",
                    "waiting": [q[2] for q in self.queue]}


class StateCache:
    """Engine sequence states on disk, keyed by the exact token list they hold; LRU within max_bytes."""
    MIN_TOKENS = 256          # shorter sequences are cheaper to feed again than to save

    def __init__(self, directory, max_bytes):
        self.dir, self.max_bytes = directory, max_bytes
        os.makedirs(directory, exist_ok=True)
        self.lock = threading.Lock()
        self.entries = []         # {"file", "n", "bytes", "used", "tag", "tokens"}
        self.tag = ""
        self.hits = self.saves = 0
        self._load_index()

    def _index_path(self):
        return os.path.join(self.dir, "index.json")

    def _load_index(self):
        try:
            with open(self._index_path(), encoding="utf-8") as f:
                ents = json.load(f)
            self.entries = [e for e in ents if os.path.exists(os.path.join(self.dir, e["file"]))]
        except (OSError, ValueError):
            self.entries = []
        known = {e["file"] for e in self.entries}
        for fn in os.listdir(self.dir):           # files of an index that was not written (a crash)
            if fn.endswith(".q4st") and fn not in known:
                try:
                    os.remove(os.path.join(self.dir, fn))
                except OSError:
                    pass

    def _save_index(self):
        tmp = self._index_path() + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.entries, f)
        os.replace(tmp, self._index_path())

    def _drop(self, e):
        self.entries.remove(e)
        try:
            os.remove(os.path.join(self.dir, e["file"]))
        except OSError:
            pass

    def save(self, engine, prefix=False):
        """Writes the engine's current sequence state (its hist) to disk. Call with the engine held.
        prefix=True: a checkpoint shared by conversations (the end of a system prompt), kept when a longer state
        of the same conversation is saved later."""
        h = list(engine.hist)
        if len(h) < self.MIN_TOKENS or engine.pending or engine.pos() != len(h):
            return False
        with self.lock:
            for e in list(self.entries):
                if e["tag"] == self.tag and e["n"] <= len(h) and h[:e["n"]] == e["tokens"]:
                    if e["n"] == len(h):          # already saved
                        e["used"] = time.time()
                        e["prefix"] = e.get("prefix") or prefix
                        self._save_index()
                        return True
                    if not e.get("prefix"):
                        self._drop(e)             # a shorter state of the same conversation: superseded
            fn = uuid.uuid4().hex + ".q4st"
            n = engine.lib.q4e_api_state_save(engine.e, os.path.join(self.dir, fn).encode("mbcs"))
            if n <= 0:
                return False
            self.entries.append({"file": fn, "n": len(h), "bytes": int(n), "used": time.time(), "tag": self.tag,
                                 "tokens": h, "prefix": prefix})
            self.saves += 1
            total = sum(e["bytes"] for e in self.entries)
            for e in sorted(self.entries, key=lambda e: e["used"]):
                if total <= self.max_bytes or e["file"] == fn:
                    continue
                total -= e["bytes"]
                self._drop(e)
            self._save_index()
            return True

    def has(self, tokens):
        """Whether a state of exactly these tokens is saved."""
        with self.lock:
            return any(e["tag"] == self.tag and e["n"] == len(tokens) and e["tokens"] == tokens for e in self.entries)

    def best(self, tokens, at_least=0):
        """The longest saved state that is a strict prefix of tokens and longer than at_least tokens."""
        best = None
        with self.lock:
            for e in self.entries:
                n = e["n"]
                if e["tag"] == self.tag and at_least < n < len(tokens) and (best is None or n > best["n"]) \
                        and tokens[:n] == e["tokens"]:
                    best = e
        return best

    def load(self, engine, e):
        """Restores state e into the engine. Call with the engine held. Returns True on success; on failure the
        engine is reset and the caller feeds the tokens from the start."""
        with self.lock:
            pos = engine.lib.q4e_api_state_load(engine.e, os.path.join(self.dir, e["file"]).encode("mbcs"))
            if pos != e["n"]:
                if e in self.entries:
                    self._drop(e)
                    self._save_index()
                engine.hist = []
                return False
            e["used"] = time.time()
            self.hits += 1
            self._save_index()
        engine.hist = list(e["tokens"])
        engine.pending = []
        return True

    def info(self):
        with self.lock:
            mine = [e for e in self.entries if e["tag"] == self.tag]
            return {"dir": self.dir, "entries": len(mine), "bytes": sum(e["bytes"] for e in self.entries),
                    "max_bytes": self.max_bytes, "hits": self.hits, "saves": self.saves}


def bind_state_api(lib):
    lib.q4e_api_state_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.q4e_api_state_save.restype = ctypes.c_int64
    lib.q4e_api_state_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.q4e_api_state_load.restype = ctypes.c_int64
