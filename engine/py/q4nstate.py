"""Nano's sequence states on disk (~/.paddock/kv_nano), so that a chat goes on after a restart without being read again.

A snapshot (nano_graph.snapshot) is the GDP states plus the attention caches, the latter in pieces that the snapshots
of a conversation share. On disk each piece is one file, written once and named after the tokens it holds, and each
snapshot is a small file that lists its pieces: saving a chat again writes only what was added. Files are written by a
background thread; least recently used snapshots go when the folder passes its size limit.
"""
import array, hashlib, os, queue, threading, time

import torch


def _key(ids, *more):
    h = hashlib.sha256(array.array("i", ids).tobytes())
    h.update(repr(more).encode())
    return h.hexdigest()[:32]


class NanoStates:
    MIN_TOKENS = 512           # shorter ones are read again in a moment
    MIN_NEW = 256              # new tokens (or EVERY seconds) before the same chat is saved again
    EVERY = 60

    def __init__(self, directory, max_bytes, tag):
        self.dir, self.max_bytes, self.tag = directory, max_bytes, hashlib.sha256(tag.encode()).hexdigest()[:12]
        os.makedirs(directory, exist_ok=True)
        self.lock = threading.Lock()
        self.entries = {}                                  # file -> {"ids", "prefix", "pieces", "used", "bytes"}
        self.last = ([], 0.0)
        self.hits = self.saves = 0
        for fn in os.listdir(directory):
            p = os.path.join(directory, fn)
            if fn.endswith(".tmp"):
                self._rm(fn)
            elif fn.startswith("s_"):
                try:
                    m = torch.load(p, weights_only=True, mmap=True)
                    self.entries[fn] = {"ids": m["ids"].tolist(), "prefix": m["prefix"], "pieces": m["pieces"], "tag": m["tag"],
                                        "used": os.path.getmtime(p)}
                    del m
                except Exception:
                    self._rm(fn)
        self._sweep()
        self.q = queue.Queue()
        self.busy = threading.Event()
        threading.Thread(target=self._writer, daemon=True).start()

    def _rm(self, fn):
        try:
            os.remove(os.path.join(self.dir, fn))
        except OSError:
            pass

    def _size(self, fn):
        try:
            return os.path.getsize(os.path.join(self.dir, fn))
        except OSError:
            return 0

    def _sweep(self, keep=None):
        """Drops the least recently used snapshots above the limit, then the pieces no snapshot lists."""
        size = {fn: self._size(fn) for fn in os.listdir(self.dir)}
        for fn, e in list(self.entries.items()):
            if fn not in size or any(p not in size for p in e["pieces"]):
                self.entries.pop(fn); self._rm(fn)
        def live():
            return set(self.entries) | {p for e in self.entries.values() for p in e["pieces"]}
        for fn in sorted(self.entries, key=lambda f: self.entries[f]["used"]):
            if sum(size.get(f, 0) for f in live()) <= self.max_bytes:
                break
            if fn != keep:
                self.entries.pop(fn)
        for fn in set(size) - live():
            if fn[:2] in ("s_", "k_"):
                self._rm(fn)

    # ------------------------------------------------------------ saving
    def save(self, snap, prefix=False, force=False):
        """snap: (ids, state, logits) as q4nano keeps them; nothing in it is written to afterwards. Returns at once."""
        ids = snap[0]
        old, t = self.last
        if len(ids) < self.MIN_TOKENS:
            return
        if not prefix:
            if not force and ids[:len(old)] == old and len(ids) - len(old) < self.MIN_NEW and time.time() - t < self.EVERY:
                return
            if ids == old:
                return
            self.last = (list(ids), time.time())
        self.q.put((snap, prefix))

    def flush(self, timeout=30):
        t = time.time()
        while (self.q.unfinished_tasks) and time.time() - t < timeout:
            time.sleep(0.02)

    def _writer(self):
        while True:
            snap, prefix = self.q.get()
            try:
                self._write(snap, prefix)
            except Exception as e:                         # a full disk must not stop the chat
                print("nano: stato non salvato su disco (%s)" % e, flush=True)
            del snap
            self.q.task_done()

    def _put(self, fn, obj):
        p = os.path.join(self.dir, fn)
        torch.save(obj, p + ".tmp")
        os.replace(p + ".tmp", p)

    def _write(self, snap, prefix):
        ids, (pos, gdp, kvc), lg = snap
        assert pos == len(ids)
        names, p0 = [], 0
        for end, d in kvc:
            fn = "k_%s" % _key(ids[:end], self.tag, p0)
            if not os.path.exists(os.path.join(self.dir, fn)):
                self._put(fn, {i: list(t) for i, t in d.items()})
            names.append(fn)
            p0 = end
        fn = "s_%s" % _key(ids, self.tag, prefix)
        self._put(fn, {"ids": torch.tensor(ids, dtype=torch.int32), "prefix": prefix, "pieces": names, "ends": [e for e, _ in kvc],
                       "tag": self.tag, "gdp": {i: [S, dict(tl)] for i, (S, tl) in gdp.items()}, "lg": lg.detach().cpu().clone()})
        with self.lock:
            for f, e in list(self.entries.items()):        # a shorter state of the same chat is superseded
                if f != fn and e["tag"] == self.tag and not e["prefix"] and len(e["ids"]) < len(ids) and ids[:len(e["ids"])] == e["ids"]:
                    self.entries.pop(f)
            self.entries[fn] = {"ids": list(ids), "prefix": prefix, "pieces": names, "tag": self.tag, "used": time.time()}
            self.saves += 1
            self._sweep(keep=fn)

    # ------------------------------------------------------------ loading
    def candidates(self, at_least):
        """(file, ids) of the saved states longer than at_least tokens, longest first."""
        with self.lock:
            c = [(fn, e["ids"]) for fn, e in self.entries.items() if e["tag"] == self.tag and len(e["ids"]) > at_least]
        return sorted(c, key=lambda x: -len(x[1]))

    def load(self, fn):
        """The snapshot of a file, as save() received it; None when it cannot be read."""
        with self.lock:
            try:
                m = torch.load(os.path.join(self.dir, fn), weights_only=True)
                kvc = tuple((end, {i: tuple(t) for i, t in torch.load(os.path.join(self.dir, p), weights_only=True).items()})
                            for end, p in zip(m["ends"], m["pieces"]))
            except Exception as e:
                print("nano: stato su disco illeggibile (%s)" % e, flush=True)
                self.entries.pop(fn, None)
                self._sweep()
                return None
            self.entries[fn]["used"] = time.time()
            self.hits += 1
            try:
                os.utime(os.path.join(self.dir, fn))
            except OSError:
                pass
        ids = m["ids"].tolist()
        self.last = (ids, time.time())
        return ids, (len(ids), {i: (S, tl) for i, (S, tl) in m["gdp"].items()}, kvc), m["lg"]

    def info(self):
        with self.lock:
            return {"dir": self.dir, "entries": len(self.entries), "hits": self.hits, "saves": self.saves, "max_bytes": self.max_bytes,
                    "bytes": sum(self._size(f) for f in set(self.entries) | {p for e in self.entries.values() for p in e["pieces"]})}
