"""Builds a small "overlay" GGUF holding only the tensors in which a weight variant differs from the base.

The engine loads it on top of the base model (env Q4E_OVERRIDE=overlay.gguf, or q4server --override):
same-named tensors are replaced, everything else comes from the base. Typical use is an uncensored
("abliterated") variant, which changes a few dozen tensors out of ~700.

  python gguf_overlay.py diff  BASE.gguf VARIANT.gguf OUT.gguf     # tensors that differ (splits are followed)
  python gguf_overlay.py pick  VARIANT.gguf OUT.gguf NAME_REGEX     # tensors whose name matches
  python gguf_overlay.py list  FILE.gguf                            # names, types and shapes

The variant must use the same quantization types as the base for the routed experts (IQ4_XS gate/up,
Q4_K down) and for the trunk matrices (types the GPU reads: F32, F16, BF16, Q8_0, Q5_K, Q6_K).
"""
import hashlib
import re
import struct
import sys

T_STR, T_ARR = 8, 9
_SC = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
# bytes per block and elements per block of the ggml types
_TYPE = {0: (4, 1), 1: (2, 1), 2: (18, 32), 3: (20, 32), 8: (34, 32), 12: (144, 256), 13: (176, 256),
         14: (210, 256), 20: (18, 32), 23: (136, 256), 30: (2, 1)}
_TNAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 20: "IQ4_NL",
          23: "IQ4_XS", 30: "BF16"}


def split_paths(path):
    m = re.search(r"-00001-of-(\d{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(1))
    return [path[:m.start()] + "-%05d-of-%05d.gguf" % (i + 1, n) for i in range(n)]


def read_tensors(path):
    """[(name, type, dims, file, offset, nbytes)] over all splits."""
    out = []
    for sp in split_paths(path):
        with open(sp, "rb") as f:
            head = f.read(64 << 20)
            if head[:4] != b"GGUF":
                raise ValueError(sp + ": not a GGUF file")
            o = 4
            _ver, nt, nkv = struct.unpack_from("<IQQ", head, o); o += 20
            align = 32

            def rstr(o):
                n = struct.unpack_from("<Q", head, o)[0]
                return head[o + 8:o + 8 + n].decode("utf-8", "surrogateescape"), o + 8 + n

            for _ in range(nkv):
                k, o = rstr(o)
                t = struct.unpack_from("<I", head, o)[0]; o += 4
                if t == T_STR:
                    _, o = rstr(o)
                elif t == T_ARR:
                    at, n = struct.unpack_from("<IQ", head, o); o += 12
                    if at == T_STR:
                        for _ in range(n):
                            _, o = rstr(o)
                    else:
                        o += _SC[at] * n
                else:
                    if k == "general.alignment":
                        align = struct.unpack_from("<I", head, o)[0]
                    o += _SC[t]
            infos = []
            for _ in range(nt):
                name, o = rstr(o)
                nd = struct.unpack_from("<I", head, o)[0]; o += 4
                dims = list(struct.unpack_from("<%dQ" % nd, head, o)); o += 8 * nd
                ty, off = struct.unpack_from("<IQ", head, o); o += 12
                infos.append((name, ty, dims, off))
            data0 = (o + align - 1) // align * align
            for name, ty, dims, off in infos:
                bs, be = _TYPE[ty]
                n = 1
                for d in dims:
                    n *= d
                out.append((name, ty, dims, sp, data0 + off, n // be * bs))
    return out


def read_data(t):
    with open(t[3], "rb") as f:
        f.seek(t[4])
        return f.read(t[5])


def digest(t):
    h = hashlib.blake2b(digest_size=16)
    with open(t[3], "rb") as f:
        f.seek(t[4])
        left = t[5]
        while left:
            b = f.read(min(left, 16 << 20))
            h.update(b)
            left -= len(b)
    return h.digest()


def write_gguf(path, tensors, arch="qwen4exp"):
    align = 32

    def wstr(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    kv = wstr("general.architecture") + struct.pack("<I", T_STR) + wstr(arch)
    kv += wstr("general.alignment") + struct.pack("<I", 4) + struct.pack("<I", align)
    infos, off = b"", 0
    offs = []
    for t in tensors:
        offs.append(off)
        infos += wstr(t[0]) + struct.pack("<I", len(t[2])) + struct.pack("<%dQ" % len(t[2]), *t[2]) + struct.pack("<IQ", t[1], off)
        off = (off + t[5] + align - 1) // align * align
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 2) + kv + infos
    head += b"\0" * ((-len(head)) % align)
    with open(path, "wb") as f:
        f.write(head)
        base = f.tell()
        for t, o in zip(tensors, offs):
            f.seek(base + o)
            f.write(read_data(t))
        f.truncate(base + off)


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "list":
        for t in read_tensors(argv[2]):
            print("%-48s %-7s %s" % (t[0], _TNAME.get(t[1], t[1]), "x".join(map(str, t[2]))))
        return 0
    if cmd == "pick":
        rx = re.compile(argv[4])
        sel = [t for t in read_tensors(argv[2]) if rx.search(t[0])]
    elif cmd == "diff":
        base = {t[0]: t for t in read_tensors(argv[2])}
        sel = []
        for t in read_tensors(argv[3]):
            b = base.get(t[0])
            if b is None:
                print("not in the base, skipped:", t[0])
                continue
            if b[1] != t[1] or b[2] != t[2]:
                print("type or shape differs:", t[0], _TNAME.get(b[1]), "->", _TNAME.get(t[1]))
                sel.append(t)
            elif digest(b) != digest(t):
                sel.append(t)
        argv = argv[:3] + argv[4:]
    else:
        print(__doc__)
        return 2
    out = argv[3]
    write_gguf(out, sel)
    print("%d tensors, %.1f MB -> %s" % (len(sel), sum(t[5] for t in sel) / 1e6, out))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
