"""Minimal GGUF metadata reader (key/value section only)."""
import struct

T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 = range(13)
_SC = {T_U8: "<B", T_I8: "<b", T_U16: "<H", T_I16: "<h", T_U32: "<I", T_I32: "<i", T_F32: "<f", T_BOOL: "<?",
       T_U64: "<Q", T_I64: "<q", T_F64: "<d"}


def read_meta(path):
    with open(path, "rb") as f:
        data = f.read(64 << 20)          # metadata (vocab included) fits in the first 64 MB
    if data[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    off = 4
    _ver, _nt, nkv = struct.unpack_from("<IQQ", data, off); off += 20

    def rstr(o):
        n = struct.unpack_from("<Q", data, o)[0]; o += 8
        return data[o:o + n].decode("utf-8", errors="surrogateescape"), o + n

    def rval(t, o):
        if t == T_STR:
            return rstr(o)
        if t == T_ARR:
            at, n = struct.unpack_from("<IQ", data, o); o += 12
            if at == T_STR:
                out = []
                for _ in range(n):
                    s, o = rstr(o); out.append(s)
                return out, o
            fmt = _SC[at]; sz = struct.calcsize(fmt)
            out = [struct.unpack_from(fmt, data, o + i * sz)[0] for i in range(n)]
            return out, o + n * sz
        fmt = _SC[t]
        return struct.unpack_from(fmt, data, o)[0], o + struct.calcsize(fmt)

    meta = {}
    for _ in range(nkv):
        k, off = rstr(off)
        t = struct.unpack_from("<I", data, off)[0]; off += 4
        v, off = rval(t, off)
        meta[k] = v
    return meta
