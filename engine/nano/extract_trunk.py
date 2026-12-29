"""Writes consolidated-trunk.safetensors next to the released consolidated-*.safetensors: every tensor except the
routed experts, plus the TOP routed experts of each MoE layer by routing mass on the calibration text
(calib_stats_big.json), the ones paddock keeps in VRAM (--nano-gpu-experts, 32 by default). The other experts are
read from nano_m/experts_m.bin (convert_m.py), so with this file the four released shards (59 GB) can go: about
17 GB stay. Each kept expert's four tensors (w1, w1 scale, w2, w2 scale) stay contiguous, in that order, as in
the release: nano_graph._expert_bytes reads them in one read.

    python extract_trunk.py [model folder] [experts per layer, default 48]
After it, move the consolidated-0000N-of-00004 shards out of the folder (nano_ref.Weights reads every
consolidated-*.safetensors file in it)."""
import json, os, re, struct, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/models/nemochonk/nano")
TOP = int(sys.argv[2]) if len(sys.argv) > 2 else 48
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(D, "consolidated-trunk.safetensors")
EXP = re.compile(r"^layers\.(\d+)\.experts\.(\d+)\.(w1\.weight|w1\.weight_scale|w2\.weight|w2\.weight_scale)$")
PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")

mass = {}
for k, v in json.load(open(os.path.join(HERE, "calib_stats_big.json")))["mass"].items():
    L, e = map(int, k.split(":")); mass.setdefault(L, np.zeros(512))[e] = v
keep = {L: {int(e) for e in np.argsort(-m)[:TOP]} for L, m in mass.items()}

src = {}                                   # name -> (file, start, end, dtype, shape)
for fn in sorted(os.listdir(D)):
    if fn.startswith("consolidated-") and fn.endswith(".safetensors") and fn != os.path.basename(OUT):
        with open(os.path.join(D, fn), "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        for k, v in h.items():
            src[k] = (fn, 8 + n + v["data_offsets"][0], 8 + n + v["data_offsets"][1], v["dtype"], v["shape"])

names, experts = [], set()
for k in src:
    m = EXP.match(k)
    if not m:
        names.append(k)
    elif int(m.group(2)) in keep.get(int(m.group(1)), ()):
        experts.add((int(m.group(1)), int(m.group(2))))
order = sorted(names) + [f"layers.{L}.experts.{e}.{p}" for L, e in sorted(experts) for p in PARTS]
head, off = {}, 0
for k in order:
    fn, a, b, dt, sh = src[k]
    head[k] = {"dtype": dt, "shape": sh, "data_offsets": [off, off + b - a]}; off += b - a
hb = json.dumps(head, separators=(",", ":")).encode()
hb += b" " * (-(8 + len(hb)) % 4096)        # data page-aligned
fh = {}
with open(OUT + ".tmp", "wb") as out:
    out.write(struct.pack("<Q", len(hb))); out.write(hb)
    for i, k in enumerate(order):
        fn, a, b, dt, sh = src[k]
        f = fh.get(fn) or fh.setdefault(fn, open(os.path.join(D, fn), "rb"))
        f.seek(a); left = b - a
        while left:
            buf = f.read(min(left, 64 << 20)); out.write(buf); left -= len(buf)
        if i % 500 == 0:
            print("%d/%d tensori, %.1f GB" % (i, len(order), out.tell() / 2**30), flush=True)
os.replace(OUT + ".tmp", OUT)
print("fatto: %s, %.1f GB, %d tensori, %d esperti" % (OUT, os.path.getsize(OUT) / 2**30, len(order), len(experts)))
