"""Nano's eyes: the vision encoder of the released checkpoint (30 layers, 2048 wide, patches of 14 pixels, 2D rotary
positions), the 2x2 patch merger and the adapter to the text model's 3072.

An image becomes rows of tokens: [IMG] x columns, then [IMG_BREAK], the last row ending in [IMG_END]; each [IMG]
covers 28x28 pixels. Only the [IMG] positions carry the encoder's vectors, the other two are ordinary embeddings.

The weights (3.3 GB) never stay in memory: each layer is read from the SSD, sent to the GPU, used and dropped, so an image takes ~0.5 GB of VRAM for a few seconds and nothing afterwards.

Ids: an [IMG] position is written in the token list as IMG0 | hash of the image (18 bits) << 12 | its index, so that
two different images never look like the same tokens to the saved states (snapshots, kv_nano on disk).
"""
import io, os, threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F

IMG0 = 1 << 30
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def is_img(t):
    return t >= IMG0


def key_of(t):
    return (t & (IMG0 - 1)) >> 12


def key(digest):
    """The 18 bits of an image's sha256 (hex) used in its ids."""
    return int(digest[:8], 16) & 0x3FFFF


def open_image(data):
    """Bytes of an image file -> RGB, upright, transparency over white."""
    from PIL import Image, ImageOps
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, "WHITE")
        bg.alpha_composite(im)
        im = bg
    return im.convert("RGB")


def grid(w, h, max_side=1540, cell=28):
    """Columns and rows of [IMG] tokens of an image of w x h pixels (mistral-common's rule)."""
    r = max(w / max_side, h / max_side)
    if r > 1:
        w, h = round(w / r), round(h / r)
    return (max(w, 1) - 1) // cell + 1, (max(h, 1) - 1) // cell + 1


def token_ids(cols, rows, digest, S):
    k, out, n = IMG0 | key(digest) << 12, [], 0
    for r in range(rows):
        out += range(k + n, k + n + cols)
        n += cols
        out.append(S["[IMG_END]"] if r == rows - 1 else S["[IMG_BREAK]"])
    return out


class Vision:
    AHEAD = 3                              # layers read from the SSD before they are needed (0.11 GB each)

    def __init__(self, d, weights, params, dev="cuda", dtype=torch.bfloat16):
        """d: the folder of the model; weights: nano_ref's reader (.map: name -> (file, offset, ..., shape)); params: params.json's vision_encoder."""
        p = self.p = params
        self.d, self.w, self.dev, self.dtype = d, weights, dev, dtype
        self.H, self.heads, self.L = p["hidden_size"], p["num_attention_heads"], p["num_hidden_layers"]
        self.patch, self.merge, self.max_side = p["patch_size"], p["spatial_merge_size"], p["max_image_size"]
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(6)

    def _read(self, n):
        fn, a0, _, _, sh = self.w.map[n]
        b = np.empty(int(np.prod(sh)), np.uint16)
        mv, got = memoryview(b).cast("B"), 0
        with open(os.path.join(self.d, fn), "rb", buffering=0) as f:
            f.seek(a0)
            while got < len(mv):
                k = f.readinto(mv[got:])
                if not k:
                    raise IOError("pesi visivi troncati: " + n)
                got += k
        return torch.from_numpy(b.view(np.int16)).view(torch.bfloat16).reshape(sh)

    def _ahead(self, names):
        return [self.pool.submit(self._read, n) for n in names]

    def _dev(self, futures):
        return [f.result().to(self.dev).to(self.dtype) for f in futures]

    def _layer(self, i):
        a = f"vision_encoder.transformer.layers.{i}."
        return self._ahead([a + n + ".weight" for n in (
            "attention_norm", "attention.wq", "attention.wk", "attention.wv", "attention.wo",
            "ffn_norm", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3")])

    def _norm(self, x, w):
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-5)).to(self.dtype) * w

    def _rope(self, gh, gw):
        d = self.H // self.heads
        f = 1.0 / (self.p["rope_theta"] ** (torch.arange(0, d, 2, device=self.dev).float() / d))
        y = torch.outer(torch.arange(gh, device=self.dev).float(), f[::2])[:, None].expand(gh, gw, -1)
        x = torch.outer(torch.arange(gw, device=self.dev).float(), f[1::2])[None].expand(gh, gw, -1)
        a = torch.cat([y, x], -1).reshape(gh * gw, d // 2)
        return a.cos(), a.sin()

    @staticmethod
    def _rot(x, cs):                       # x [heads, N, d]: consecutive pairs are (real, imaginary)
        c, s = cs
        y = x.float().unflatten(-1, (-1, 2))
        a, b = y[..., 0], y[..., 1]
        return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2).to(x.dtype)

    def pixels(self, im):
        cell = self.patch * self.merge
        cols, rows = grid(im.width, im.height, self.max_side, cell)
        x = torch.from_numpy(np.asarray(im, np.uint8).copy()).to(self.dev).permute(2, 0, 1)[None].float()
        if (im.width, im.height) != (cols * cell, rows * cell):
            x = F.interpolate(x, (rows * cell, cols * cell), mode="bicubic", align_corners=False).clamp_(0, 255)
        m, s = (torch.tensor(v, device=self.dev).view(1, 3, 1, 1) for v in (MEAN, STD))
        return (x / 255 - m) / s, cols, rows

    @torch.no_grad()
    def encode(self, im):
        """PIL RGB image -> ([rows * cols, 3072] float32 on the CPU, cols, rows)."""
        with self.lock:
            px, cols, rows = self.pixels(im)
            gh, gw = rows * self.merge, cols * self.merge
            ahead = [self._layer(i) for i in range(self.AHEAD)]
            conv, pre = self._dev(self._ahead(["vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight"]))
            x = F.conv2d(px.to(self.dtype), conv, stride=self.patch)[0].flatten(1).T
            del px
            x = self._norm(x, pre)
            cs, N, d = self._rope(gh, gw), gh * gw, self.H // self.heads
            for i in range(self.L):
                if i + self.AHEAD < self.L:
                    ahead.append(self._layer(i + self.AHEAD))
                an, q, k, v, o, fn, w1, w2, w3 = self._dev(ahead.pop(0))
                h = self._norm(x, an)
                Q, K, V = (F.linear(h, m).view(N, self.heads, d).transpose(0, 1) for m in (q, k, v))
                y = F.scaled_dot_product_attention(self._rot(Q, cs)[None], self._rot(K, cs)[None], V[None])[0]
                x = x + F.linear(y.transpose(0, 1).reshape(N, self.H), o)
                del Q, K, V, y
                h = self._norm(x, fn)
                x = x + F.linear(F.silu(F.linear(h, w1)) * F.linear(h, w3), w2)
            pn, mg, wi, wo = self._dev(self._ahead([n + ".weight" for n in (
                "pre_mm_projector_norm", "patch_merger.merging_layer", "vision_language_adapter.w_in",
                "vision_language_adapter.w_out")]))
            x = self._norm(x, pn)
            # a 2x2 square of patches in one vector, channel first (torch's unfold order)
            x = x.view(rows, 2, cols, 2, self.H).permute(0, 2, 4, 1, 3).reshape(rows * cols, self.H * 4)
            x = F.linear(F.gelu(F.linear(F.linear(x, mg), wi), approximate="tanh"), wo)
            return x.float().cpu(), cols, rows
