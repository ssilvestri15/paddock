"""Qwen4 tokenizer rebuilt from the GGUF vocabulary (byte-level BPE, HF `tokenizers`)."""
import json, os
from tokenizers import Tokenizer, Regex, AddedToken, models, pre_tokenizers, decoders
import gguf_meta

# Qwen3.5/Qwen4 pre-tokenizer split (letters keep combining marks; digits one by one)
PATTERN = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
           r"|\s*[\r\n]+|\s+(?!\S)|\s+")


class Q4Tokenizer:
    def __init__(self, gguf_path, cache_dir=None):
        cache = os.path.join(cache_dir or os.path.dirname(os.path.abspath(__file__)), "q4tok_cache.json")
        meta = None
        if os.path.exists(cache):
            self.tk = Tokenizer.from_file(cache)
            with open(cache + ".meta", encoding="utf-8") as f:
                info = json.load(f)
        else:
            meta = gguf_meta.read_meta(gguf_path)
            toks, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
            merges = [tuple(m.split(" ", 1)) for m in meta["tokenizer.ggml.merges"]]
            vocab = {t: i for i, t in enumerate(toks)}
            tk = Tokenizer(models.BPE(vocab, merges, fuse_unk=False, byte_fallback=False, ignore_merges=False))
            tk.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(Regex(PATTERN), behavior="isolated", invert=False),
                pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False)])
            tk.decoder = decoders.ByteLevel()
            tk.add_special_tokens([AddedToken(toks[i], special=True, normalized=False)
                                   for i in range(len(toks)) if types[i] in (3, 4)])
            tk.save(cache)
            info = {"eos": meta["tokenizer.ggml.eos_token_id"], "chat_template": meta.get("tokenizer.chat_template", ""),
                    "n_vocab": len(toks)}
            with open(cache + ".meta", "w", encoding="utf-8") as f:
                json.dump(info, f)
            self.tk = tk
        self.eos = info["eos"]
        self.chat_template = info["chat_template"]
        self.n_vocab = info["n_vocab"]
        self.im_start = self.tk.token_to_id("<|im_start|>")
        self.im_end = self.tk.token_to_id("<|im_end|>")
        self.endoftext = self.tk.token_to_id("<|endoftext|>")
        self._special = set(t.content for t in self.tk.get_added_tokens_decoder().values())

    def encode(self, text, allow_special=True):
        if allow_special:
            return self.tk.encode(text, add_special_tokens=False).ids
        return self.tk.encode(text, add_special_tokens=False, is_pretokenized=False).ids

    def decode(self, ids, skip_special=False):
        return self.tk.decode(ids, skip_special_tokens=skip_special)

    def token_bytes(self, i):
        """Raw bytes of one token (for streaming partial UTF-8)."""
        s = self.tk.id_to_token(i)
        if s is None:
            return b""
        if i >= 248044 or (s.startswith("<") and s.endswith(">") and len(s) > 2 and self.tk.token_to_id(s) == i and s in self._special):
            return s.encode("utf-8")
        return bytes(_BYTE_DEC.get(ch, 0) for ch in s)


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DEC = _bytes_to_unicode()
