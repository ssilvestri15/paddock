"""The pictures attached to the chats (~/.paddock/images), one file each, named after the SHA-256 of its bytes.

In a message's text a picture is the mark [[image:<32 hex digits>]]: it goes through the queue, the steering and the
saved chats like any other text. In the prompt it becomes, in Qwen4's format, <|vision_start|> + the same digits +
enough <|image_pad|> to take as many tokens as it does in the engine + <|vision_end|>: the lengths the agent counts are then the real ones, and the
engine finds the file by the digits. Pictures that come through the /v1 API are kept in a small cache of their own.
"""
import base64, functools, hashlib, io, os, re, urllib.parse

MARK = re.compile(r"\[\[image:([0-9a-f]{32})\]\]")
SPAN = re.compile(r"<\|vision_start\|>([0-9a-f]{32})(?:<\|image_pad\|>)+<\|vision_end\|>")
BLIND = "[image not shown: this model reads text only]"
MAX_BYTES = 30 << 20
API_BYTES = 200 << 20                      # pictures of API requests kept on disk
TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp", "GIF": "image/gif", "BMP": "image/bmp"}


def marks(text):
    """SPANs back to marks: for a text that goes through _user_turn again."""
    return SPAN.sub(lambda m: "[[image:%s]]" % m.group(1), text)


class Images:
    def __init__(self, directory):
        self.dir, self.api = directory, os.path.join(directory, "api")
        os.makedirs(self.api, exist_ok=True)
        self.size = functools.lru_cache(4096)(self._size)

    def put(self, data, api=False):
        """Checks and stores a picture; returns its digits."""
        from PIL import Image
        if len(data) > MAX_BYTES:
            raise ValueError("immagine troppo grande (al massimo %d MB)" % (MAX_BYTES >> 20))
        try:
            im = Image.open(io.BytesIO(data))
            kind = im.format
            im.load()
        except Exception:
            kind = None
        if kind not in TYPES:
            raise ValueError("immagine non leggibile: servono PNG, JPEG, WebP, GIF o BMP")
        h = hashlib.sha256(data).hexdigest()[:32]
        if not api or not self.path(h):
            p = os.path.join(self.api if api else self.dir, h)
            if not os.path.exists(p):
                with open(p + ".tmp", "wb") as f:
                    f.write(data)
                os.replace(p + ".tmp", p)
            if api:
                self._trim(h)
        return h

    def _trim(self, keep):
        fs = sorted((os.path.join(self.api, f) for f in os.listdir(self.api)), key=os.path.getmtime)
        size = sum(map(os.path.getsize, fs))
        for p in fs:
            if size <= API_BYTES:
                break
            if os.path.basename(p) != keep:
                size -= os.path.getsize(p)
                os.remove(p)

    def path(self, h):
        if re.fullmatch(r"[0-9a-f]{32}", h or ""):
            for d in (self.dir, self.api):
                if os.path.exists(os.path.join(d, h)):
                    return os.path.join(d, h)
        return None

    def read(self, h):
        with open(self.path(h) or os.path.join(self.dir, h), "rb") as f:
            return f.read()

    def mime(self, h):
        from PIL import Image
        with Image.open(self.path(h)) as im:
            return TYPES.get(im.format, "application/octet-stream")

    def _size(self, h):
        """Width and height as seen upright."""
        from PIL import Image
        with Image.open(self.path(h)) as im:
            w, t = im.size, im.getexif().get(274, 1)
        return (w[1], w[0]) if t in (5, 6, 7, 8) else w

    def span(self, h, engine):
        """The prompt text of a picture for the engine in use."""
        count = getattr(engine, "image_tokens", None)
        if not count:
            return BLIND
        if not self.path(h):
            return "[image no longer available]"
        return "<|vision_start|>%s%s<|vision_end|>" % (h, "<|image_pad|>" * max(1, count(*self.size(h)) - 10))

    def expand(self, text, engine):
        return MARK.sub(lambda m: self.span(m.group(1), engine), text)

    def from_part(self, part, engine):
        """A content part of an API request (OpenAI's image_url, Anthropic's image) -> prompt text. Only pictures sent
        inside the request: paddock does not fetch addresses."""
        src = part.get("source") or {}
        if src.get("type") == "base64":
            b64 = src.get("data", "")
        else:
            u = part.get("image_url")
            u = u.get("url", "") if isinstance(u, dict) else (u or src.get("url") or "")
            head, _, b64 = u.partition(",")
            if not head.startswith("data:") or not head.endswith(";base64"):
                raise ValueError("paddock reads only images sent in the request as base64")
            b64 = urllib.parse.unquote(b64)
        if not getattr(engine, "image_tokens", None):
            return BLIND
        return self.span(self.put(base64.b64decode(b64), api=True), engine)

    def forget(self, text, others):
        """Deletes the pictures of a deleted chat that none of the other saved chats (their files) shows."""
        gone = set(MARK.findall(text))
        for fp in others if gone else ():
            try:
                with open(fp, encoding="utf-8") as f:
                    gone -= set(MARK.findall(f.read()))
            except OSError:
                return
        for h in gone:
            p = os.path.join(self.dir, h)
            if os.path.exists(p):
                os.remove(p)
