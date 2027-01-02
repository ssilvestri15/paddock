"""The pictures of the chats without a model: marks, prompt spans, ids, saved files. Run: python test_immagini.py"""
import base64, io, os, sys, tempfile, types
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path += [HERE, os.path.join(HERE, "..", "nano")]
from PIL import Image
import nano_vis as V, q4agent, q4anthropic, q4images as Q, q4nano, q4tok

bad = 0


def ok(name, cond):
    global bad
    bad += not cond
    print("ok " if cond else "NO ", name)


def png(w, h, c="red", fmt="PNG", **k):
    b = io.BytesIO(); Image.new("RGB", (w, h), c).save(b, fmt, **k); return b.getvalue()


ok("griglia", [V.grid(*s) for s in ((560, 420), (28, 29), (1, 1), (1540, 1540), (3000, 3000), (4000, 100))]
   == [(20, 15), (1, 2), (1, 1), (55, 55), (55, 55), (55, 2)])
with tempfile.TemporaryDirectory() as d:
    im = Q.Images(d)
    eye = types.SimpleNamespace(image_tokens=lambda w, h: (V.grid(w, h)[0] + 1) * V.grid(w, h)[1])
    a, b = im.put(png(560, 420)), im.put(png(300, 200, "blue"))
    ex = Image.Exif(); ex[274] = 6
    ok("foto girata (EXIF)", im.size(im.put(png(200, 100, fmt="JPEG", exif=ex))) == (100, 200)
       and V.open_image(png(200, 100, fmt="JPEG", exif=ex)).size == (100, 200))
    for name, data in (("file qualsiasi", b"<svg onload=alert(1)>"), ("immagine troncata", png(900, 900)[:300])):
        try:
            im.put(data); ok(name + " rifiutato", False)
        except ValueError:
            ok(name + " rifiutato", True)
    ok("percorsi strani", im.path("../" + a) is None and im.path("") is None)
    text = "[[image:%s]]\nche cos'è? [[image:%s]]" % (a, b)
    full = im.expand(text, eye)
    ok("segni e ritorno", Q.marks(full) == text and len(Q.SPAN.findall(full)) == 2)
    ok("modello che non vede", im.expand(text, object()).count(Q.BLIND) == 2)
    tok = q4tok.Q4Tokenizer("")
    ids = tok.encode(full)
    ok("andata e ritorno dai token di Qwen", tok.decode(ids) == full)

    S = {"[IMG_BREAK]": 12, "[IMG_END]": 13}
    e = q4nano.NanoEngine.__new__(q4nano.NanoEngine)
    e.images, e.S, e.img_sha, e.enc = im, S, {}, lambda s: [5000 + c for c in s.encode()]
    n = e._user(full)
    n1 = [t for t in n if V.is_img(t) and V.key_of(t) == V.key(a)]
    ok("posizioni", [t & 4095 for t in n1] == list(range(300)) and n.count(12) == 14 + 7 and n.count(13) == 2)
    ok("testo intorno", bytes(t - 5000 for t in n if 5000 <= t < V.IMG0).decode() == "che cos'è? ")
    ok("lunghezza contata", 0 <= len(ids) - len(n) < 60)
    ok("numeri in 32 bit", max(n) < 1 << 31)
    # the same text split in other tokens after a picture: the engine's split is kept
    e.tk = types.SimpleNamespace(nspecial=1000, bytes_of=[b""] * 1000 + [b"a", b"b", b"ab"])
    e.nhist, e.enc = n1[:5] + [13, 1002], lambda s: [1000 if c == "a" else 1001 for c in s]
    ok("divisione dei token conservata", e._keep_split(n1[:5] + [13, 1000, 1001, 7]) == n1[:5] + [13, 1002, 7])
    ok("immagine diversa, token diversi", e._keep_split([n[-1]] + [1000]) == [n[-1], 1000])

    # view_image: the picture enters only through its own result, never through a mark found in a file
    ag = q4agent.Agent.__new__(q4agent.Agent)
    ag.srv = types.SimpleNamespace(images=im, engine=eye, tok=tok)
    c = q4agent.Conv("agent", "off", d, ["view_image"])
    with open(os.path.join(d, "foto.png"), "wb") as f:
        f.write(png(560, 420))
    good, out = ag._exec(None, c, "view_image", {"path": "foto.png"}, None, {})
    ok("view_image", good and Q.MARK.match(out).group(1) == a and "560 x 420" in out)
    ok("solo dal suo risultato", len(Q.SPAN.findall(tok.decode(ag._tool_turn(out, True)))) == 1
       and not Q.SPAN.findall(tok.decode(ag._tool_turn(out))))
    ok("file mancante o non immagine", not ag._exec(None, c, "view_image", {"path": "no.png"}, None, {})[0]
       and not ag._exec(None, c, "view_image", {"path": "."}, None, {})[0] and not ag._exec(None, c, "view_image", {}, None, {})[0])
    ag.srv.engine = object()
    ok("modello cieco", not ag._exec(None, c, "view_image", {"path": "foto.png"}, None, {})[0])
    ok("offerto solo a chi vede", all("view_image" in q4agent.toolset(k, r, sees=True) and "view_image" not in q4agent.toolset(k, r)
                                      for k in ("agent", "lead", "worker", "sub") for r in (False, True)))

    b64 = base64.b64encode(png(100, 80, "green")).decode()
    part = lambda p: im.from_part(p, eye)
    o = part({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
    req = q4anthropic.to_openai({"messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}}, {"type": "text", "text": "ciao"}]}]}, part)
    ok("API OpenAI e Anthropic", Q.SPAN.fullmatch(o) and req["messages"][0]["content"] == o + "\nciao")
    try:
        part({"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}}); ok("indirizzi non seguiti", False)
    except ValueError:
        ok("indirizzi non seguiti", True)
    other = os.path.join(d, "altra.json")
    with open(other, "w") as f:
        f.write("[[image:%s]]" % b)
    im.forget(text, [other])
    ok("chat eliminata: via solo le sue", im.path(a) is None and im.path(b) is not None)
print("errori:", bad)
sys.exit(bool(bad))
