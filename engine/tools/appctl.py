"""appctl.py: drives the paddock app window from the command line, through the Chrome DevTools Protocol that
paddock.exe opens with --debug (or debug_port= in paddock.ini). Meant for automated checks of the GUI: it takes
screenshots, reads the text on screen, runs JavaScript in the page, clicks and types like a user.

    paddock.exe --debug                 # DevTools Protocol on 127.0.0.1:9333
    python appctl.py shot gui.png       # screenshot of the window's page
    python appctl.py text               # the visible text
    python appctl.py eval "st.running"  # a JavaScript expression in the page (awaited), printed as JSON
    python appctl.py click "#send"      # a mouse click in the middle of an element
    python appctl.py type "ciao"        # text typed at the cursor
    python appctl.py key Enter --shift  # a key, with --shift, --ctrl, --alt
    python appctl.py wait ".msg.user"   # waits for an element (10 s, or --timeout S)

--port P picks another port. Needs the websockets package. The port listens on 127.0.0.1 only, and only when
paddock was started with --debug: it gives full control of the window, so leave it off in daily use."""
import argparse
import base64
import json
import sys
import time
import urllib.request

from websockets.sync.client import connect

KEYS = {"Enter": 13, "Escape": 27, "Tab": 9, "Backspace": 8, "ArrowUp": 38, "ArrowDown": 40, "ArrowLeft": 37,
        "ArrowRight": 39, "Delete": 46, "Home": 36, "End": 35}


class Page:
    def __init__(self, port):
        try:
            targets = json.load(urllib.request.urlopen("http://127.0.0.1:%d/json" % port, timeout=3))
        except OSError as ex:
            sys.exit("paddock non risponde sulla porta %d: avvialo con paddock.exe --debug (%s)" % (port, ex))
        pages = [t for t in targets if t.get("type") == "page" and t.get("url", "").startswith("http://127.0.0.1")]
        if not pages:
            sys.exit("nessuna pagina di paddock aperta (la finestra ha già caricato l'interfaccia?)")
        self.ws = connect(pages[0]["webSocketDebuggerUrl"], max_size=64 << 20, open_timeout=5)
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            m = json.loads(self.ws.recv(timeout=60))
            if m.get("id") == self.n:
                if "error" in m:
                    raise RuntimeError("%s: %s" % (method, m["error"].get("message")))
                return m.get("result", {})

    def eval(self, expr):
        r = self.call("Runtime.evaluate", expression=expr, awaitPromise=True, returnByValue=True, replMode=True)
        if r.get("exceptionDetails"):
            d = r["exceptionDetails"]
            raise RuntimeError((d.get("exception") or {}).get("description") or d.get("text"))
        return (r.get("result") or {}).get("value")

    def center(self, sel):
        r = self.eval("(() => { const e = document.querySelector(%s); if (!e) return null; e.scrollIntoView({block: 'nearest'});"
                      " const b = e.getBoundingClientRect(); return [b.x + b.width / 2, b.y + b.height / 2]; })()" % json.dumps(sel))
        if not r:
            raise RuntimeError("elemento non trovato: " + sel)
        return r

    def click(self, sel):
        x, y = self.center(sel)
        for t in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", type=t, x=x, y=y, button="left", clickCount=1)

    def key(self, name, shift=False, ctrl=False, alt=False):
        mods = (1 if alt else 0) | (2 if ctrl else 0) | (8 if shift else 0)
        code = KEYS.get(name, ord(name.upper()[0]) if len(name) == 1 else 0)
        base = {"key": name, "code": name if name in KEYS else "Key" + name.upper(), "windowsVirtualKeyCode": code,
                "modifiers": mods}
        if name == "Enter":
            base["text"] = "\r"
        self.call("Input.dispatchKeyEvent", type="keyDown", **base)
        self.call("Input.dispatchKeyEvent", type="keyUp", **{k: v for k, v in base.items() if k != "text"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--port", type=int, default=9333)
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--ctrl", action="store_true")
    ap.add_argument("--alt", action="store_true")
    ap.add_argument("cmd", choices=["shot", "text", "eval", "click", "type", "key", "wait"])
    ap.add_argument("arg", nargs="?")
    a = ap.parse_args()
    p = Page(a.port)
    try:
        if a.cmd == "shot":
            r = p.call("Page.captureScreenshot", format="png")
            out = a.arg or "paddock.png"
            with open(out, "wb") as f:
                f.write(base64.b64decode(r["data"]))
            print(out)
        elif a.cmd == "text":
            print(p.eval("document.body.innerText"))
        elif a.cmd == "eval":
            print(json.dumps(p.eval(a.arg), ensure_ascii=False, indent=1))
        elif a.cmd == "click":
            p.click(a.arg)
        elif a.cmd == "type":
            p.call("Input.insertText", text=a.arg)
        elif a.cmd == "key":
            p.key(a.arg, a.shift, a.ctrl, a.alt)
        elif a.cmd == "wait":
            t0 = time.time()
            while not p.eval("!!document.querySelector(%s)" % json.dumps(a.arg)):
                if time.time() - t0 > a.timeout:
                    sys.exit("non è comparso: " + a.arg)
                time.sleep(0.2)
    except RuntimeError as ex:
        sys.exit(str(ex))


if __name__ == "__main__":
    main()
