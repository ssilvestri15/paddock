"""Minimal MCP (Model Context Protocol) client for the paddock agent.

Reads a config in the same format as Claude Desktop's claude_desktop_config.json:

    {"mcpServers": {
        "files":  {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/dati"],
                   "env": {"KEY": "value"}},
        "remoto": {"url": "http://127.0.0.1:9000/mcp", "headers": {"Authorization": "Bearer ..."}},
        "lento":  {"command": "python", "args": ["server.py"], "autoApprove": ["search"], "disabled": false}}}

Transports: stdio (newline-delimited JSON-RPC on the child's stdin/stdout) and streamable HTTP (JSON-RPC POSTs,
answered with JSON or with an SSE stream). Only tools are used (tools/list, tools/call); resources and prompts
are not. The agent sees each tool as mcp__<server>__<tool>. Every MCP tool waits for the user's approval unless
the server's config lists it in autoApprove (MCP tool annotations come from the server and are not trusted).
"""
import atexit, json, os, re, shutil, subprocess, threading, urllib.error, urllib.request

PROTOCOL = "2025-06-18"
CLIENT = {"name": "paddock", "version": "1.0"}
TIMEOUT = 120


class McpError(Exception):
    pass


class _Stdio:
    def __init__(self, cfg):
        cmd = cfg["command"]
        exe = shutil.which(cmd) or cmd          # npx -> npx.cmd on Windows
        env = dict(os.environ, **{k: str(v) for k, v in (cfg.get("env") or {}).items()})
        self.p = subprocess.Popen([exe] + [str(a) for a in cfg.get("args") or []], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=cfg.get("cwd"),
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.pending, self.lock, self.stderr = {}, threading.Lock(), []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._drain, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue                         # a server that logs to stdout
            if isinstance(msg, dict) and "id" in msg and ("result" in msg or "error" in msg):
                slot = self.pending.get(msg["id"])
                if slot:
                    slot[1] = msg
                    slot[0].set()
        for slot in list(self.pending.values()):  # the process ended: wake the waiters
            slot[0].set()

    def _drain(self):
        for line in self.p.stderr:
            self.stderr = (self.stderr + [line.decode("utf-8", "replace").rstrip()])[-20:]

    def send(self, msg):
        with self.lock:
            self.p.stdin.write((json.dumps(msg) + "\n").encode("utf-8"))
            self.p.stdin.flush()

    def request(self, msg, timeout):
        slot = [threading.Event(), None]
        self.pending[msg["id"]] = slot
        try:
            self.send(msg)
            if not slot[0].wait(timeout):
                raise McpError("no answer within %d s" % timeout)
            if slot[1] is None:
                raise McpError("the server exited" + (": " + self.stderr[-1] if self.stderr else ""))
            return slot[1]
        finally:
            self.pending.pop(msg["id"], None)

    def close(self):
        try:
            self.p.kill()
        except Exception:  # noqa: BLE001
            pass


class _Http:
    def __init__(self, cfg):
        self.url, self.headers, self.sid = cfg["url"], dict(cfg.get("headers") or {}), None

    def _post(self, msg, timeout):
        h = dict(self.headers, **{"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                                  "MCP-Protocol-Version": PROTOCOL})
        if self.sid:
            h["Mcp-Session-Id"] = self.sid
        req = urllib.request.Request(self.url, data=json.dumps(msg).encode("utf-8"), headers=h, method="POST")
        try:
            r = urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as ex:
            raise McpError("HTTP %d: %s" % (ex.code, ex.read(500).decode("utf-8", "replace")))
        self.sid = r.headers.get("Mcp-Session-Id") or self.sid
        return r

    def send(self, msg):
        self._post(msg, 30).read()

    def request(self, msg, timeout):
        r = self._post(msg, timeout)
        if "text/event-stream" in (r.headers.get("Content-Type") or ""):
            data = []
            for raw in r:                                 # SSE: events end with a blank line
                line = raw.decode("utf-8", "replace").rstrip("\r\n")
                if line.startswith("data:"):
                    data.append(line[5:].lstrip())
                elif not line and data:
                    try:
                        ev = json.loads("\n".join(data))
                    except ValueError:
                        ev = None
                    data = []
                    if isinstance(ev, dict) and ev.get("id") == msg["id"]:
                        r.close()
                        return ev
            raise McpError("the SSE stream ended without an answer")
        return json.loads(r.read().decode("utf-8"))

    def close(self):
        pass


class Server:
    def __init__(self, name, cfg):
        self.name, self.cfg = name, cfg
        self.tools, self.status, self.error, self.t = [], "starting", "", None
        self.nid = 0

    def _req(self, method, params=None, timeout=TIMEOUT):
        self.nid += 1
        msg = {"jsonrpc": "2.0", "id": self.nid, "method": method}
        if params is not None:
            msg["params"] = params
        ans = self.t.request(msg, timeout)
        if "error" in ans:
            e = ans["error"]
            raise McpError("%s (code %s)" % (e.get("message", "error"), e.get("code")))
        return ans.get("result") or {}

    def start(self):
        try:
            self.t = _Http(self.cfg) if self.cfg.get("url") else _Stdio(self.cfg)
            self._req("initialize", {"protocolVersion": PROTOCOL, "capabilities": {}, "clientInfo": CLIENT}, 60)
            self.t.send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            tools, cursor = [], None
            while True:
                res = self._req("tools/list", {"cursor": cursor} if cursor else {}, 60)
                tools += res.get("tools") or []
                cursor = res.get("nextCursor")
                if not cursor:
                    break
            self.tools, self.status = tools, "ready"
        except Exception as ex:  # noqa: BLE001
            self.status, self.error = "error", "%s: %s" % (type(ex).__name__, ex)
            if self.t:
                self.t.close()

    def call(self, tool, args):
        res = self._req("tools/call", {"name": tool, "arguments": args})
        out = []
        for c in res.get("content") or []:
            if c.get("type") == "text":
                out.append(c.get("text", ""))
            elif c.get("type") == "resource":
                r = c.get("resource") or {}
                out.append(r.get("text") or "[resource %s]" % r.get("uri", ""))
            elif c.get("type") == "resource_link":
                out.append("[resource link %s]" % c.get("uri", ""))
            else:
                out.append("[%s content, %s]" % (c.get("type"), c.get("mimeType", "")))
        if not out and res.get("structuredContent") is not None:
            out.append(json.dumps(res["structuredContent"], ensure_ascii=False))
        return not res.get("isError"), "\n".join(out) or "(no output)"


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


class Manager:
    """Starts the configured servers in the background and maps mcp__server__tool names to them."""
    def __init__(self, path):
        self.path, self.servers, self.map, self.config_error = path, {}, {}, ""
        self.ready = threading.Event()
        cfg = {}
        if path and os.path.exists(path):
            try:
                with open(path, encoding="utf-8") as f:
                    cfg = json.load(f).get("mcpServers") or {}
            except Exception as ex:  # noqa: BLE001
                self.config_error = "%s: %s" % (type(ex).__name__, ex)
        for name, sc in cfg.items():
            if isinstance(sc, dict) and not sc.get("disabled") and (sc.get("command") or sc.get("url")):
                self.servers[name] = Server(name, sc)
        atexit.register(self.close)
        threading.Thread(target=self._start_all, daemon=True).start()

    def _start_all(self):
        ths = [threading.Thread(target=s.start, daemon=True) for s in self.servers.values()]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        for s in self.servers.values():
            for t in s.tools:
                self.map["mcp__%s__%s" % (_safe(s.name), _safe(t["name"]))[:64]] = (s, t)
        self.ready.set()

    def schemas(self):
        """Tool schemas for the agent, in the shape of the built-in ones."""
        self.ready.wait(90)
        out = []
        for full, (s, t) in self.map.items():
            params = t.get("inputSchema") or {"type": "object", "properties": {}}
            params.setdefault("properties", {})
            desc = (t.get("description") or t.get("title") or t["name"]).strip()
            out.append({"name": full, "description": "[MCP %s] %s" % (s.name, desc[:1000]), "parameters": params})
        return out

    def needs_approval(self, full):
        s, t = self.map[full]
        return t["name"] not in (s.cfg.get("autoApprove") or [])

    def call(self, full, args):
        s, t = self.map[full]
        if s.status != "ready":
            return False, "the MCP server %s is not available: %s" % (s.name, s.error or s.status)
        try:
            return s.call(t["name"], args)
        except Exception as ex:  # noqa: BLE001
            return False, "MCP %s: %s: %s" % (s.name, type(ex).__name__, ex)

    def info(self):
        return {"config": self.path, "config_error": self.config_error,
                "servers": [{"name": s.name, "status": s.status, "error": s.error,
                             "tools": [t["name"] for t in s.tools]} for s in self.servers.values()]}

    def close(self):
        for s in self.servers.values():
            if s.t:
                s.t.close()
