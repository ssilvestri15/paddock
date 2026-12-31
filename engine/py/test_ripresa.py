"""What a chat does after the GPU context broke (Agent.park / unpark), without a model: python test_ripresa.py MODEL.gguf"""
import os, sys, tempfile, time, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4agent, q4sched, q4server, q4tok

q4tok.Q4Tokenizer = (lambda t: lambda model: t)(q4tok.Q4Tokenizer(sys.argv[1]))      # read once
TOK = q4tok.Q4Tokenizer("")


class Srv(q4server.Server):
    def _new_engine(self):
        return types.SimpleNamespace(par=None, always_thinks=False)


def agent(store, ws, script):
    """script: one entry per generation: "gpu" (the GPU breaks), or (content, tool call text)."""
    srv = Srv(types.SimpleNamespace(
        model="", variant="normal", override=None, uncensored=None, nano=None, nano_edit=None, ctx=100000, api_thinking="auto",
        api_effort="auto", kv_cache_gb=0, name="x", workspace=ws, sessions=store, skills=None, idle_compact=0, whisper="",
        mcp_config=os.path.join(store, "none.mcp"), lan_dir="", presence_penalty=0))
    srv.supervised, a = True, srv.agent
    a.seen = []

    def generate(c, emit, opts, **k):
        a.seen.append(TOK.decode(c.tokens))
        x = script.pop(0)
        if x == "gpu":
            raise q4sched.GpuLost("CUDA error: out of memory")
        c.tokens = c.tokens + a._enc(x[0] + x[1])
        c.open = True
        emit({"type": "content", "text": x[0]})
        return {"reasoning": "", "content": x[0], "mode": "tool" if x[1] else "content"}, x[1], "stop"
    a._generate = generate
    return a


def call(name, **args):
    return "<tool_call>\n<function=%s>\n%s</function>\n</tool_call>" % (
        name, "".join("<parameter=%s>\n%s\n</parameter>\n" % kv for kv in args.items()))


def wait(f, t=20):
    end = time.time() + t
    while not f():
        assert time.time() < end, "timeout"
        time.sleep(0.02)


def crash(a, sid):
    r = a.runs[sid]
    wait(lambda: r.parked or r.done or r.phase == "tools")
    assert not r.done, r.events
    a.park(0.5)


def case(name, message, first, second, check, during=None, steer=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        store, ws = os.path.join(d, "s"), os.path.join(d, "w")
        os.makedirs(ws)
        a = agent(store, ws, list(first))
        s = q4agent.Session("agent", "low", ws)
        s.approval = "auto"
        if during:
            during(a)
        a.start(s, message)
        if steer:
            a.runs[s.id].steer.append({"id": "x", "text": steer})
        crash(a, s.id)
        assert q4agent.Agent.parked_variant(store) == "normal"
        b = agent(store, ws, list(second))
        b.unpark()
        t = b.get(s.id)
        wait(lambda: s.id not in b.runs or b.runs[s.id].done and not b.pending.get(s.id))
        assert not os.path.exists(b._parked_file())
        check(b, t)
        print("ok", name)


texts = lambda t, k: [i.get("text") for i in t.items if i["type"] == k]


def plain(b, t):
    assert len(texts(t, "user")) == 1 and texts(t, "content")[-1] == "fine"
    assert b.seen[0].count("ciao") == 1 and texts(t, "notice").count(q4agent.LOST_GPU_NOTICE) == 1


def goal(b, t):
    assert "resumed the goal" not in b.seen[0] and t.goal["status"] == "blocked", t.goal


def lost(b, t):
    assert "Interrupted: the program" in b.seen[0] and b.seen[0].rstrip().endswith("<think>") or "assistant" in b.seen[0][-60:]


def queued(b, t):
    assert texts(t, "user")[-1] == "e poi", t.items


case("messaggio semplice", "ciao", ["gpu"], [("fine", "")], plain)
case("dopo uno strumento", "ciao", [("a", call("list", path=".")), "gpu"], [("fine", "")], plain)
case("obiettivo", "/goal prova", [("a", call("list", path=".")), "gpu"],
     [("", call("goal_done", achieved="false", evidence="x")), ("fine", "")], goal)


def slow(a):
    a._call = lambda *k, **kw: (time.sleep(3), ("x", True))[1]


case("strumento in corso", "ciao", [("a", call("list", path="."))], [("fine", "")], lost, during=slow)
case("messaggio in coda", "ciao", ["gpu"], [("fine", ""), ("fine", "")], queued, steer="e poi")

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:             # always at the same step: it gives up
    a = agent(d, d, ["gpu"])
    s = q4agent.Session("agent", "low", d)
    a.start(s, "ciao")
    crash(a, s.id)
    for n in range(2):
        a = agent(d, d, ["gpu"])
        a.unpark()
        crash(a, s.id)
    a = agent(d, d, [])
    a.unpark()
    assert s.id not in a.runs and a.get(s.id).items[-1]["type"] == "error", a.get(s.id).items[-3:]
    print("ok tre volte allo stesso punto")
sys.stdout.flush()
os._exit(0)
