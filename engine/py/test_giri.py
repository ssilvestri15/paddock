"""When the harness says the model is going in circles, and what the goal's verifier can do: python test_giri.py"""
import os, sys, tempfile, types
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q4agent as q

A = q.Agent.__new__(q.Agent)


def course(steps):
    """steps: ("write"|"edit", file) | ("read", file) | ("run", command, output) | ("think",). Steps of each notice."""
    with tempfile.TemporaryDirectory() as d:
        c, told, n = types.SimpleNamespace(workspace=d), [], 0
        for i, (kind, *a) in enumerate(steps):
            if kind in ("write", "edit"):
                n += 1
                with open(os.path.join(d, a[0]), "a") as f:
                    f.write("x" * n)
            if kind == "run":
                A._watch_course(c, "shell", {"command": a[0]}, a[1])
            elif kind != "think":
                A._watch_course(c, kind, {"path": a[0]})
            if "told" in A._course_note([True], i, 10 ** 9, {"recent": []}, lambda e: told.append("told"), c) or \
                    len(told) > len(set(told)) or told[-1:] == ["told"]:
                told[-1:] = [i + 1]
        return told


OLD = [("edit", "core.c")]                                   # a file that was there before this work
TEST = [("run", "clang -O2 core.c t.c -o t.exe; ./t.exe", "all passed")]
TEST2 = [("run", "clang -O0 -g core.c t.c -o t.exe; ./t.exe", "all passed\n[exit code 0]")]
BETTER = [("run", "clang -O2 core.c t.c -o t.exe; ./t.exe", "screen changed")]
LOOP = [("read", "core.c"), ("think",), ("think",)]
start = OLD + TEST + [("read", "core.c")]

assert q._run_key("cd x; clang a.c -o a.exe && ./a.exe  1") == "./a.exe 1"
assert q._run_key("clang a.c -o a.exe") == "" and q._run_key("python make_map.py") == "python make_map.py"
plain = course(start + LOOP * 12)
assert plain and plain[0] <= 36, plain
# a correction that changes nothing (same test, same output) does not put the notice off...
useless = course(start + LOOP * 8 + OLD + TEST2 + LOOP * 5)
assert useless and useless[0] <= 40, useless
assert course(start + LOOP * 8 + OLD + OLD + TEST + LOOP * 5)[0] <= 41         # nor do two in a row
# ...one that changes the result does, and so does one nothing has judged yet
assert not course(start + LOOP * 8 + OLD + BETTER + LOOP * 5)
assert not course(start + LOOP * 8 + OLD + LOOP * 5)
# a probe rewritten in between: another output says nothing of the correction, the count is not taken up either
assert not course(start + LOOP * 8 + OLD + [("write", "probe.c")] + BETTER + LOOP * 5)
# steady work is left alone
assert not course((OLD + [("read", "core.c")] + BETTER + TEST) * 30)

# the verifier runs what it checks, with the same approvals, and cannot edit
seen = {}


def child(s, c, v, system, task, emit, opts, steps, readonly=False):
    seen.update(tools=v.tools, task=task)
    return "NOT VERIFIED\nthe program stops at the menu"


q.q4skills.find = lambda *a, **k: {}
A.skill_dirs, A._mcp_names, A._run_child = [], lambda: [], child
A.srv = types.SimpleNamespace(engine=types.SimpleNamespace(image_tokens=len))       # a model that sees
goal = {"text": "G", "status": "active"}
ok, out = A._goal_done(types.SimpleNamespace(goal=goal, effort="high"), types.SimpleNamespace(aid="", workspace="."),
                       {"achieved": True, "evidence": "E"}, lambda e: None, {})
assert not ok and "stops at the menu" in out and goal["checks_failed"] == 1
assert {"shell", "view_image"} <= set(seen["tools"]) and not {"write", "edit", "spawn_agent"} & set(seen["tools"])
assert A._needs_ok(types.SimpleNamespace(approval="ask"), "shell") and "what it IS" in seen["task"]
print("ok")
