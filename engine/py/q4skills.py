"""Skills for the paddock agent, in the same format as Claude's Agent Skills.

A skill is a folder with a SKILL.md: YAML front matter with name and description, then the instructions.
The folder may hold other files (scripts, references) that the instructions point to.

    ~/.paddock/skills/rapporto/SKILL.md
    ---
    name: rapporto
    description: Writes a weekly report from the git log of a repository.
    ---
    # How to write the report
    ...

The agent's system prompt lists name and description of each skill; the full text is loaded only when needed,
with the skill tool (or by the user with /<name> in the message), as in Claude.
Searched folders: <workspace>/.paddock/skills, ~/.paddock/skills, plus any given with --skills.
A skill found earlier in that order hides one with the same name found later.
"""
import os, re

MAX_SKILL = 24000


def _front_matter(text):
    m = re.match(r"﻿?---\s*\n(.*?)\n---\s*\n?", text, re.S)
    if not m:
        return {}, text
    meta, key = {}, None
    for line in m.group(1).splitlines():
        kv = re.match(r"^([A-Za-z_][\w-]*)\s*:\s*(.*)$", line)
        if kv:
            key, val = kv.group(1).lower(), kv.group(2).strip()
            meta[key] = "" if val in (">", "|", ">-", "|-") else val
        elif key and line.strip():
            meta[key] = (meta[key] + " " + line.strip()).strip()
    for k, v in meta.items():
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            meta[k] = v[1:-1]
    return meta, text[m.end():]


def dirs(workspace, extra=()):
    out = [os.path.join(workspace, ".paddock", "skills"), os.path.join(os.path.expanduser("~"), ".paddock", "skills")]
    return [os.path.normpath(os.path.abspath(os.path.expanduser(d))) for d in out + list(extra)]


def find(workspace, extra=()):
    """name -> {"name", "description", "path", "dir"} for every skill found."""
    skills = {}
    for d in dirs(workspace, extra):
        if not os.path.isdir(d):
            continue
        for e in sorted(os.scandir(d), key=lambda e: e.name.lower()):
            fp = os.path.join(e.path, "SKILL.md")
            if not e.is_dir() or not os.path.isfile(fp):
                continue
            try:
                with open(fp, encoding="utf-8", errors="replace") as f:
                    meta, _ = _front_matter(f.read(8192))
            except OSError:
                continue
            name = re.sub(r"[^\w-]", "-", (meta.get("name") or e.name).strip().lower())
            if name and name not in skills:
                skills[name] = {"name": name, "description": meta.get("description", "").strip()[:400],
                                "path": fp, "dir": e.path}
    return skills


def load(skill):
    with open(skill["path"], encoding="utf-8", errors="replace") as f:
        _, body = _front_matter(f.read())
    files = []
    for dp, dns, fns in os.walk(skill["dir"]):
        dns[:] = [d for d in dns if not d.startswith(".")]
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), skill["dir"])
            if rel != "SKILL.md":
                files.append(rel)
            if len(files) >= 50:
                break
    body = body.strip()
    if len(body) > MAX_SKILL:
        body = body[:MAX_SKILL] + "\n[... skill truncated]"
    out = "Skill %s (folder %s)\n\n%s" % (skill["name"], skill["dir"], body)
    if files:
        out += "\n\nOther files of the skill (read them with read, paths relative to its folder):\n" + \
               "\n".join("- " + f for f in sorted(files))
    return out
