"""Validate the q4e CPU reference against llama.cpp on the same GGUF.

  python compare_llama.py oracle  --url http://127.0.0.1:8089 --out oracle.json [--n 32]
  python compare_llama.py compare --oracle oracle.json --q4ref bin/q4ref.exe --model M.gguf --work DIR

The oracle step tokenizes the prompts with llama-server and records, for every prefix,
the top-20 next-token log-probabilities. The compare step runs q4ref on the same token
ids, dumps full logits and reports top-1 agreement and log-probability differences.
"""
import argparse, json, math, os, subprocess, sys, urllib.request

PROMPTS = {
    "en": "The quick brown fox jumps over the lazy dog. In computer science, a B-tree is a self-balancing tree data structure that",
    "it": "Quel ramo del lago di Como, che volge a mezzogiorno, tra due catene non interrotte di monti, tutto a seni e a golfi",
    "code": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(",
}


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def top_from_response(resp):
    cp = resp.get("completion_probabilities") or []
    if not cp:
        raise SystemExit("server response has no completion_probabilities: " + json.dumps(resp)[:400])
    first = cp[0]
    items = first.get("top_logprobs") or first.get("probs") or []
    out = []
    for it in items:
        tid = it.get("id", it.get("tok_id"))
        lp = it.get("logprob")
        if lp is None and "prob" in it:
            lp = math.log(max(it["prob"], 1e-30))
        out.append([int(tid), float(lp)])
    return out


def oracle(args):
    res = {}
    for name, text in PROMPTS.items():
        toks = post(args.url + "/tokenize", {"content": text, "add_special": False})["tokens"][: args.n]
        rows = []
        for L in range(1, len(toks) + 1):
            resp = post(args.url + "/completion", {
                "prompt": toks[:L], "n_predict": 1, "n_probs": 20, "temperature": 0.0,
                "cache_prompt": True, "post_sampling_probs": False, "samplers": ["top_k"], "top_k": 1,
            })
            rows.append(top_from_response(resp))
        res[name] = {"tokens": toks, "top": rows}
        print(f"oracle {name}: {len(toks)} tokens", file=sys.stderr)
    with open(args.out, "w") as f:
        json.dump(res, f)


def compare(args):
    import numpy as np
    orc = json.load(open(args.oracle))
    os.makedirs(args.work, exist_ok=True)
    summary = []
    for name, d in orc.items():
        toks = d["tokens"]
        dump = os.path.join(args.work, f"logits_{name}.f32")
        tops = os.path.join(args.work, f"q4ref_{name}.jsonl")
        if not os.path.exists(dump) or args.rerun:
            with open(tops, "w") as fo:
                subprocess.run([args.q4ref, "-m", args.model, "--tokens", ",".join(map(str, toks)), "--top", "5", "--dump", dump],
                               stdout=fo, check=True)
        V = os.path.getsize(dump) // 4 // len(toks)
        logits = np.fromfile(dump, dtype=np.float32).reshape(len(toks), V).astype(np.float64)
        agree, dl, kl, rows = 0, [], [], []
        for p, otop in enumerate(d["top"]):
            lg = logits[p]
            lse = lg.max() + math.log(np.exp(lg - lg.max()).sum())
            ours = lg - lse
            o_ids = [t for t, _ in otop]
            o_lp = np.array([lp for _, lp in otop])
            our_top1 = int(lg.argmax())
            agree += our_top1 == o_ids[0]
            diffs = np.abs(ours[o_ids] - o_lp)
            dl.append(diffs.mean())
            # KL(oracle || ours) restricted to the oracle's top-20, renormalized
            po = np.exp(o_lp); po /= po.sum()
            pq = np.exp(ours[o_ids]); pq /= pq.sum()
            kl.append(float((po * (np.log(po) - np.log(pq))).sum()))
            rows.append((p, o_ids[0], our_top1, float(o_lp[0]), float(ours[o_ids[0]]), float(diffs.max())))
        n = len(d["top"])
        summary.append((name, n, agree, float(np.mean(dl)), float(np.max(dl)), float(np.mean(kl))))
        if args.verbose:
            for r in rows:
                flag = "" if r[1] == r[2] else "  <-- top-1 differs"
                print(f"  {name} pos {r[0]:3d}: llama top1 {r[1]:6d} ({r[3]:+.3f})  q4e top1 {r[2]:6d}  q4e lp(llama top1) {r[4]:+.3f}  max|dlp| {r[5]:.3f}{flag}")
    print(f"{'prompt':6s} {'pos':>4s} {'top1':>9s} {'mean|dlp|':>10s} {'max|dlp|':>9s} {'KL@20':>8s}")
    tot_n = tot_a = 0
    for name, n, a, m, mx, k in summary:
        tot_n += n; tot_a += a
        print(f"{name:6s} {n:4d} {a:4d}/{n:<4d} {m:10.4f} {mx:9.4f} {k:8.5f}")
    print(f"total top-1 agreement: {tot_a}/{tot_n}")


def oracle_vs_oracle(args):
    """Noise floor: compare two llama.cpp runs (e.g. GPU vs CPU) on the shared top-20 ids."""
    a, b = json.load(open(args.a)), json.load(open(args.b))
    print(f"{'prompt':6s} {'pos':>4s} {'top1':>9s} {'mean|dlp|':>10s} {'max|dlp|':>9s}")
    for name in a:
        agree, dl, mx = 0, [], 0.0
        for ta, tb in zip(a[name]["top"], b[name]["top"]):
            agree += ta[0][0] == tb[0][0]
            db = dict((t, lp) for t, lp in tb)
            d = [abs(lp - db[t]) for t, lp in ta if t in db]
            dl.append(sum(d) / len(d)); mx = max(mx, max(d))
        n = len(a[name]["top"])
        print(f"{name:6s} {n:4d} {agree:4d}/{n:<4d} {sum(dl)/len(dl):10.4f} {mx:9.4f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("oracles"); v.add_argument("a"); v.add_argument("b")
    o = sub.add_parser("oracle"); o.add_argument("--url", default="http://127.0.0.1:8089"); o.add_argument("--out", required=True); o.add_argument("--n", type=int, default=32)
    c = sub.add_parser("compare"); c.add_argument("--oracle", required=True); c.add_argument("--q4ref", required=True); c.add_argument("--model", required=True)
    c.add_argument("--work", required=True); c.add_argument("--rerun", action="store_true"); c.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args()
    {"oracle": oracle, "compare": compare, "oracles": oracle_vs_oracle}[a.cmd](a)


if __name__ == "__main__":
    main()
