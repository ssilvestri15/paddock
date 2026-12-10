"""A/B: alternating processes (python ab.py ROUNDS), new default vs old-engine configuration. Decode = 4 steady runs per process
(the first, cold run is reported apart); prefill = 2048 tokens of code; VRAM = nvidia-smi peak."""
import json, os, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
CFG = {"nuovo": {"Q4E_EXPERTS": "1100"},
       "vecchio": {"Q4E_EXPERTS": "1321", "Q4E_KV_FULL": "1", "Q4E_F32_KEEP": "1", "Q4E_EMBD_GPU": "1", "Q4E_NO_BB": "1"}}
res = {k: {"cold": [], "dec": [], "pre": [], "vram": []} for k in CFG}
for r in range(int(sys.argv[1])):
    for k, env in CFG.items():
        out = subprocess.run([sys.executable, os.path.join(HERE, "abrun.py")], env=dict(os.environ, **env), capture_output=True, text=True).stdout
        j = json.loads(out.strip().splitlines()[-1])
        res[k]["cold"].append(j["dec"][0]); res[k]["dec"] += j["dec"][1:]; res[k]["pre"].append(j["pre"]); res[k]["vram"].append(j["vram"])
        print(r, k, j, flush=True)
for k, v in res.items():
    d = v["dec"]; m = statistics.mean(d); se = statistics.stdev(d) / len(d) ** .5
    print("%s: generazione a regime %.2f ± %.2f tok/s (n=%d) | prima a freddo %s | prefill 2048 %.0f tok/s | VRAM picco %d MB"
          % (k, m, 1.96 * se, len(d), v["cold"], statistics.mean(v["pre"]), max(v["vram"])))
