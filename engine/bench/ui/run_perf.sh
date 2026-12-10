#!/bin/sh
# Runs perf.js in the paddock window (paddock.exe --debug) and prints its result.
cd "$(dirname "$0")/../.."
body=$(grep -v '^//' bench/ui/perf.js)
python tools/appctl.py eval "window.__perf = null; ($body).then((r) => window.__perf = r, (e) => window.__perf = 'errore: ' + e); 'avviato'" >/dev/null
for i in $(seq 1 120); do
  r=$(python tools/appctl.py eval "window.__perf")
  [ "$r" != "null" ] && echo "$r" && exit 0
  sleep 5
done
echo "nessun risultato"
