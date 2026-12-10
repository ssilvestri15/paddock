// UI performance probe, run inside the paddock window through tools/appctl.py (paddock.exe --debug):
//   python tools/appctl.py --timeout 120 eval "$(cat bench/ui/perf.js)"
// 1. opens the longest saved chat and times it; 2. streams a synthetic answer at a real model's pace (reasoning,
// then markdown) into a scratch view, counting long tasks (> 50 ms) and frames; 3. times the sidebar refresh.
// It touches no chat on the server: the streamed view is removed at the end.
(async () => {
  const out = {};
  const list = (await (await fetch("/api/sessions")).json()).sessions;
  let big = null, bigN = 0;
  for (const s of list.slice(0, 12)) {
    const d = await (await fetch("/api/sessions/" + s.id)).json();
    if ((d.items || []).length > bigN) { big = d; bigN = d.items.length; }
  }
  // 1. open the longest chat
  let t = performance.now();
  await openSession(big.id);
  await new Promise((r) => requestAnimationFrame(() => setTimeout(r)));
  out.open_ms = Math.round(performance.now() - t);
  out.open_items = bigN;
  out.dom_nodes = document.getElementsByTagName("*").length;
  // 2. streaming: reasoning then content, sliced in model-sized pieces, at 60 events/s
  const text = big.items.filter((i) => i.type === "content").map((i) => i.text).join("\n\n").slice(0, 9000);
  const reason = big.items.filter((i) => i.type === "reasoning").map((i) => i.text).join("\n").slice(0, 6000);
  const pieces = (s) => s.match(/[\s\S]{1,4}/g) || [];
  const evs = [{ type: "user", text: "prova di velocità della UI" }]
    .concat(pieces(reason).map((x) => ({ type: "reasoning", text: x })))
    .concat(pieces(text).map((x) => ({ type: "content", text: x })))
    .concat([{ type: "stats", fed: 10, prefill_s: 0.1, gen: 100, gen_s: 2, ctx_used: 1000, ctx: 32768, finish: "stop" }]);
  const long = []; const po = new PerformanceObserver((l) => l.getEntries().forEach((e) => long.push(e.duration)));
  po.observe({ type: "longtask", buffered: false });
  let frames = 0, run = true; const tick = () => { frames++; if (run) requestAnimationFrame(tick); }; requestAnimationFrame(tick);
  const feed = window.__paddockFeed || ((d) => onEvent(d, false));
  const first = $("msgs").children.length;
  t = performance.now();
  let busy = 0;
  for (let i = 0; i < evs.length; i++) {
    const a = performance.now(); feed(evs[i]); busy += performance.now() - a;
    if (i % 1 === 0) await new Promise((r) => setTimeout(r, 1000 / 60));
  }
  await new Promise((r) => requestAnimationFrame(() => setTimeout(r)));
  const span = performance.now() - t;
  run = false; po.disconnect();
  out.stream_events = evs.length;
  out.stream_s = +(span / 1000).toFixed(1);
  out.stream_js_ms = Math.round(busy);
  out.stream_fps = +(frames / (span / 1000)).toFixed(1);
  out.long_tasks = long.length;
  out.long_task_ms = Math.round(long.reduce((a, b) => a + b, 0));
  while ($("msgs").children.length > first) $("msgs").lastChild.remove();
  resetViews();
  // 3. sidebar refresh, 20 times
  t = performance.now();
  for (let i = 0; i < 20; i++) await loadSessions();
  out.sidebar_ms = Math.round((performance.now() - t) / 20);
  return JSON.stringify(out);
})()
