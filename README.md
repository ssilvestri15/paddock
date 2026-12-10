# paddock

A hand-written inference engine for **Qwen4-35B-A3B** on a single gaming laptop:
8 GB of VRAM, 32 GB of RAM, Windows 11.

It splits the model between the GPU and the CPU:

- the fixed part of the model, i.e. everything except the routed experts, runs on the GPU as one CUDA Graph per token;
- the experts the router picks most often are cached in VRAM;
- the CPU computes all the other experts with AVX-VNNI kernels;
- the 11.5 GB n-gram embedding table stays on the SSD and is read with IoRing.

GPU and CPU hand data to each other by spinning on shared memory, layer by layer, without going through the driver.

Measured on an RTX 4060 Laptop (8 GB), a Core Ultra 9 185H and 32 GB of RAM:

| | paddock | llama.cpp (`--n-cpu-moe`, best setting) |
|---|---:|---:|
| Generation | **48-51 tok/s** | 13-18 tok/s |
| Prompt, ~1k tokens | **~107 tok/s** | ~60 tok/s |
| Top-1 agreement with llama.cpp | 88/90 | 88/90 (llama.cpp GPU vs llama.cpp CPU) |

The full design notes, measurements and history are in Italian, in
[analisi-motore-qwen4.md](analisi-motore-qwen4.md).

## Features

- **Hybrid decode.** The trunk, the shared experts and the cached routed experts (~2,000 of them, 55% of routing) run on the GPU. The CPU computes the rest; the GPU and CPU work overlap.
- **Batched prefill.** Prompts are processed in batches of 16 tokens, split into two pipelined halves of 8. The output is bit-identical to processing one token at a time.
- **MTP speculative decoding** (`--mtp`). Drafts come from the model's own MTP block and the output is identical to non-speculative decoding. The draft acceptance rate is 71-88%, but the 2-token verification pass is not yet cheaper than two single-token passes, so there is no speedup yet.
- **OpenAI-compatible server**:
  - endpoints `/v1/chat/completions` (with streaming), `/v1/completions`, `/v1/models`, `/health` and `/stats`;
  - the cached prompt prefix is reused across requests;
  - **tool calling in the OpenAI format**, so coding agents such as opencode can drive the model: with `tools` in the request, the model's native calls come back as `tool_calls` (arguments as a JSON string, typed by the request's schemas) with `finish_reason: "tool_calls"`, also when streaming (the text before the call streams as usual, the calls follow in one chunk each). Assistant messages with `tool_calls` and `tool` messages are accepted in the history, with arguments as a JSON string or an object. For opencode, `engine/opencode.example.json` is a ready configuration (copy it to `~/.config/opencode/opencode.json` or to `opencode.json` in a project). opencode's own system prompt and tool definitions take about ten thousand tokens, read once at about 100 tok/s and then reused from the prompt cache, so a 64k context suits it better than 32k.
- **Web GUI with a coding agent** at `http://127.0.0.1:8080/`, modelled on ds4's native agent (`ds4-agent`):
  - **Chat**, **Agent** and **Team** modes, with a choice of reasoning effort. The levels are the ones Qwen4's chat template accepts: off, low, high and xhigh (there is no medium);
  - in Agent mode the model uses tools in a workspace folder: `list`, `read`/`more`, `search`, `write`, `edit`, `shell` (PowerShell) and `visit_page`;
  - **Windows tools** call the Win32 API directly through ctypes (`engine/py/q4wintools.py`):
    - `system_info`, `processes`, `windows_list`, `registry_read` (read-only), `event_log`, `notify`, `now`;
    - `process_kill`, `window_action` (focus/minimize/maximize/restore/close), `clipboard_read`, `clipboard_write`, `open_item` (open a file, folder or URL with its default app);
  - **subagents**: the agent can call `spawn_agent(role, task, readonly)` to hand a piece of work to a child agent. The child has its own context and tools, and returns only its final report;
  - **Team mode** (like a swarm): a lead agent plans the work, reads but does not write, and delegates to workers through `spawn_agent`. The workers share a `board` for notes;
  - **a team from Agent mode**: ask for one in plain words ("start a team that..."), or write `/team <goal>`. The agent calls `start_team(goal)`; the team runs inside the conversation and its lead reports back to the agent;
  - **MCP servers**: the agent and its subagents use the tools of the servers in `~/.paddock/mcp.json` (or `--mcp-config`). The file has the same format as Claude Desktop's config. Both stdio servers (`command`, `args`, `env`) and HTTP servers (`url`, `headers`) work; only tools are used. A tool appears as `mcp__<server>__<tool>` and waits for approval unless the server lists it in `autoApprove`;
  - **skills**, in the same format as Claude's: a folder with a `SKILL.md` (front matter `name` and `description`, then the instructions). The list is the JSON file `~/.paddock/skills.json`, made on first use from `~/.paddock/skills` and `~/.agents/skills` (the folder other agents share, as filled by `npx skills`); edit it by hand, or run `python q4skills.py index` to add skills installed since. `<workspace>/.paddock/skills` and any `--skills DIR` are read directly. A skill is used only when the user writes `/<name>`: its full text goes into the context there, and nothing about skills is in the context otherwise (no list, no tool for the model to load one);
  - there is one GPU, so agents run one after another, not in parallel. Switching between parent and child re-reads the parent's context (a few seconds per thousand tokens);
  - `write`, `edit`, `shell`, `visit_page` and the Windows tools that change something or touch the clipboard wait for the user's approval in the GUI. Each chat has an approval mode: **ask** (every such action waits), **edits** (`write` and `edit` are free, the rest waits) or **auto** (nothing waits);
  - **settings at runtime**: the reasoning effort and the approval mode of a chat can change at any time, even while it works (`POST /api/session`). A new approval mode applies at once, and releases an approval that is waiting if the new mode no longer needs it. A new effort applies from the next step: the change is added to the conversation as a system note ("Reasoning effort is set to X."), so the cached tokens stay valid;
  - **environments** hold the project folders. An environment has a name and one or more folders; the first is the main one, where commands run and relative paths start. The agent is told all the folders and can work in each with absolute paths. Environments are stored in `~/.paddock/sessions/environments.json`; the default one uses `--workspace`. The GUI creates, renames and deletes them, adds folders with the Windows folder picker or a typed path, and picks the main folder. A chat belongs to one environment and can move to another; when its folders change, the chat learns of it at its next message;
  - like ds4-agent, it keeps each session's token history, so a new turn only feeds its new tokens;
  - chats are saved in `~/.paddock/sessions` and can be reopened;
  - **`/goal <objective>`**: the agent keeps working until the objective is reached. It ends by calling `goal_done` with its evidence. An independent, read-only verifier subagent then checks the work, and the goal counts as reached only if the verifier answers VERIFIED. If the agent stops without calling `goal_done`, the harness sends it another round (at most 15). The GUI shows the goal and its state above the chat. Stopping the chat pauses the goal; `/goal` alone resumes it and `/goal stop` ends it;
  - **steering and queue**: while a chat is working, Enter sends a message as steering (`POST /api/send` with `"steer": true`). It stops the answer being written, or waits for the tool that is running, and joins the conversation at once, so the model changes course without starting over. Shift+Enter puts the message in the chat's queue instead (`"queue": true`): it starts by itself when the current answer ends. Queued messages can be edited or removed (`/api/unqueue`); if the user stops the answer, the queue waits. Ctrl+Enter starts a new line;
  - **dictation**: the microphone button records a voice message and Whisper (`openai/whisper-large-v3-turbo`, int8 on the CPU, so the VRAM stays with Qwen) turns it into text locally (`engine/py/q4voice.py`, `POST /api/transcribe`). The model runs in a child process that starts on first use and exits after 10 minutes without use, freeing its ~2 GB of RAM. The first dictation waits for the model to load (about 30 s); after that, 10 seconds of speech take about 5 seconds. The model must already be in the Hugging Face cache: the server never downloads it;
  - the GUI follows the run of every chat live, shows each chat's state (working, waiting for the engine, waiting for approval, queued messages) in the sidebar grouped by day, filters the chats by environment, and has an engine panel with the model variant, idle compaction, extensions and a button that shuts the engine down.
- **Request queue** (`engine/py/q4sched.py`), after vLLM's scheduler. There is one engine and one sequence state, so requests cannot be batched; instead they wait in a queue ordered by priority, then arrival:
  - every chat message runs in the background (`POST /api/send`, then `GET /api/events` for its events). A message to another chat waits its turn instead of failing, and the GUI shows its position in the queue;
  - an agent holds the engine only while it generates, not while its tools run or while it waits for approval, so chats and agents interleave;
  - background work (idle compaction) has the lowest priority. Interactive work arriving behind it preempts it within one 512-token block.
- **State cache**, like vLLM's swapping and prefix caching. When the engine switches to another conversation, the current sequence state is written to disk (`~/.paddock/kv`, LRU, 6 GB by default): the attention caches up to the current position and the recurrent states. When the conversation comes back, its state is restored instead of reading all its tokens again. For example, 3,600 tokens come back in 0.5 s instead of 32 s.
- **Loop guard**. A local model can circle around a problem with calls that are never identical, so the harness watches the course: when 4 of the last 8 tool calls failed (a shell call counts as failed also with exit code 0 and an error on stderr, as PowerShell 5.1 often does), it appends a note to the results asking for a really different approach or a report; every 10 tool steps it asks what the last ones established that is new; and when the steps run out (30 per message, 20 for a subagent) it runs one more generation without tools, so the user or the parent agent always gets a report. The compaction summary keeps what was already downloaded and what was ruled out. The system prompt points the agent to Python scripts with the library made for the task for complex work, rather than long PowerShell one-liners.
- **Context compaction**, after ds4's agent. The summary replaces the old turns, and the latest whole turns stay verbatim (reasoning removed). Compaction never makes a conversation longer: if the summary would not be shorter, the conversation stays as it was. It runs in three ways:
  - manually with `/compact [what to keep]`;
  - automatically before a turn, when the context is 85% full or has less than 8,192 tokens free;
  - **at rest** (`--idle-compact`): when the engine has been idle for 2 minutes, the longest chat that fills more than half of the context is compacted in the background. Its new prompt is read in advance and saved to the state cache, so the next message starts at once.
- **Tensor overlays** (`--override`). A small GGUF replaces same-named tensors at load time, so a fine-tuned or abliterated variant needs only its changed tensors, not a second 32 GB model. `engine/py/gguf_overlay.py` builds the overlay with a `diff` of two GGUFs.
- **Normal/uncensored switch**. Start the server with `--uncensored overlay.gguf` and the **model button** in the GUI's composer (or its engine panel, or the tray menu) switches between the two variants for every chat. Under paddock.exe the last choice is saved in `paddock.ini` (`--ini`).
- **Context size at runtime**. The context indicator at the top right of a chat (or the engine panel) offers 8k, 16k, 32k and 64k tokens; `POST /api/ctx` does the same. The engine reloads (about a minute), so each chat reads its prompt again at its next message, and a chat longer than the new size is compacted first. At 64k the attention caches leave about 410 experts in VRAM (23% of routing) instead of about 1,320 at 32k. The overlay is applied at load time, so a switch frees the engine and loads it again, which takes about a minute.

## Requirements

- **Windows 11** (the engine uses IoRing).
- **NVIDIA GPU, Ada (sm_89)**, at least 8 GB of VRAM. Other architectures need `-arch` changed in `build.bat`.
- **CPU with AVX-VNNI** (Alder Lake or newer, or Meteor Lake) and about 20 GB of free RAM for the experts.
- **Build tools:**
  - Visual Studio 2026 Build Tools (MSVC); the path is set in `engine/build.bat` and `engine/mk.bat`;
  - the CUDA toolkit (`CUDA_PATH`).
- **Python 3** with `tokenizers` and `jinja2`, for the server.
- **Model weights:** the two files of the unsloth `Qwen4-35B-A3B-UD-IQ4_XS` GGUF, about 32 GB. They are not part of this repository.

## Build

```sh
cd engine
./mk.sh build.bat      # from Git Bash; or run build.bat from a plain cmd prompt
```

The binaries go in `engine/bin/`:

| File | What it is |
|---|---|
| `q4run.exe` | Command-line runner |
| `q4e.dll` | Engine used by the server |
| `q4ref.exe` | CPU reference forward pass |
| `q4moe.exe` | CPU expert kernel benchmark |
| `q4gpu.exe` | GPU tests |
| `q4ngram.exe` | SSD n-gram read benchmark |

## Run

Start the server:

```sh
python engine/py/q4server.py -m path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --port 8080
```

It is ready in 40-70 s, while the experts are loaded into RAM and the VRAM cache is filled. Then open
**http://127.0.0.1:8080/** in a browser for the GUI, or send a request to the API:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

Or double-click **`engine/bin/paddock.exe`** (built by `build.bat`). It starts the engine and the server in the background, shows a loading window, and then opens the GUI in its own native window: a Win32 window that hosts the GUI with WebView2, the Edge engine built into Windows 11 (`engine/tools/appwin.cpp`), with a dark title bar and its size and position kept in `paddock.ini`. WebView2 starts while the model loads, so the window is ready as soon as the engine is; if it cannot start, the GUI opens in Edge in app mode. The server answers only this window: paddock.exe gives the server a new random key at each start, the window turns it into an HttpOnly cookie, and a browser that opens the address gets a page that says to use the app (`/health` and the OpenAI-compatible `/v1` API stay open on 127.0.0.1). Links to other sites open in the default browser, and the microphone is allowed without a prompt. paddock then lives in the system tray: closing the window keeps the engine on, and a click on the tray icon (or starting paddock.exe again) opens the window again. The tray menu switches between the normal and the uncensored model and has **Esci e spegni il motore**, which stops everything; so does the GUI's **Spegni** button. The settings are in `paddock.ini` next to the exe, written on the first run: `model` (asked with a file dialog if missing), `uncensored` (the overlay GGUF that turns on the model switch), `variant` (the model loaded at start; the tray menu remembers the last choice), `python`, `port`, `workspace` (the default environment's folder, default `%USERPROFILE%\paddock`), `args` (extra server options), `browser` (for the Edge fallback), `debug_port` and `window`. The server log goes to `~/.paddock/server.log`.

**From a phone or tablet** (`engine/py/q4lan.py`). The engine panel's switch **Apri paddock sulla rete di casa** serves the GUI over HTTPS on port 8443 of the PC's local address, and only to paired devices. **Aggiungi un dispositivo** shows a one-time link as a QR code (drawn by `q4qr.py`, a small encoder with no dependencies), valid 15 minutes: opened in the device's browser (Safari on iOS), the page makes an ECDSA P-256 key pair with WebCrypto, keeps the private key in the browser as a non-extractable key, and hands paddock only the public key. On later visits paddock sends a random challenge, the browser signs it, and a valid signature opens a session for a day. Nothing is installed on the device; since the HTTPS certificate comes from paddock's own authority, the browser warns once that the connection is not private. A device can instead get a client certificate in a configuration profile (`python q4lan.py device NAME OUT.mobileconfig`), which also makes it trust the PC. Revoking a device in the panel shuts it out at once. Windows Firewall needs one inbound rule for the port (private networks, local subnet only): the panel's **Apri la porta nel firewall** asks for it with a UAC prompt. Everything lives in `~/.paddock/lan` (`--lan-dir`; `''` turns this off).

For automated checks, `paddock.exe --debug [PORT]` (or `debug_port=` in `paddock.ini`) opens the window with the Chrome DevTools Protocol on 127.0.0.1:PORT (default 9333), and `engine/tools/appctl.py` drives it: `shot FILE.png`, `text`, `eval JS`, `click SELECTOR`, `type TEXT`, `key Enter [--shift]`, `wait SELECTOR`. `paddock.exe --attach PORT` opens only a window on a server that is already running. Building paddock.exe needs the NuGet package Microsoft.Web.WebView2 (headers and static loader): `build.bat` takes it from the NuGet cache, or from `WEBVIEW2_SDK`.

Server options:

| Option | Effect |
|---|---|
| `--mtp` | Speculative decoding |
| `--override overlay.gguf` | Replace tensors at load time |
| `--uncensored overlay.gguf` | Overlay of the uncensored variant: turns on the GUI switch |
| `--variant normal\|uncensored` | Variant loaded at start, with `--uncensored` (default `normal`) |
| `--mcp-config FILE` | MCP servers for the agent (default: `~/.paddock/mcp.json`) |
| `--skills DIR` | Extra folder of skills; can be repeated |
| `--ctx N` | Context size (default 32768). The KV cache costs about 46 KB per token (0.75 GB at 16k, 1.5 GB at 32k, 3 GB at 64k), taken from the VRAM expert cache: at 32k about 1,320 experts stay in VRAM (44% of routing) instead of 1,780 at 16k, and decode drops from about 37 to 35 tok/s |
| `--kv-cache DIR` | Where the state cache is kept (default `~/.paddock/kv`) |
| `--kv-cache-gb N` | Disk space of the state cache (default 6; 0 turns it off) |
| `--ini FILE` | The launcher's `paddock.ini`: the server writes `variant=` and `ctx=` there after each change from the GUI |
| `--whisper MODEL` | Whisper model for dictation: a folder or a Hugging Face id already downloaded (default `openai/whisper-large-v3-turbo`; `""` turns it off) |
| `--idle-compact S` | Compact the longest chat after S seconds of idle engine (default 120; 0 turns it off; also a switch in the GUI) |
| `--workspace DIR` | Default folder for the agent's tools (default: the current folder) |
| `--sessions DIR` | Where GUI chats are saved (default: `~/.paddock/sessions`) |
| `--expert-stats FILE` | Routing statistics that choose which experts go to VRAM. Default: `engine/work/route_stats.bin` |

An example `~/.paddock/mcp.json`:

```json
{"mcpServers": {
  "files": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "C:/data"]},
  "remote": {"url": "http://127.0.0.1:9000/mcp", "headers": {"Authorization": "Bearer ..."}},
  "calc": {"command": "python", "args": ["calc_server.py"], "autoApprove": ["add"]}
}}
```

## Layout

| Path | What it holds |
|---|---|
| `engine/src/` | The engine: GGUF reader, CPU kernels, MoE work queue, CUDA graph, n-gram reader, engine loop, C API |
| `engine/tools/` | Command-line tools and tests |
| `engine/py/` | Server, agent harness (`q4agent.py`), scheduler and state cache (`q4sched.py`), Windows tools (`q4wintools.py`), MCP client (`q4mcp.py`), skills (`q4skills.py`), GUI (`ui/index.html`), tokenizer, GGUF overlay tool |
| `engine/scripts/compare_llama.py` | Accuracy comparison against llama.cpp |
| `engine/work/` | Routing statistics and test prompts |
| `benchmark/` | The micro-benchmarks used to size the design: memory bandwidth, GPU-host handshake, graphs, SSD random reads |

## Credits

- [ds4](https://github.com/antirez/ds4) by antirez (MIT):
  - the CPU reference implementation of Qwen4 (`engine/src/ref.c`) is a port of its `qwen4_ref_*`;
  - its CUDA code and MTP drafting scheme guided the GPU side.
- [ggml / llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT):
  - the quantized block formats and GGUF layout;
  - llama.cpp is also the accuracy reference.

See [LICENSE](LICENSE) and `engine/LICENSES/`.
