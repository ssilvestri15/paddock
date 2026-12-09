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
  - the cached prompt prefix is reused across requests.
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
  - **skills**, in the same format as Claude's: a folder with a `SKILL.md` (front matter `name` and `description`, then the instructions). They are read from `<workspace>/.paddock/skills`, `~/.paddock/skills` and any `--skills DIR`. The prompt lists each skill's name and description. The agent loads the full text with the `skill` tool, or the user writes `/<name>`;
  - there is one GPU, so agents run one after another, not in parallel. Switching between parent and child re-reads the parent's context (a few seconds per thousand tokens);
  - `write`, `edit`, `shell`, `visit_page` and the Windows tools that change something or touch the clipboard wait for the user's approval in the GUI, unless auto-approve is on;
  - like ds4-agent, it keeps each session's token history, so a new turn only feeds its new tokens;
  - chats are saved in `~/.paddock/sessions` and can be reopened;
  - **`/goal <objective>`**: the agent keeps working until the objective is reached. It ends by calling `goal_done` with its evidence. An independent, read-only verifier subagent then checks the work, and the goal counts as reached only if the verifier answers VERIFIED. If the agent stops without calling `goal_done`, the harness sends it another round (at most 15). The GUI shows the goal and its state above the chat. Stopping the chat pauses the goal; `/goal` alone resumes it and `/goal stop` ends it;
  - the GUI has a light and a dark theme, follows the run of every chat live, and shows each chat's state (working, queued, waiting for approval) in the sidebar.
- **Request queue** (`engine/py/q4sched.py`), after vLLM's scheduler. There is one engine and one sequence state, so requests cannot be batched; instead they wait in a queue ordered by priority, then arrival:
  - every chat message runs in the background (`POST /api/send`, then `GET /api/events` for its events). A message to another chat waits its turn instead of failing, and the GUI shows its position in the queue;
  - an agent holds the engine only while it generates, not while its tools run or while it waits for approval, so chats and agents interleave;
  - background work (idle compaction) has the lowest priority. Interactive work arriving behind it preempts it within one 512-token block.
- **State cache**, like vLLM's swapping and prefix caching. When the engine switches to another conversation, the current sequence state is written to disk (`~/.paddock/kv`, LRU, 6 GB by default): the attention caches up to the current position and the recurrent states. When the conversation comes back, its state is restored instead of reading all its tokens again. For example, 3,600 tokens come back in 0.5 s instead of 32 s.
- **Context compaction**, after ds4's agent. The summary replaces the old turns, and the latest whole turns stay verbatim (reasoning removed). Compaction never makes a conversation longer: if the summary would not be shorter, the conversation stays as it was. It runs in three ways:
  - manually with `/compact [what to keep]`;
  - automatically before a turn, when the context is 85% full or has less than 8,192 tokens free;
  - **at rest** (`--idle-compact`): when the engine has been idle for 2 minutes, the longest chat that fills more than half of the context is compacted in the background. Its new prompt is read in advance and saved to the state cache, so the next message starts at once.
- **Tensor overlays** (`--override`). A small GGUF replaces same-named tensors at load time, so a fine-tuned or abliterated variant needs only its changed tensors, not a second 32 GB model. `engine/py/gguf_overlay.py` builds the overlay with a `diff` of two GGUFs.
- **Normal/uncensored switch**. Start the server with `--uncensored overlay.gguf` and the GUI sidebar can switch between the two variants. The overlay is applied at load time, so a switch frees the engine and loads it again, which takes about a minute.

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

Or double-click **`engine/bin/paddock.exe`** (built by `build.bat`). It starts the engine and the server in the background, shows a loading window, and then opens the GUI in its own window (Microsoft Edge in app mode, with no browser bars). Closing that window stops the engine. The settings are in `paddock.ini` next to the exe, written on the first run: `model` (asked with a file dialog if missing), `python`, `port`, `workspace` (default `%USERPROFILE%\paddock`), `args` (extra server options) and `browser`. The server log goes to `~/.paddock/server.log`.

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
