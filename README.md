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
- **Tensor overlays** (`--override`). A small GGUF replaces same-named tensors at load time, so a fine-tuned or abliterated variant needs only its changed tensors, not a second 32 GB model. `engine/py/gguf_overlay.py` builds the overlay with a `diff` of two GGUFs.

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

It is ready in 40-70 s, while the experts are loaded into RAM and the VRAM cache is filled. Then send a request:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello!"}],"max_tokens":200}'
```

Server options:

| Option | Effect |
|---|---|
| `--mtp` | Speculative decoding |
| `--override overlay.gguf` | Replace tensors at load time |
| `--ctx N` | Context size |
| `--expert-stats FILE` | Routing statistics that choose which experts go to VRAM. Default: `engine/work/route_stats.bin` |

## Layout

| Path | What it holds |
|---|---|
| `engine/src/` | The engine: GGUF reader, CPU kernels, MoE work queue, CUDA graph, n-gram reader, engine loop, C API |
| `engine/tools/` | Command-line tools and tests |
| `engine/py/` | Server, tokenizer, GGUF overlay tool |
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
