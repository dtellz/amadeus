# Music3 Local for Apple Silicon

A small localhost web application for running
[`ddalcu/MiniMax-Music3-MLX-Serve-8bit`](https://huggingface.co/ddalcu/MiniMax-Music3-MLX-Serve-8bit)
entirely on an Apple Silicon Mac. The UI and model-download layer are Python
and uv-managed; inference is performed by the native Zig/MLX implementation in
[`ddalcu/mlx-serve`](https://github.com/ddalcu/mlx-serve).

No cloud inference API, telemetry, CUDA, `trust_remote_code`, model-repository
code execution, or LAN binding is used. Both services bind to `127.0.0.1`.

## Prerequisites

- Apple Silicon Mac (`arm64`) with a Metal-capable GPU
- macOS 26.2 or newer for the current mlx-serve v26.8.6 build
- About 14 GB free disk space for the checkpoint, plus room for generated WAVs
- 24 GB unified memory or more recommended; 32–48 GB gives useful headroom
- [uv](https://docs.astral.sh/uv/)
- `mlx-serve` v26.8.6 or newer

`mlx-serve` is a separate native runtime, not a pip dependency. This project
does not install it or modify global Python packages. Install the CLI explicitly:

```bash
brew tap ddalcu/mlx-serve https://github.com/ddalcu/mlx-serve
brew install mlx-serve
mlx-serve --version
```

Alternatively, install MLX Core.app. The application automatically checks
`/Applications/MLX Core.app/Contents/MacOS/mlx-serve` and the ignored
`.runtime/mlx-serve-macos-arm64/mlx-serve` development path. Set
`MLX_SERVE_BIN` when the executable is elsewhere:

```bash
export MLX_SERVE_BIN=/absolute/path/to/mlx-serve
```

For a project-local runtime with no Homebrew change, the official v26.8.6
archive used during development was staged with:

```bash
mkdir -p .runtime
curl -fL https://github.com/ddalcu/mlx-serve/releases/download/v26.8.6/mlx-serve-bin-macos-arm64.tar.gz \
  -o .runtime/mlx-serve-bin-macos-arm64.tar.gz
tar -xzf .runtime/mlx-serve-bin-macos-arm64.tar.gz -C .runtime
.runtime/mlx-serve-macos-arm64/mlx-serve --version
```

The observed archive SHA-256 was
`ed931cd4ecc289b1535d2938ffdbb010f16fd1a2877265ce1d7ac822a6e80f69`.
The entire `.runtime/` directory is ignored by Git.

## Set up and launch

```bash
uv sync
uv run app
```

Open <http://127.0.0.1:7860>. If 7860 is occupied and no explicit app port was
configured, the app selects the next free loopback port and prints the chosen
URL. It never stops or modifies `omlx-server`.

The first page load does **not** download or load the model. Use **Download
model**, then **Load model**. The runtime starts as an owned child process only
when needed, on `127.0.0.1:11235` by default. A conflict is handled by selecting
the next free port unless `MUSIC3_BACKEND_PORT` was explicitly set.

## Storage

Weights use the normal Hugging Face cache (usually
`~/.cache/huggingface/hub`). Existing complete snapshots are reused; downloads
are resumable and restricted to the fixed Music3 checkpoint. Override the
cache root without copying weights into this repository:

```bash
MUSIC3_CACHE_DIR=/Volumes/Models/huggingface uv run app
```

Generated native 44.1 kHz stereo PCM16 WAV files and adjacent JSON metadata
are stored in `data/generations/`. Override that directory with an absolute
path via `MUSIC3_OUTPUT_DIR`. Model weights and generated audio are ignored by
Git.

## Controls and output

MiniMax Music3 requires both a music/style caption and lyrics. Section markers
such as `[Verse]`, `[Chorus]`, `[Bridge]`, and `[Outro]` should be placed on
their own lines. The UI exposes only parameters implemented by this checkpoint:

- duration upper bound: 1–360 seconds (the model can end earlier)
- seed
- flow-matching diffusion steps: 4–100, default 30

The autoregressive sampler's top-k 50 / CFG 1.5 and the diffusion CFG 1.7 are
fixed upstream. Temperature, top-p, BPM, key, language, and time-signature API
controls do not exist for Music3 and are not fabricated here. Describe musical
facts such as BPM or key in the style caption.

Progress reports model loading, autoregressive prefill and frame generation,
flow-matching diffusion, audio decoding, and file writing. Only one generation
may run at a time. Each history item can be played, reused, downloaded, or
deleted. Deletion removes only that ID's WAV and JSON inside the configured
output directory.

## Memory and model lifecycle

The converted weights occupy about 13.53 GB decimal (12.60 GiB). Current mlx-serve source adds a
6 GiB Music3 generation allowance for the batch-2 KV cache, hidden-state
buffer, and decoder transients, so its preflight estimate is about 18.6 GiB before
other process overhead. The app reports available system memory and warns by
refusing a load when it is below this source-backed estimate; mlx-serve also
runs its own authoritative memory gate.

All five Music3 components remain resident together. **Unload** releases the
whole checkpoint and MLX caches through `/v1/unload-model`; independent LLM,
DiT, or vocoder unloading is not supported by the current engine. On app exit,
only the exact child process created by this application is terminated.

## Configuration

Copy `.env.example` values into your shell environment as needed. The app does
not automatically read `.env`, keeping configuration explicit.

| Variable | Default | Purpose |
|---|---:|---|
| `MUSIC3_APP_PORT` | `7860` | Web UI loopback port |
| `MUSIC3_BACKEND_PORT` | `11235` | Owned mlx-serve loopback port |
| `MLX_SERVE_BIN` | auto-detect | Absolute compatible runtime path |
| `MUSIC3_CACHE_DIR` | HF default | Hugging Face cache override |
| `MUSIC3_OUTPUT_DIR` | `data/generations` | WAV/JSON history directory |
| `MUSIC3_LOG_LEVEL` | `INFO` | Local terminal log level |

Host configuration is intentionally not exposed: the app always uses
`127.0.0.1`.

## Internal API

- `GET /api/status`
- `POST /api/model/download`
- `POST /api/model/load`
- `POST /api/model/unload`
- `POST /api/generations`
- `GET /api/generations/{id}`
- `GET /api/generations/{id}/events` (SSE)
- `GET /api/generations`
- `GET /api/generations/{id}/audio`
- `DELETE /api/generations/{id}`

Interactive schemas are at <http://127.0.0.1:7860/api/docs>.

## Troubleshooting

- **Runtime not found:** install mlx-serve v26.8.6+ or set `MLX_SERVE_BIN` to
  its exact executable. `mlx-serve --version` must report both runtime and MLX
  versions.
- **Port conflict:** leave the relevant port variable unset for automatic
  loopback selection, or choose a known free port. The app never uses process
  name matching or kills an existing server.
- **Incomplete/corrupt model:** press Download again. Hugging Face reuses valid
  cached blobs; the app validates every required file and its safetensors
  header before load.
- **Out of memory:** unload the model, close memory-heavy applications, then
  reload. Long duration limits enlarge the autoregressive KV allocation.
- **Backend crash or inference error:** the UI shows a concise message; inspect
  the terminal for the detailed Python traceback and recent native runtime log.
- **First generation sounds cut short:** duration is a maximum. Music3 can emit
  its end-of-audio token before the requested bound.

## Architecture and research

See [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) for inspected commit
hashes, the actual preprocessing/AR/diffusion pipeline, RAM accounting, and why
the native subprocess/API architecture was selected. No upstream inference
math was copied or rewritten.

## Verification

The focused test suite is:

```bash
uv run pytest
```

Verified on an M4 Pro MacBook Pro with 48 GB unified memory, macOS 26.5.2:

```bash
uv sync
uv run pytest
uv run app
```

Results:

- `uv sync` created the isolated Python 3.12.11 environment from `uv.lock`.
- 29 focused tests passed.
- The application detected mlx-serve 26.8.6 and MLX 0.32.0.
- The public snapshot at revision
  `8ca48eb3c83150225279bbee8de0a059636af499` downloaded through the app,
  resumed after interruption, and passed marker/config/safetensors validation.
- Required cached files measured 13,537,002,482 bytes including tokenizer and
  config data. The five safetensors weights measured 13,525,577,092 bytes.
- A real seed-7 smoke generation with a five-second upper bound and four
  diffusion steps completed in 12.294 seconds. It emitted 125 autoregressive
  frames, then `diffuse`, `decode`, and `writing` stages.
- The result was a non-silent 4.992-second, 44.1 kHz, stereo, interleaved PCM16
  WAV. The history-served response was byte-identical to the persisted file.
- Observed mlx-serve child peak RSS was 12.452 GiB for that short run. The
  runtime's conservative resident/preflight accounting was 18.597 GiB; longer
  generations can use more of that working-set allowance.
- Explicit unload reduced child RSS to about 0.38 GiB and restored roughly
  11.7 GiB of available system memory. App shutdown then terminated only its
  recorded child, and both ports were confirmed closed.

## Attribution and licenses

- MiniMax Music3 and the converted weights are governed by the
  [MiniMax Music3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-Music3/blob/main/LICENSE),
  including its acceptable-use terms.
- The official model is by MiniMaxAI:
  [`MiniMaxAI/MiniMax-Music3`](https://huggingface.co/MiniMaxAI/MiniMax-Music3).
- The Apple Silicon conversion and native inference implementation are by
  ddalcu. `mlx-serve` is MIT-licensed; the model repository retains the MiniMax
  model license.
- This web application code is MIT-licensed; see `LICENSE`.
