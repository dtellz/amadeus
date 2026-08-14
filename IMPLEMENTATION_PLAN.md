# MiniMax Music3 MLX application — implementation plan

Research performed on 2026-08-14 against:

- `ddalcu/MiniMax-Music3-MLX-Serve-8bit` at `8ca48eb3c83150225279bbee8de0a059636af499`
- `MiniMaxAI/MiniMax-Music3` at `bd348f9c49ea3c1b39f33ace3436f8fad435f24e`
- `ddalcu/mlx-serve` `main` at `7f5e523a2bc8c5dc50b87edef54b7dd190e4cd37`
  (Music3 landed in tagged release `v26.8.6`, commit `a5da662`, on 2026-08-13)

## Findings

The converted checkpoint is not generically compatible with an arbitrary MLX
loader. Current `mlx-serve` contains a dedicated native Zig/MLX implementation
in `src/music3.zig`, plus explicit `minimax_music3` discovery and routing in
`src/gen.zig`, `src/model_discovery.zig`, and `src/server.zig`. This is newer
than parts of the project README and website, which still describe
`/v1/audio/music-generations` as ACE-Step-only. At v26.8.6 that endpoint
dispatches both ACE-Step and MiniMax Music3.

There is no Python Music3 implementation in the MLX checkpoint repository, and
the reusable MLX implementation is not a Python package: it is part of the
native `mlx-serve` executable. The upstream Python reference is PyTorch /
Diffusers or SGLang-Omni and assumes CUDA. `trust_remote_code` is neither
needed nor used, and model-repository code will not be executed.

The native pipeline is:

1. Normalize a style caption and required lyrics, assemble the checkpoint's
   prompt template, then tokenize with the bundled Qwen tokenizer. The
   assembled prompt is capped at 5,000 tokens.
2. Run a batch-of-two Qwen3 8B global LLM at 25 frames/second with fixed CFG
   1.5 and fixed top-k 50. It predicts the semantic RVQ code. A 0.6B local
   depth decoder autoregressively predicts seven residual codes per frame.
   The duration is an upper bound because the global model may emit its audio
   end token early.
3. Fuse the eight hidden states per frame in the condition encoder and resample
   the conditioning stream from 25 Hz to about 86.13 Hz.
4. Run the 2.4B flow-matching DiT in overlapping 200-frame windows (100-frame
   hop), with fixed CFG 1.7. The API-selectable diffusion step count defaults
   to 30 and accepts 4–100.
5. Decode each window through the Flow-VAE/DAC vocoder, crop/merge overlaps,
   clamp samples, and write native 44.1 kHz, stereo, signed PCM16 WAV.

The endpoint schema for this model is exactly: required `prompt`, required
non-empty `lyrics`, `duration_seconds` (1–360, default 60, upper bound), `steps`
(4–100, default 30), `seed`, and `stream`. Music3 does not accept ACE-Step's
BPM, key, time-signature, or vocal-language fields. Temperature, top-p, top-k,
and guidance are fixed by the implementation and therefore will not be exposed.
SSE progress stages are `prefill`, `frames`, `diffuse`, and `decode`.

The five safetensors files total 13,525,577,092 bytes (about 13.53 GB decimal,
or 12.60 GiB):

- language model: 9,889,398,049 bytes
- depth decoder: 714,034,740 bytes
- DiT: 2,604,777,324 bytes
- condition encoder: 100,671,864 bytes
- vocoder: 216,695,115 bytes

The runtime's own memory preflight adds a 6 GiB generation working-set
allowance for the batch-2 KV cache (up to about 4.1 GB), hidden-state buffer
(about 0.6 GB), and DiT/vocoder transients. All five components stay resident
for the engine lifetime. The current engine can unload the complete Music3
model but cannot unload its individual components independently. This makes a
24 GB-or-larger Mac the practical target; actual free-memory checks and the
runtime's own preflight remain authoritative rather than a hard-coded app
threshold.

## Chosen architecture: Option B

Use a small uv-managed FastAPI/Jinja/vanilla-JS application and a clean client
adapter around a compatible `mlx-serve` v26.8.6+ child process. The application
will:

- discover an explicit `MLX_SERVE_BIN`, `mlx-serve` on `PATH`, or the binary
  bundled inside MLX Core.app;
- never install a system package itself;
- start only on explicit Load/Generate action, always with `--host 127.0.0.1`;
- use a dedicated conflict-checked backend port (default 11235) and an empty
  registry directory, then load the cached snapshot by absolute path;
- retain the exact child-process handle and stop only that process on app
  shutdown;
- download the fixed public Hugging Face repository through
  `huggingface_hub` into the normal HF cache, with resume/cache reuse;
- allow one active generation and reject duplicates clearly;
- persist each WAV and adjacent JSON metadata under `data/generations`;
- proxy native runtime SSE stages into per-generation browser SSE events;
- expose whole-model load/unload and report system/process memory without
  pretending independent component unload is available.

No model weights or upstream source files will be copied into this repository.
