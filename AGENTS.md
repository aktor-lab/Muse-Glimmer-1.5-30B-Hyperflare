# Muse-Glimmer-1.5-30B-Hyperflare - Instructions for Coding Agents

These steps are for an agent (or a person) who wants to set up, export, serve, and verify the
`Muse-Glimmer-1.5-30B` EXL3 recipes on NVIDIA Hyperflare (`sm_120` / `sm_121`).
`README.md` has the quick start and verified fidelity summary; `docs/MANUAL_INSTALL.md` has full manual build steps.
Prefer `./install.sh --dry-run` first to inspect the auto-detected GPU profile and exact commands, then `./install.sh` to clone pins, download weights, export the core, and launch `flare run`.

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

## 1. Check the machine first

- Check GPU and compute capability: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.
  Requires NVIDIA Blackwell (`compute_cap >= 12.0`: `sm_120` or `sm_121`) and CUDA Toolkit `>= 13.0`.
- Check free disk space: at least `25 GB` free per EXL3 checkpoint (`>= 32 GB` if also fetching the BF16 DFlash-2 assistant). Stop and ask the user if disk space is insufficient.
- Reuse checkpoints already on disk; never download duplicate weights or modify drivers/CUDA/sudo without asking.

## 2. Check out the pinned Hyperflare stack

- `ENGINE_PIN.json` is the single source of truth for commit pins:
  - Recipes: `aktor-lab/hyperflare-recipes` branch `feat/muse-glimmer-1p5-exl3-unified` commit `e9ca40c454a276d729d84a7e2e9efbc5c46a74b1` (short `e9ca40c4`, prior `d94002e8`, EXL3 kernels `e55a84a0`, base `98b523e7e895301ee818f5cd4db6949596aab555` / `98b523e7`).
  - Runtime: `NVIDIA/hyperflare-inference` branch `main` commit `fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da` (short `fa06ae29d`, benchmark runtime `95002af7`).
- Confirm `git rev-parse HEAD` matches the pin before exporting or benchmarking. Stop on mismatch.
- Sync the Python 3.12 environment (`uv sync`) inside `hyperflare-recipes` and build `flare` (`cargo build --release -p flare-cli`) inside `hyperflare-inference`.

## 3. Verify EXL3 checkpoint integrity

- All 5 EXL3 target rungs are live and fidelity-verified (`116` rows / `130,956` scored positions vs BF16) plus Hyperflare-verified:
  - `6.0 bpw` (`21.04 GiB` text / `24.62 GiB` on disk, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw`)
  - `5.0 bpw` (`18.11 GiB` text / `21.69 GiB` on disk, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw`)
  - `4.0 bpw` (`15.18 GiB` text / `18.76 GiB` on disk, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw`)
  - `3.5 bpw` (`13.71 GiB` text / `17.29 GiB` on disk, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.5bpw`)
  - `3.0 bpw` (`12.25 GiB` text / `15.83 GiB` on disk, `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw`)
- All 3 calibrated EXL3 DFlash-2 drafters are live and acceptance-verified (32-prompt ExLlamaV3 gate vs `4.0 bpw` target):
  - `4.0bpw-mixed` (`1.5903 GiB`, `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`)
  - `5.0bpw` (`1.8918 GiB`, `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw`)
  - `6.0bpw` (`2.1893 GiB`, `aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw`)
- Confirm `config.json` contains `quantization_config.quant_method == "exl3"`, `codebook == "mul1"`, `head_bits == 6`, and that all `809` BF16 vision tensors (`-vb 16`) remain intact in `model.safetensors.index.json`.

## 4. Export and serve

- Preferred path: run `./install.sh --dry-run` to verify the detected GPU profile and planned commands, then run `./install.sh` (or `./install.sh --export-only`). It handles idempotent cloning, pin checks, downloads, core export caching, and launching `flare run <EXPORTED_CORE_DIR>`.
- Note: `muse_glimmer` already exports text-only; do NOT pass a nonexistent `--no-vision` flag to `ignition export`.
- Export the Helios core manually (plain EXL3):
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run ignition export ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
    --gpus 0 --no-mtp --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
  ```
  Use `--kv-cache-dtype bf16` for exact KV logit parity checks. For 16 GB Blackwell GPUs, `./install.sh` defaults to `3.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 with `--two-stage-lm-head` OFF (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--prefill-chunk-size 512 --max-concurrency 4 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-token-capacity 64 --speculative-graph-budget 6 --context 131072`, with `--kv-cache-limit 32768` on `flare run`: `15.793 GiB` export peak, `15.029 GiB` serve at `32K` / `14.928 GiB` at `16K`). Keep `--drafter off` (`--no-mtp`, `13.793 GiB`) as the explicit plain opt-out fallback.
- On 16 GB+ single-GPU (`TP=1`) deployments with DFlash-2, pass opt-in `--two-stage-lm-head` for zero-copy EXL3-refined draft LM head shortlist (`+158..+160 MiB` serving VRAM, `-2,568 MiB` saved vs the prior BF16 copy, `0.00000` KL drift on target logits; default OFF; `TP > 1` is rejected). On 16 GB `3.0 bpw`, opt-in `--two-stage-lm-head` uses `15.775 GiB` warm export and `15.084 GiB` (`16K`) / `15.186 GiB` (`32K`) serving (`0 MiB` drift).
- Export with live DFlash-2 speculative decoding (`block_size=16`, `--mtp-draft-tokens 15`): place either the official QAT `W4A16_NVFP4` assistant (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, `1.87 GB`, recommended on 16-32 GB Blackwell GPUs and DGX Spark GB10) or the BF16 assistant (`meta-models/Muse-Glimmer-1.5-30B-assistant`, served via `--online-mxfp8`) at `<checkpoint>/assistant/`, omit `--no-mtp`, and pass `--mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16` (`6` on 16 GB with `--prefill-chunk-size 512 --speculative-token-capacity 64`; `10` on 24 GB GPUs; add `--online-mxfp8` only for BF16 `online_mxfp8`, never for QAT `NVFP4`):
  ```bash
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run ignition export ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
    --gpus 0 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16 \
    --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
  ```
- Start the server using the `<EXPORTED_CORE_DIR>` printed after `Exported cache entry:` by `ignition export` (never pass `./weights/...` directly to `flare run`):
  ```bash
  flare run <EXPORTED_CORE_DIR> --gpus 0 --host 127.0.0.1 --port 8000
  ```
- Smoke test `curl -s http://127.0.0.1:8000/v1/models` and one deterministic (`temperature: 0`) `/v1/chat/completions` request.

## 5. Verify with `aktor-verify`

- With the server running on `http://127.0.0.1:8000/v1`:
  ```bash
  uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
    --url http://127.0.0.1:8000/v1 --recipe ./aktor.json \
    --engine-version "$(git -C ./hyperflare-recipes rev-parse --short=9 HEAD)" --yes
  ```
- Exit `0`: report success and the path to `receipt.png`.
- Exit `2` (sanity failed) or `3` (below expected range): do not report success; show the receipt and failing check.
- Exit `1`: tool error; show the error.
- Never edit `receipt.json` after verification (`aktor-verify --check` validates its seal).

## 6. Benchmark hygiene & reporting

- Measure warm-server throughput at stock clocks and power limits (explicitly disclose any power or clock cap).
- Never publish or extrapolate unverified `tok/s` numbers. Report GPU model, EXL3 rung, drafter format (`online_mxfp8` vs QAT `W4A16_NVFP4`), `hyperflare-recipes` & `hyperflare-inference` commits, KV cache dtype, and `aktor-verify` outcome.
