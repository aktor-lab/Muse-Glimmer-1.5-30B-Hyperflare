# Muse-Glimmer-1.5-30B-Hyperflare — Instructions for Coding Agents

These steps are for an agent (or a person) who wants to set up, export, serve, and verify the
`Muse-Glimmer-1.5-30B` EXL3 recipes on NVIDIA Hyperflare (`sm_120` / `sm_121`).
`README.md` has the quick start and verified fidelity summary; `docs/MANUAL_INSTALL.md` has full manual build steps.

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

## 1. Check the machine first

- Check GPU and compute capability: `nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv`.
  Requires NVIDIA Blackwell (`compute_cap >= 12.0`: `sm_120` or `sm_121`) and CUDA Toolkit `>= 13.0`.
- Check free disk space: at least `25 GB` free per EXL3 checkpoint (`>= 32 GB` if also fetching the BF16 DFlash-2 assistant). Stop and ask the user if disk space is insufficient.
- Reuse checkpoints already on disk; never download duplicate weights or modify drivers/CUDA/sudo without asking.

## 2. Check out the pinned Hyperflare stack

- `ENGINE_PIN.json` is the single source of truth for commit pins:
  - Recipes: `aktor-lab/hyperflare-recipes` branch `muse-glimmer-1.5-exl3` commit `ab26cf30ef55161e83dfd3c791a255a52b3aca80` (base `d08cedc6577d257e0613fc292aa56aea4b6e4eff`).
  - Runtime: `NVIDIA/hyperflare-inference` branch `main` commit `fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da`.
- Confirm `git rev-parse HEAD` matches the pin before exporting or benchmarking. Stop on mismatch.
- Sync the Python 3.12 environment (`uv sync`) inside `hyperflare-recipes` and build `flare` (`cargo build --release -p flare-cli`) inside `hyperflare-inference`.

## 3. Verify EXL3 checkpoint integrity

- Supported EXL3 rungs: `4.0 bpw` (`15.18 GiB` text / `18.76 GiB` on disk) and `5.0 bpw` (`18.11 GiB` text / `21.69 GiB` on disk) are fidelity-verified; `6.0`, `3.5`, and `3.0 bpw` are in progress.
- Confirm `config.json` contains `quantization_config.quant_method == "exl3"`, `codebook == "mul1"`, `head_bits == 6`, and that all `809` BF16 vision tensors (`-vb 16`) remain intact in `model.safetensors.index.json`.

## 4. Export and serve

- Export the Helios core:
  ```bash
  uv run ignition export ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
    --gpus 0 --no-mtp --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
  ```
  Use `--kv-cache-dtype bf16` for exact KV logit parity checks.
- Start the server:
  ```bash
  flare run ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --gpus 0 --port 8000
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
- Never publish or extrapolate unverified `tok/s` numbers. Report GPU model, EXL3 rung, `hyperflare-recipes` & `hyperflare-inference` commits, KV cache dtype, and `aktor-verify` outcome.
