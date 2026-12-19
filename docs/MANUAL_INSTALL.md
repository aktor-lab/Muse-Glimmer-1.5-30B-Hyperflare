# Manual Install, Build & Launch Guide — Muse-Glimmer-1.5-30B EXL3 on Hyperflare

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Back to [`README.md`](../README.md) · Fidelity receipts & VRAM budgets: [`BENCHMARKS.md`](../BENCHMARKS.md)

---

## 1. Prerequisites

- **GPU:** NVIDIA Blackwell (`sm_120` x86-64: RTX 5060 Ti / 5070 Ti / 5080 / 5090 / RTX PRO 4500 / RTX PRO 6000; or `sm_121` Arm64: DGX Spark GB10). Pre-Blackwell GPUs are unsupported.
- **CUDA Toolkit:** `13.0+` (CUDA 13.1/13.2 recommended).
- **Python:** `3.12` + [`uv`](https://docs.astral.sh/uv/).
- **Rust:** Stable toolchain (`cargo`) to build the native Helios `flare` CLI from `NVIDIA/hyperflare-inference`.
- **Disk:** `>= 25 GB` free per EXL3 checkpoint (`>= 32 GB` if also staging the BF16 DFlash-2 assistant).

---

## 2. Clone & Pin the Hyperflare Stack

Verify every checkout against [`ENGINE_PIN.json`](../ENGINE_PIN.json):

```bash
# 1. Clone pinned hyperflare-recipes branch with native dense EXL3 trellis_linear + muse_glimmer recipe
git clone --branch muse-glimmer-1.5-exl3 https://github.com/aktor-lab/hyperflare-recipes.git
cd hyperflare-recipes
git rev-parse HEAD   # must print ab26cf30ef55161e83dfd3c791a255a52b3aca80
uv sync              # installs ignition[prepare], flashinfer/b12x, and torch cu132

# 2. Clone and build the native Rust Helios CLI (flare)
cd ..
git clone https://github.com/NVIDIA/hyperflare-inference.git
cd hyperflare-inference
git checkout --detach fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da
cargo build --release -p flare-cli
# Binary path: ./target/release/flare
```

---

## 3. Download EXL3 Checkpoints

All EXL3 rungs are converted from `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e`) via `ExLlamaV3 v1.7.4` with `-cb mul1 -hb 6 -vb 16 -eb 16` (preserving all `809/809` BF16 vision tensors byte-identically on disk):

```bash
mkdir -p ./weights

# 4.0 bpw (15.18 GiB text / 18.76 GiB full on disk — verified KL 0.0265, 95.39% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw

# 5.0 bpw (18.11 GiB text / 21.69 GiB full on disk — verified KL 0.0139, 96.80% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-5.0bpw
```

*(Weights uploads for `4.0 bpw` / `5.0 bpw` and conversions for `6.0` / `3.5` / `3.0 bpw` are in progress; check `ENGINE_PIN.json` for release status.)*

---

## 4. Export & Serve Recipes

### Single-GPU Plain EXL3 (FP8 KV Cache — Recommended Default)

Works across 24–32 GB (RTX 5090, RTX PRO 4500), 96 GB (RTX PRO 6000), and 121 GiB (DGX Spark GB10):

```bash
cd ./hyperflare-recipes

# Export Helios core (TP1, FP8 KV cache, 256K context)
uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --no-mtp \
  --kv-cache-dtype fp8 \
  --max-concurrency 8 \
  --context 262144

# Start OpenAI-compatible server on http://127.0.0.1:8000/v1
../hyperflare-inference/target/release/flare run \
  ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --port 8000
```

### Exact BF16 KV Cache (Logit Parity / Quality Reference)

```bash
uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --no-mtp \
  --kv-cache-dtype bf16 \
  --max-concurrency 4 \
  --context 262144
```

### Multi-GPU Tensor Parallel (`TP2` / `TP4`, 128-Aligned Hadamard Sharding)

Because ExLlamaV3 `mul1` uses block-diagonal `128×128` Hadamard transforms along both `K` and `N`, `ignition export` shards `trellis`, `suh`, and `svh` zero-copy across `TP2` or `TP4` with zero requantization:

```bash
uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0,1 \
  --no-mtp \
  --kv-cache-dtype fp8 \
  --max-concurrency 16 \
  --context 262144
```

### DFlash-2 Speculative Decoding (`block_size=16`, Integration In Progress)

`meta-models/Muse-Glimmer-1.5-30B-assistant` (`f8417c127ef8`, `5.544 GB` BF16) uses `block_size=16`, `target_layer_ids=[1, 13, 25, 37, 49]`, and `mask_token_id=201818`. Once the DFlash-2 `draft_config.py` real-schema alignment and `online_mxfp8=True` path (`~2.92 GiB`) land on `muse-glimmer-1.5-exl3`, place the assistant directory at `<checkpoint>/assistant/` and omit `--no-mtp`:

```bash
uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --mtp-draft-tokens 7 \
  --kv-cache-dtype fp8 \
  --max-concurrency 8 \
  --context 262144
```

---

## 5. Smoke Test & Local Verification

```bash
# 1. Verify server health
curl -s http://127.0.0.1:8000/v1/models

# 2. Deterministic greedy smoke request
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Muse-Glimmer-1.5-30B",
    "temperature": 0,
    "max_tokens": 128,
    "messages": [{"role": "user", "content": "Compute 347 * 289. Output only the final integer."}]
  }'

# 3. Run aktor-verify offline (generates SHA-256 sealed receipt.json + receipt.png)
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 \
  --recipe ./aktor.json \
  --engine-version "$(git -C ./hyperflare-recipes rev-parse --short=9 HEAD)" \
  --yes
```

---

## 6. Re-Rendering Banners Locally (CPU-Only)

Both `assets/social-preview.png` and `assets/preview-banner.png` are deterministic `1280×640` PNGs rendered from `assets/backdrop-obsidian-infinity.jpg`, vendored OFL fonts in `assets/fonts/`, and live receipts in `ENGINE_PIN.json`:

```bash
python3 scripts/render_muse_glimmer_banners.py \
  --mode social-preview \
  --backdrop assets/backdrop-obsidian-infinity.jpg \
  --out assets/social-preview.png

python3 scripts/render_muse_glimmer_banners.py \
  --mode preview-banner \
  --backdrop assets/backdrop-obsidian-infinity.jpg \
  --pin ENGINE_PIN.json \
  --out assets/preview-banner.png
```
