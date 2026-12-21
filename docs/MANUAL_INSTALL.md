# Manual Install, Build & Launch Guide - Muse-Glimmer-1.5-30B EXL3 on Hyperflare

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Back to [`README.md`](../README.md) · Fidelity receipts & VRAM budgets: [`BENCHMARKS.md`](../BENCHMARKS.md)

> **Want one-command auto-setup?** Run `./install.sh` (or `./install.sh --dry-run` first) from the repo root. It auto-detects your Blackwell GPU, pins both repos, downloads the recommended checkpoint and drafter, exports the Helios core, and launches `flare run` against the exported core directory.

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
# 1. Clone pinned hyperflare-recipes branch with native dense EXL3 trellis_linear + unified muse_glimmer recipe
git clone --branch feat/muse-glimmer-1p5-exl3-unified https://github.com/aktor-lab/hyperflare-recipes.git
cd hyperflare-recipes
git rev-parse HEAD   # must print e9ca40c454a276d729d84a7e2e9efbc5c46a74b1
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

## 3. Download Live EXL3 Checkpoints & Calibrated Drafters

All 5 EXL3 target rungs and all 3 calibrated EXL3 DFlash-2 drafters are live in the **[`aktor-lab/muse-glimmer-15-30b-exl3`](https://huggingface.co/collections/aktor-lab/muse-glimmer-15-30b-exl3-6b25c3b6fa481a4771dceb0d)** Hugging Face collection. Target rungs are converted from `meta-models/Muse-Glimmer-1.5-30B` (`4bc2b4050e6e`) via `ExLlamaV3 v1.7.4` with `-cb mul1 -hb 6 -vb 16 -eb 16` (preserving all `809/809` BF16 vision tensors byte-identically on disk):

```bash
mkdir -p ./weights

# 6.0 bpw (21.04 GiB text / 24.62 GiB on disk - mean KL 0.00412, 98.54% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-6.0bpw

# 5.0 bpw (18.11 GiB text / 21.69 GiB on disk - mean KL 0.01395, 96.80% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-5.0bpw

# 4.0 bpw (15.18 GiB text / 18.76 GiB on disk - mean KL 0.02650, 95.39% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw

# 3.5 bpw (13.71 GiB text / 17.29 GiB on disk - mean KL 0.04128, 93.79% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.5bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-3.5bpw

# 3.0 bpw (12.25 GiB text / 15.83 GiB on disk - mean KL 0.06623, 92.19% top-1)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-3.0bpw
```

### Calibrated EXL3 DFlash-2 Drafters (For ExLlamaV3 Speculative Serving)

```bash
# 4.0bpw-mixed (1.5903 GiB - gate 139.21 tok/s, tau 2.8326, 26/32 parity)
hf download aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed

# 5.0bpw (1.8918 GiB - gate 138.18 tok/s, tau 2.8209, 26/32 parity)
hf download aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw

# 6.0bpw (2.1893 GiB - gate 134.02 tok/s, tau 2.8113, 26/32 parity)
hf download aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw
```

*Note for ExLlamaV3 serving: in `exllamav3/architecture/dflash2.py:_resolve_target`, `embed_modules=2` is only set inside the looped-target branch (`if visits:`). Because `MuseGlimmerTextModel` is non-looped (`visits is None`) yet stores `embed_norm` (`RMSNorm`) at `modules[1]`, attaching `DFlash2Model` in ExLlamaV3 skips `embed_norm` unless `_resolve_target` checks `modules[1]` on non-looped targets and sets `embed_modules=2`.*

---

## 4. Export & Serve Recipes

### Single-GPU Plain EXL3 (FP8 KV Cache - Recommended Default)

Works across 16 GB (RTX 5060 Ti / 5070 Ti / 5080), 24-32 GB (RTX 5090, RTX PRO 4500), 96 GB (RTX PRO 6000), and 121 GiB (DGX Spark GB10). Always set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` during export. There is no `--no-vision` flag in `ignition export`: `muse_glimmer` already exports text-only. For 16 GB consumer GPUs, the recommended profile is `3.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 with `--prefill-chunk-size 512 --max-concurrency 4 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-token-capacity 64 --speculative-graph-budget 6 --context 131072` and `--kv-cache-limit 32768` on `flare run` (`15.553 GiB` export peak, `15.029 GiB` serve at `32K` / `14.928 GiB` at `16K`). For plain `--no-mtp` opt-out on 16 GB GPUs (`13.793 GiB` peak VRAM), pass `--no-mtp` instead of the DFlash-2 flags.

Note that `ignition export` prints `Exported cache entry: <EXPORTED_CORE_DIR>` when it finishes. Pass that `<EXPORTED_CORE_DIR>` path (not `../weights/...`) to `flare run`:

```bash
cd ./hyperflare-recipes

# Export Helios core (TP1, FP8 KV cache, 256K context)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --no-mtp \
  --kv-cache-dtype fp8 \
  --max-concurrency 8 \
  --context 262144

# Start OpenAI-compatible server on http://127.0.0.1:8000/v1
# Replace <EXPORTED_CORE_DIR> with the path printed after "Exported cache entry:"
../hyperflare-inference/target/release/flare run \
  <EXPORTED_CORE_DIR> \
  --gpus 0 \
  --host 127.0.0.1 \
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

Because ExLlamaV3 `mul1` uses block-diagonal `128x128` Hadamard transforms along both `K` and `N`, `ignition export` shards `trellis`, `suh`, and `svh` zero-copy across `TP2` or `TP4` with zero requantization:

```bash
uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0,1 \
  --no-mtp \
  --kv-cache-dtype fp8 \
  --max-concurrency 16 \
  --context 262144
```

### DFlash-2 Speculative Decoding (`block_size=16`, `--mtp-draft-tokens 15`, Live)

Hyperflare supports two live DFlash-2 assistant formats (both `block_size=16`, `target_layer_ids=[1, 13, 25, 37, 49]`, `mask_token_id=201818`, using `--mtp-draft-tokens 15`):

1. **QAT `W4A16_NVFP4`** (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, `1.87 GB` on disk): wins decisively on bandwidth-bound GPUs (DGX Spark GB10, RTX PRO 4500) and leads 5-domain `c=1` mean and `c=16` on RTX PRO 6000.
2. **`online_mxfp8`** (`meta-models/Muse-Glimmer-1.5-30B-assistant`, `f8417c127ef8`, `5.16 GiB` BF16 on disk): wins every workload on RTX 5090 and leads `c=8` and `2K` prefill on RTX PRO 6000.

```bash
# Option A: download official QAT W4A16_NVFP4 assistant into <checkpoint>/assistant/
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw/assistant

# Option B: download BF16 assistant (served via online_mxfp8) into <checkpoint>/assistant/
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --local-dir ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw/assistant

# Export with live DFlash-2 (omit --no-mtp, pass --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16)
# Add --online-mxfp8 only when using the BF16 assistant (Option B); do NOT pass it for QAT NVFP4 (Option A).
# Add opt-in --two-stage-lm-head on >= 16 GB single-GPU (TP=1) deployments (+158..+160 MiB serving VRAM, -2,568 MiB saved vs BF16 copy, 0.00000 KL drift; TP > 1 not supported).
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --gpus 0 \
  --mtp-draft-tokens 15 \
  --no-mtp-adaptive-verification \
  --speculative-graph-budget 16 \
  --kv-cache-dtype fp8 \
  --max-concurrency 8 \
  --context 262144

# 16 GB Blackwell self-export (3.0 bpw + QAT W4A16_NVFP4 DFlash-2, --two-stage-lm-head OFF by default: 15.793 GiB export peak, 15.029 GiB serve @ 32K / 14.928 GiB @ 16K; optional --two-stage-lm-head: 15.775 GiB warm export, 15.186 GiB serve @ 32K / 15.084 GiB @ 16K)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run ignition export ../weights/Muse-Glimmer-1.5-30B-EXL3-3.0bpw \
  --gpus 0 \
  --kv-cache-dtype fp8 \
  --prefill-chunk-size 512 \
  --max-concurrency 4 \
  --context 131072 \
  --mtp-draft-tokens 15 \
  --no-mtp-adaptive-verification \
  --speculative-token-capacity 64 \
  --speculative-graph-budget 6

# Serve the exported Helios core
# Replace <EXPORTED_CORE_DIR> with the path printed after "Exported cache entry:"
../hyperflare-inference/target/release/flare run \
  <EXPORTED_CORE_DIR> \
  --gpus 0 \
  --host 127.0.0.1 \
  --port 8000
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

Both `assets/social-preview.png` and `assets/preview-banner.png` are deterministic `1280x640` PNGs rendered from `assets/jolly_glimmer_backdrop.png`, vendored OFL fonts in `assets/fonts/`, and live receipts in `ENGINE_PIN.json` (pass `--pin ENGINE_PIN.json` for `preview-banner`):

```bash
python3 scripts/render_muse_glimmer_banners.py \
  --mode social-preview \
  --backdrop assets/jolly_glimmer_backdrop.png \
  --out assets/social-preview.png

python3 scripts/render_muse_glimmer_banners.py \
  --mode preview-banner \
  --backdrop assets/jolly_glimmer_backdrop.png \
  --pin ENGINE_PIN.json \
  --out assets/preview-banner.png
```
