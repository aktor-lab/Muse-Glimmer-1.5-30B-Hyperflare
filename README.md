<div align="center">
  <img src="assets/preview-banner.png" alt="Muse-Glimmer-1.5-30B EXL3 on Hyperflare - Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/collections/aktor-lab/muse-glimmer-15-30b-exl3-6b25c3b6fa481a4771dceb0d"><img src="https://img.shields.io/badge/Hugging_Face-EXL3_Collection-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face EXL3 Collection" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

# Muse-Glimmer-1.5-30B EXL3 on Hyperflare

Run Meta Superintelligence Labs' **[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (29.78B dense hybrid multimodal model with 1M context and DFlash-2 speculative decoding) locally using our quantized EXL3 weights and native Blackwell kernels in **[NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference)**. Requires an **NVIDIA Blackwell GPU** (RTX 50-series, RTX PRO, or DGX Spark; `sm_120` / `sm_121`), **CUDA 13.0+**, **Python 3.12 (`uv`)**, **Rust** (`cargo`), and `>= 25 GB` free disk per checkpoint (`>= 32 GB` recommended with a DFlash-2 assistant).

---

## Quick Start

```bash
git clone https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare.git && cd Muse-Glimmer-1.5-30B-Hyperflare
./install.sh
```

`./install.sh` checks your GPU (no `sudo`, never touches drivers/CUDA), clones the pinned Hyperflare stack, downloads the recommended EXL3 weights, exports the native Helios core (text-only), and serves an OpenAI-compatible endpoint at `http://127.0.0.1:8000/v1`.

**What `./install.sh` auto-picks for your GPU:**

- **RTX PRO 6000 / >= 80 GiB (`sm_120`):** `4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `1M` context (`1048576`), `max-concurrency 16` (auto-fills `~75 GiB` = `~11.8M` FP8 KV pool).
- **32 GB Blackwell (`RTX 5090` / `RTX PRO 4500`, `sm_120`):** `4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `256K` context (`262144`), `max-concurrency 8` (auto-fills `~12.7 GiB` = `~1.89M` FP8 KV pool; prints tip for optional `--drafter mxfp8` on RTX 5090).
- **24 GB Blackwell (`sm_120`):** `3.5 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `256K` context, `max-concurrency 4` (`--speculative-graph-budget 10`).
- **16 GB Blackwell (`RTX 5060 Ti / 5070 Ti / 5080`, `sm_120`):** `3.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--prefill-chunk-size 512`, `128K` context, `max-concurrency 4`, `--speculative-token-capacity 64`, `--speculative-graph-budget 6`, `--kv-cache-limit 32768` (`15.553 GiB` export peak, `15.029 GiB` serve at `32K` / `14.928 GiB` at `16K`; pass `--drafter off` for plain `--no-mtp` at `13.793 GiB`).
- **DGX Spark GB10 121 GiB (`sm_121` / Arm64):** `4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `256K` context, `max-concurrency 8` (`~2.10M` FP8 KV pool default; use `--kv-cache-limit memory --memory-limit 96G` for `~12M` shared KV pool).

**Common overrides:**

```bash
./install.sh --dry-run                                   # preview detected profile & exact commands
./install.sh --rung 5.0                                  # choose 3.0 | 3.5 | 4.0 | 5.0 | 6.0 bpw
./install.sh --context 1048576                           # enable full 1M context on 32 GB+ cards
./install.sh --kv-cache-limit memory --memory-limit 96G  # DGX Spark ~12M shared FP8 KV pool
```

*(Browse all 5 targets + 3 calibrated EXL3 drafters in the **[Hugging Face EXL3 Collection](https://huggingface.co/collections/aktor-lab/muse-glimmer-15-30b-exl3-6b25c3b6fa481a4771dceb0d)**.)*

<details>
<summary>Prefer manual commands? Expand 3-step manual install</summary>

```bash
# Step 1: Clone pinned recipe branch and build native Rust Helios `flare` CLI
git clone --branch feat/muse-glimmer-1p5-exl3-unified https://github.com/aktor-lab/hyperflare-recipes.git
cd hyperflare-recipes && git checkout 5e290d3c && uv sync && cd ..

git clone https://github.com/NVIDIA/hyperflare-inference.git
cd hyperflare-inference && git checkout --detach fa06ae29d && cargo build --release -p flare-cli && cd ..

# Step 2: Download 4.0 bpw EXL3 target weights (+ optional fast DFlash-2 assistant)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw

# Optional (recommended on 24+ GB GPUs & DGX Spark): official QAT NVFP4 DFlash-2 assistant (1.87 GB)
hf download meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw/assistant
```

**Step 3: Export & serve** (`ignition export` prints `Exported cache entry: <EXPORTED_CORE_DIR>`; pass that exported core directory to `flare run`, not `./weights/...`. There is no `--no-vision` flag because `muse_glimmer` already exports text-only):

```bash
# Fast DFlash-2 mode (recommended for 16+ GB GPUs & DGX Spark; for 16 GB add --prefill-chunk-size 512 --max-concurrency 4 --speculative-token-capacity 64 --speculative-graph-budget 6 on 3.0bpw and --kv-cache-limit 32768 on flare run)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --directory ./hyperflare-recipes ignition export "$PWD/weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw" \
  --gpus 0 --mtp-draft-tokens 15 --no-mtp-adaptive-verification --speculative-graph-budget 16 \
  --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
./hyperflare-inference/target/release/flare run <EXPORTED_CORE_DIR> --gpus 0 --host 127.0.0.1 --port 8000
```

```bash
# Plain opt-out mode (--no-mtp, smallest VRAM; 13.793 GiB on 3.0bpw with --context 131072 --max-concurrency 4 and --kv-cache-limit 32768)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run --directory ./hyperflare-recipes ignition export "$PWD/weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw" \
  --gpus 0 --no-mtp --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
./hyperflare-inference/target/release/flare run <EXPORTED_CORE_DIR> --gpus 0 --host 127.0.0.1 --port 8000
```

Quick sanity check once the server is up: `curl -s http://127.0.0.1:8000/v1/models`

*(Need BF16 KV exact parity checks, multi-GPU TP2/TP4 sharding, or the BF16 `online_mxfp8` assistant? See **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)**.)*

</details>

### 1-Prompt Coding Agent Install

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Set up and run Muse-Glimmer-1.5-30B EXL3 on Hyperflare locally using https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare.
Follow AGENTS.md and ENGINE_PIN.json strictly: check GPU compute_cap (>=12.0), CUDA (>=13.0), Python 3.12, and free disk (>=25 GB / >=32 GB with DFlash-2) first;
never modify drivers/CUDA or run sudo without asking; run ./install.sh --dry-run to confirm the auto-selected profile, then run ./install.sh
(which pins aktor-lab/hyperflare-recipes@5e290d3c and NVIDIA/hyperflare-inference@fa06ae29d, exports the core, and launches flare run <EXPORTED_CORE_DIR>);
smoke test /v1/models and /v1/chat/completions; then run aktor-verify against the live server and report the receipt.png path and verified numbers.
```

---

## Verified Speeds at a Glance

Realistic multi-domain `c=1` throughput (`4.0 bpw` + DFlash-2, FP8 KV; not synthetic short or repeated-text peaks):

- **RTX PRO 6000 96 GB (`sm_120a`, QAT `W4A16_NVFP4`):** **`274.6 tok/s`** 5-domain mean (`tau=4.55`, `16.52 ms/r`) · `1,127 tok/s` plain `c=64` · `5,069 tok/s` `2K` prefill (`4,255` at `64K`).
- **RTX 5090 32 GB (`sm_120a`, `online_mxfp8`, `job-498068c680`):** **`211.9 tok/s`** 4-prompt mean (`259.7` code / `164.1` prose, `18.01 ms/r`) · `692 tok/s` plain `c=32` · `3,380 tok/s` `2K` prefill.
- **RTX PRO 4500 32 GB (`sm_120a`, QAT `W4A16_NVFP4`, `5e290d3c` self-export ladder):**
  - **`3.0 bpw` (16 GB consumer self-export & serve):** **`15.553 GiB`** export peak, **`14.928 GiB`** serve at `16K` / **`15.029 GiB`** at `32K` KV (zero VRAM drift), **`196.02` / `192.14 tok/s`** 5-domain mean (`26.05-28.58 ms/r` steady), `c=4` **`399.33` / `341.01 tok/s`**, `8K` prefill **`1,971.5` / `1,930.9 tok/s`**, `256`-pos KL `0.04554` / `0.04933`.
  - **`3.5 bpw` (24 GB class):** **`18.029 GiB`** export peak, **`16.932 GiB`** serve (`32K`), **`157.11 tok/s`** 5-domain mean (`28.53-28.77 ms/r` steady), `c=4` `321.08` / `c=8` **`381.72 tok/s`**, `8K` prefill `1,904.8 tok/s`, `256`-pos KL `0.04622`.
  - **`4.0 bpw` (24-32 GB workstation):** **`20.482 GiB`** export peak, **`19.162 GiB`** serve (`32K`), **`168.27 tok/s`** 5-domain mean (`27.98-29.12 ms/r` steady), `c=4` `343.79` / `c=8` **`397.47`** / `c=16` `386.62 tok/s`, `8K` prefill `1,904.8 tok/s`, `256`-pos KL **`0.01663`**.
  - Prior locked 5-domain baseline (`4faae971`, `4.0 bpw`): **`156.8 tok/s`** mean (`171.5` med, `3.24x`, `tau=4.31`, `27.36 ms/r`) vs Plain `48.5 tok/s` (`c=16` `437.2` DF2 / `374.6` Plain, `1,581,056` KV tokens, `609/609` prefix hits).
  - *Honest `tau` note:* 5-domain `tok/s` varies with greedy `tau` across prompts (`3.0 bpw` drew `tau=7.50` on `json_schema` vs `3.86` at `3.5 bpw` and `3.10` at `4.0 bpw`), while steady `ms/round` is bitrate-monotonic (`26.05-28.58` / `28.53-28.77` / `27.98-29.12 ms/r`).
- **DGX Spark GB10 121 GiB (`sm_121a`, QAT `W4A16_NVFP4`):** **`57.1 tok/s` median / `50.5 tok/s` mean** (9-bridge `c=8`, `78.02 ms/r`; 10-bridge `47.4` med / `45.5` mean, `77.85 ms/r`) · `344 agg / 383 sum tok/s` plain `c=32` · `1,103 tok/s` `2K` prefill.

See the full 4-GPU 3-axis benchmark matrix below and **[`BENCHMARKS.md`](BENCHMARKS.md)** for complete fidelity receipts and VRAM budgets.

---

## Live 4-GPU Hyperflare 3-Axis Benchmarks (`flare run`, FP8 KV)

All numbers below were measured end-to-end on native Rust `flare run` (Helios runtime) with exported native cores and zero `ignition debug-serve` numbers. Multi-domain `c=1` averages lead; code-specific and short-prompt numbers are listed separately for reference. Drafter format (`online_mxfp8` vs QAT `W4A16_NVFP4`) is labeled on every row.

| GPU (`Arch`, SMs, Peak BW) | Rung & Mode (`draft_tokens=15`) | `c=1` Multi-Domain Mean / Med (`tok/s` / `tau` / `ms/r`) | Code-Specific / Short Ref (`tok/s`) | Batched Concurrency (`tok/s`) | Uncached Prefill `2K / 8K / 32K / 64K` (`tok/s`) | Loaded / Notes |
|---|---|---:|---:|---|---|---|
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`kv_pair` live) | **`274.60`** 5-dom mean (`tau=4.549`, **`16.52 ms/r`**) | `489.50` short med (`561.37` pk) | `c=8`: `579.61` · `c=16`: **`961.52`** · `c=32`: `915.91` | `4,981.8` / `4,928.5` / `4,618.1` / n/a | `18.98 GiB` loaded; live KL `n=128`: `0.01968` (`96.88%` top-1) |
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** (`kv_pair` live) | `245.17` 5-dom mean (`tau=4.190`, `17.05 ms/r`) | `582.85` short med (`663.81` pk) | `c=8`: `795.68` · `c=16`: `835.79` · `c=32`: `869.36` | **`5,068.6`** / `4,926.7` / `4,666.0` / n/a | `20.64 GiB` loaded, `73.72 GiB` KV (`11.58M` tok) |
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, S2 Opt) | `75.41` 5-dom mean (`13.26 ms/tok`) | `71.57` short | `c=8`: `445.37` · `c=16`: `681.87` · `c=32`: `794.30` · **`c=64`: `1,127.32`** | `4,923.6` / `4,825.8` / `4,538.8` / **`4,255.2`** | `16.24 GiB` loaded; `3.0/5.0/6.0 bpw` smoke: `77.69 / 61.57 / 55.78 tok/s` |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** (`job-498068c680`) | **`211.88`** 4-prompt mean (`18.01 ms/r`) | `259.65` code (`tau=4.72`) / `164.11` prose (`tau=2.91`) | `c=8`: **`650.94`** (`tau=10.77`) | `3,380` / `3,303` / `3,118` / n/a | Verified `job-498068c680`; 3/3 smoke exact vs Plain; **no KL parity run on Site B** |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`job-498068c680`) | `180.95` 4-prompt mean (`17.38 ms/r`) | `208.25` code (`tau=3.67`) / `153.65` prose (`tau=2.62`) | `c=8`: `602.01` (`tau=9.31`) | `3,351` / `3,266` / `3,099` / n/a | Repeated fixed-256: `727.70` NVFP4 / `753.62` MXFP8 (distinct from diverse chat) |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, `job-498068c680`) | `74.42` 4-prompt mean (`13.63 ms/tok`) | `74.47` code / `74.37` prose | `c=8`: `384.71` · `c=16`: `558.10` · **`c=32`: `691.58`** | `3,360` / `3,276` / `3,096` / n/a | `32,065 MiB` auto-sized KV pool; 0 OOM |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, 16 GB self-export, `kv=16K / 32K`) | **`196.02` / `192.14`** 5-dom mean (`tau=6.09`, **`26.05-28.58 ms/r`** steady) | `301.6` / `295.3` `quicksort` | `c=4`: **`399.33`** (`16K`) / `341.01` (`32K`) | `1,932.9` / **`1,971.5`** (`16K`) · `1,891.8` / `1,930.9` (`32K`) | **`15.553 GiB`** export peak; **`14.928 GiB`** (`16K`) / **`15.029 GiB`** (`32K`) serve; `n=256` KL `0.04554` / `0.04933` (`86.72%` / `87.50%` top-1) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.5 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, `kv=32K`) | `157.11` 5-dom mean (`tau=5.33`, `28.53-28.77 ms/r` steady) | `279.7` `quicksort` | `c=4`: `321.08` · `c=8`: **`381.72`** | `1,725.4` / `1,904.8` / n/a / n/a | **`18.029 GiB`** export peak; **`16.932 GiB`** serve; `n=256` KL `0.04622` (`88.67%` top-1); `k3p5_stage1` active |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, `kv=32K`) | `168.27` 5-dom mean (`tau=5.21`, `27.98-29.12 ms/r` steady) | `299.9` `quicksort` | `c=4`: `343.79` · `c=8`: **`397.47`** · `c=16`: `386.62` | `1,724.7` / `1,904.8` / n/a / n/a | **`20.482 GiB`** export peak; **`19.162 GiB`** serve; `n=256` KL **`0.01663`** (`89.06%` top-1); `k4_stage1` active |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.0 bpw` Plain `--no-vision`** (16 GB opt-out gate) | `50.93` stream (`19.63 ms` ITL) | n/a (plain) | `c=4`: **`169.95`** | `1,998.5` / **`2,042.9`** / `1,997.9` / n/a | **`13.793 GiB` peak PID VRAM (PASS `< 14.5 GiB`)**, `n=256` med KL `0.00383` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.5 bpw` + DFlash-2 QAT `W4A16_NVFP4`** | `153.06` 5-dom mean (`tau=5.85`, `35.75 ms/r`) | `255.4` code (`tau=13.14`) | `c=8`: `325.06` (`tau=6.05`) | `1,471.6` / `1,915.5` / `1,851.5` / n/a | `16.86 GiB` loaded (native fractional `mul1`), med KL `0.00270` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`d=15`, locked 5-dom) | **`156.82`** mean / `171.51` med (`3.24x`, `tau=4.31`, **`27.36 ms/r`**) | `336.03` short med | `c=8`: `335.15` · `c=16`: **`437.16`** | `2,048.8` / `1,931.8` / `1,914.2` / n/a | `18.41 GiB` loaded (`1,581,056` KV tok, `609/609` prefix hits); same locked 5-dom suite as PRO 6000 (`274.60` / `16.52 ms/r`) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, locked 5-dom) | `48.46` mean (`48.53` med, `20.64 ms/r`) | `48.07` short med | `c=8`: `253.96` · `c=16`: `374.58` | `2,055.6` / `1,997.8` / `1,891.4` / n/a | `16.22 GiB` loaded (`1,925,120` KV tok, `609/609` prefix hits); `n=128` med KL `0.00218`, `top1=98.44%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** | `141.35` 5-dom mean (`tau=5.48`, `36.32 ms/r`) | `244.4` code (`tau=12.25`) | `c=8`: `359.25` (`tau=7.19`) | n/a / `1,957.7` / n/a / n/a | `19.98 GiB` loaded (`11.0 GiB` KV), prior suite |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, `c=32`, prior suite) | `44.13` stream (`45.24` decode-only) | n/a (plain) | `c=8`: `286.87` · `c=16`: `288.53` · **`c=32`: `490.60`** | `1,896.4` / `1,962.5` / `1,911.9` / n/a | `16.2 GiB` loaded, med KL `0.00181`, `top1=89.84%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`5.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** | `136.61` 5-dom mean (`tau=6.17`, `40.81 ms/r`) | `249.4` code (`tau=15.50`) | `c=8`: `317.03` (`tau=6.34`) | `1,351.6` / `1,756.9` / `1,713.2` / n/a | `21.26 GiB` loaded, med KL `0.00095`, `top1=89.06%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`6.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** | `129.78` 5-dom mean (`tau=5.66`, `41.55 ms/r`) | `250.2` code (`tau=12.70`) | `c=8`: `316.12` (`tau=6.47`) | `1,328.9` / `1,728.4` / `1,686.8` / n/a | `24.19 GiB` loaded, med KL `0.00085`, `top1=89.84%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`3.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | **`54.43`** mean / `50.31` med (`66.77 ms/r`) · Plain `19.43` | `92.04` `spec_chat` max | `c=8`: Plain `131.08 / 143.10` · DF2 **`138.13 agg / 166.26 sum`** | `1,205.3` / `1,164.8` (DF2) · `1,234.1` / `1,179.6` (Plain) | `14.3 GiB` loaded (DF2); med KL `0.00347`, `top1=87.11%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`4.0 bpw` QAT `W4A16_NVFP4` (9-bridge / 10-bridge)** (`66c916c9`) | **`50.50` mean / `57.08` med** (`78.02 ms/r`, 9-bridge) · `45.50 / 47.36` (`77.85 ms/r`, 10-bridge) | `64.71` / `59.07` `spec_chat` max | `c=8`: `123.25 / 150.30` · Plain `c=32`: **`344.44 agg / 382.99 sum`** | `1,085.6` / `1,039.2` / `1,007.6` (Plain) | Plain `16.01`; `17.2 GiB` loaded (DF2); med KL `0.00169`, `top1=89.45%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`4.0 bpw` Full 52-Layer Fused** (`0aeccef7`) | DF2: `47.54` chat code / `49.75` prose / `43.18` conv · Plain `15.94` | `99.88` `code_short` (`tau=7.05`), `91.18` `code_long4k` | Plain `c=32`: `303.26` · DF2 `c=32`: `293.35` (`c=8`: `145.11`) | **`1,103.2`** / **`1,088.3`** / **`1,041.1`** / n/a | `n=128` KL `0.02486` (`98.44%` top-1) matched Plain vs DF2 |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`5.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | `44.56` mean / `46.47` med (`90.37 ms/r`) · Plain `13.19` | `66.24` `spec_chat` max | `c=8`: Plain `91.12 / 98.65` · DF2 `108.13 / 138.21` | `937.3` / `935.7` (DF2) · `945.4` / `940.4` (Plain) | `20.1 GiB` loaded (DF2); med KL **`0.00076`**, `top1=90.23%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`6.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | `36.43` mean / `38.31` med (`102.26 ms/r`) · Plain `11.33` | `48.34` `spec_chat` max | `c=8`: Plain `78.85 / 85.08` · DF2 `94.03 / 117.35` | `829.6` / `830.8` (DF2) · `838.7` / `828.0` (Plain) | `23.1 GiB` loaded (DF2); med KL **`0.00068`**, `top1=89.45%` |

### Key Benchmark Disclosures
- **RTX 5090 Site B honesty note:** All verified RTX 5090 numbers above are from **`job-498068c680`** (distinct from failed `job-c205cd4759`, which exited before `3.0 bpw` export and was not retried). **KL parity was NOT run on Site B** (the BF16 reference bundle resides on Site A); all 3 greedy smoke prompts (`arith`, `code`, `json`) matched Plain character-for-character (`3/3` exact).
- **Multi-domain means vs short/code-specific numbers:** All headline `c=1` callouts use realistic multi-domain averages/medians: PRO 6000 `274.60 tok/s` (locked 5-domain mean, QAT `W4A16_NVFP4`), RTX 5090 `211.88 tok/s` (`(259.65 + 164.11) / 2` across code and prose prompts, `online_mxfp8`), PRO 4500 `156.82 tok/s` mean / `171.51` med (exact same locked 5-domain suite, `3.24x` over Plain `48.46`, QAT `W4A16_NVFP4`), and DGX Spark GB10 `57.08` median / `50.50` mean (9-bridge `66c916c9` QAT `W4A16_NVFP4`; 10-bridge `47.36` med / `45.50` mean). On DGX Spark GB10, `382.99` at `c=32` is sum-decode (`344.44` aggregate wall).
- **Drafter format tradeoffs (`online_mxfp8` vs QAT `W4A16_NVFP4`):**
  - On bandwidth-bound **DGX Spark GB10** (`273 GB/s` LPDDR5X) and 82-SM **RTX PRO 4500** (`896 GB/s`), official QAT `W4A16_NVFP4` (`1.87 GB`) wins decisively across round latency, throughput, and VRAM headroom (`+32.2%` 5-domain mean on PRO 4500; `-5.3 ms/round` and `+13-17%` decode on GB10).
  - On **RTX 5090** (`1,792 GB/s`), `online_mxfp8` adds only `+0.63 ms/round` while boosting `tau` (`4.72` vs `3.67` on code), winning every workload. On **RTX PRO 6000**, QAT `W4A16_NVFP4` leads 5-domain mean (`274.60` vs `245.17`) and `c=16` (`961.52`), while `online_mxfp8` leads `c=8` (`795.68`) and `2K` prefill (`5,068.6`).
- **Prompt-Suite & `ms/round` Apples-to-Apples Note:** Plain `c=1` on RTX PRO 6000 (`75.41 tok/s`, `13.26 ms`) and RTX 5090 (`74.42 tok/s`, `13.63 ms`) match within `1.3%` on their identical `1,792 GB/s` GDDR7 bus. For DFlash-2, per-round latency scales cleanly with hardware (`16.52 ms/r` PRO 6000, `17.38-18.01 ms/r` RTX 5090 before the unified `kv_pair` + `head_norm_rope_qk` kernels, `30.31-33.33 ms/r` PRO 4500 at `896 GB/s`, `78.02 ms/r` DGX Spark at `273 GB/s`), while headline `tok/s` differs across GPUs because each overnight run used a different prompt suite (`tau=4.55` PRO 6000 5-domain, `tau=3.82` RTX 5090 harder 2-code+2-prose suite, `tau=6.47` PRO 4500 easier 5-domain suite with `code_quicksort` `tau=12.70`).
- **DFlash-2 logit scaling fix:** Omitted `output_multiplier` and `final_logit_softcapping` fields in `dflash_config` now default to `1.0` and `None` instead of inheriting the target model's `0.196116` multiplier and `20.0` softcap, fixing a `5.10x` logit shrink and unlocking full DFlash-2 acceptance across all four GPUs.
- **Bitrate-monotonic `ms/round` vs greedy `tau` on the `5e290d3c` ladder:** On the verified `3.0 / 3.5 / 4.0 bpw` DFlash-2 self-export ladder (`receipts/pro4500_3p0_3p5_4p0_df2_selfexport_ladder.md`), 5-domain `tok/s` varies with greedy `tau` (`3.0 bpw` drew `tau=7.50` on `json_schema` vs `3.86` at `3.5 bpw` and `3.10` at `4.0 bpw`), while steady `ms/round` scales monotonically with bitrate (`26.05-28.58` / `28.53-28.77` / `27.98-29.12 ms/r`). All three rungs run active multi-bitrate fused K+V kernels (`exl3_kv_pair_k3_stage1`, `k3p5_stage1`, `k4_stage1`) with `0 MiB` serving VRAM drift.

---

## Live Hugging Face EXL3 Collection (5 Targets + 3 Calibrated Drafters)

Collection: **[`aktor-lab/muse-glimmer-15-30b-exl3`](https://huggingface.co/collections/aktor-lab/muse-glimmer-15-30b-exl3-6b25c3b6fa481a4771dceb0d)**

All 5 EXL3 target rungs (`6.0 / 5.0 / 4.0 / 3.5 / 3.0 bpw`, `-cb mul1 -hb 6 -eb 16 -vb 16`) for the 29.78B dense hybrid SWA-2048/Global NoPE multimodal transformer (`1M` max context) and all 3 calibrated EXL3 DFlash-2 drafters (`4.0bpw-mixed`, `5.0bpw`, `6.0bpw`) are **live on Hugging Face**. Under our **[`aktor-lab/hyperflare-recipes`](https://github.com/aktor-lab/hyperflare-recipes)** recipe (`feat/muse-glimmer-1p5-exl3-unified` @ `5e290d3c`), EXL3 weights execute zero-copy through native `b12x.gemm.trellis_linear` Blackwell kernels (`sm_120` / `sm_121`; pre-Blackwell GPUs unsupported) with zero runtime `exllamav3_ext` dependency, preserving all **`809/809` BF16 ViT-G/14 vision tensors** untouched on disk (`vision_bits in {6, 16}` supported).

### EXL3 Target Rungs (`-cb mul1 -hb 6 -eb 16 -vb 16`, `130,956` Held-Out Positions vs BF16)

| Rung | Hugging Face Repo | Commit SHA | Text / On-Disk | Mean KL (Med) | Top-1 Match | PPL Delta | Vision BF16 |
|---|---|---|---:|---:|---:|---:|---|
| **`6.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-6.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw) | `d76a6c89461b` | `21.04` / `24.62 GiB` | **`0.0041`** (`0.0002`) | **`98.54%`** | `+0.09%` | `809/809` exact |
| **`5.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-5.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw) | `a2dae4b83b2f` | `18.11` / `21.69 GiB` | **`0.0139`** (`0.0009`) | **`96.80%`** | **`-0.15%`** | `809/809` exact |
| **`4.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-4.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw) | `021284514156` | `15.18` / `18.76 GiB` | **`0.0265`** (`0.0024`) | **`95.39%`** | **`+0.06%`** | `809/809` exact |
| **`3.5 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-3.5bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.5bpw) | `5386e440923c` | `13.71` / `17.29 GiB` | `0.0413` (`0.0044`) | `93.79%` | `+0.90%` | `809/809` exact |
| **`3.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-3.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw) | `1b5f2e4dc539` | `12.25` / `15.83 GiB` | `0.0662` (`0.0086`) | `92.19%` | `+2.21%` | `809/809` exact |

*Note on `-vb 6` 16 GB multimodal fit (`vision_quant_study.json`, `job-a8a959143d`, 12 images / 768 scored positions):* Data-free EXL3 `-vb 6` compresses the ViT-G/14 vision tower from `3.580 GiB` disk (`3.694 GiB` VRAM) to `1.432 GiB` disk (`1.505 GiB` VRAM), bringing `3.0 bpw` from `15.828 GiB` down to **`13.680 GiB`** (`0.820 GiB` headroom under `14.5 GiB` on 16 GB consumer GPUs). Cosine mean is `0.9872` (SQNR `16.27 dB`, `93.36%` top-1, `0.0892` mean KL / `0.0049` median KL), though data-free `-vb 6` is not strictly lossless (`0/12` exact 64-tok greedy match, minor chart/OCR drift). `-vb 5` drops to `13.465 GiB` with `0.1569` mean KL, and `-vb 4` hits a qualitative cliff (`0.1756` mean KL, misidentifies a kitten as a puppy and flips OCR text). Keep BF16 vision (`-vb 16`) on 24+ GB tiers.

### Calibrated EXL3 DFlash-2 Drafters (32-Prompt ExLlamaV3 Acceptance Gate vs `4.0 bpw` Target)

| Drafter Rung | Hugging Face Repo | Commit SHA | Disk Size | Gate `tok/s` (Speedup vs Plain `84.81`) | `tau` (Delta vs BF16 `2.8124`) | Acc % | Greedy Parity vs Plain |
|---|---|---|---:|---:|---:|---:|---:|
| **`BF16` Master** | `meta-models/Muse-Glimmer-1.5-30B-assistant` | `f8417c127ef8` | `5.1636 GiB` | `119.93` (`1.414x`) | `2.8124` (`0.0000`) | `12.08%` | `26/32` (`81.25%`) |
| **`4.0bpw-mixed`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed) | `8412b274ab5d` | **`1.5903 GiB`** | **`139.21`** (**`1.641x`**) | **`2.8326`** (`+0.0202`) | **`12.22%`** | `26/32` (`81.25%`) |
| **`5.0bpw`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw) | `a7da707305d9` | `1.8918 GiB` | `138.18` (`1.629x`) | `2.8209` (`+0.0085`) | `12.14%` | `26/32` (`81.25%`) |
| **`6.0bpw`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw) | `69084cda25ea` | `2.1893 GiB` | `134.02` (`1.580x`) | `2.8113` (`-0.0011`) | `12.08%` | `26/32` (`81.25%`) |

> [!NOTE]
> **ExLlamaV3 serving note (`exllamav3/architecture/dflash2.py:_resolve_target`):** `DFlash2Model._resolve_target` only sets `embed_modules=2` inside the looped-target branch (`if visits:`). Because `MuseGlimmerTextModel` is non-looped (`visits is None`) yet places `embed_norm` (`RMSNorm`) at `modules[1]`, attaching `DFlash2Model` in ExLlamaV3 skips `embed_norm` unless `_resolve_target` adds a non-looped check setting `embed_modules=2`.

---

## Verify Locally (`aktor-verify`)

While `flare run` is serving on `http://127.0.0.1:8000/v1`, verify your own machine offline (`receipt.json` SHA-256 sealed + `receipt.png` card; nothing is uploaded):

```bash
uvx --from git+https://github.com/aktor-lab/aktor-verify@v0.1.6 aktor-verify \
  --url http://127.0.0.1:8000/v1 --recipe ./aktor.json \
  --engine-version "$(git -C ./hyperflare-recipes rev-parse --short=9 HEAD)" --yes
```

---

## License & Credits

- **License:** Recipes, configs, scripts, and receipts in this repository are licensed under **[Apache-2.0](LICENSE)**.
- **Upstream weights & tooling:** Base model `meta-models/Muse-Glimmer-1.5-30B`, BF16 DFlash-2 assistant `meta-models/Muse-Glimmer-1.5-30B-assistant`, and QAT NVFP4 assistant `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` are Apache-2.0 (Meta Superintelligence Labs / Inco AI); quantization uses `ExLlamaV3` (`v1.7.4`) and runtime serving uses `NVIDIA/hyperflare-inference`. See **[`NOTICE`](NOTICE)**.
- **Equal co-authors:** Built by equal collaborators **Lasse ([@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz ([@niklaslenz_ai](https://x.com/niklaslenz_ai))** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)).

---

## For Coding Agents & Automation

- **Machine-readable pins & contracts:** **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (engine/recipe commits, all 5 live EXL3 targets, all 3 live calibrated drafters, vision quantization study, 4-GPU 3-axis receipts, banner data) · **[`aktor.json`](aktor.json)** (`aktor-verify` manifest) · **[`AGENTS.md`](AGENTS.md)** (agent checklist).

| Hardware Class | Recipe Repo & Branch | Pinned Commit | CUDA Arch |
|---|---|---|---|
| **RTX PRO 6000 / 5090 / PRO 4500 / 16 GB** | `aktor-lab/hyperflare-recipes` (`feat/muse-glimmer-1p5-exl3-unified`) | `5e290d3c` (base `98b523e7`) | `sm_120` |
| **DGX Spark GB10 121 GiB (Arm64)** | `aktor-lab/hyperflare-recipes` (`feat/muse-glimmer-1p5-exl3-unified`) | `5e290d3c` (base `98b523e7`) | `sm_121` |
| **Helios Runtime (`flare` CLI)** | `NVIDIA/hyperflare-inference` (`main`) | `fa06ae29d` (bench `95002af7`) | `sm_120` / `sm_121` |

- **Preflight & benchmark hygiene:** Verify `compute_cap >= 12.0`, `nvcc >= 13.0`, Python 3.12, and `>= 25 GB` free disk before exporting; run warm-server benchmarks at stock clocks (disclose any power/clock cap), use `--kv-cache-dtype bf16` for exact KV parity checks, and never edit `receipt.json`.
- **Verification exit codes (`aktor-verify`):** `0` = pass (report `receipt.png`), `2` = sanity fail, `3` = below expected range, `1` = tool error.
- **Deep references:** **[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** · **[`receipts/`](receipts/)**.
