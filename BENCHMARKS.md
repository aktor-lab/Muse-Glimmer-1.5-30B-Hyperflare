# Muse-Glimmer-1.5-30B EXL3 on Hyperflare - Fidelity Receipts, VRAM Budgets & Live 4-GPU Benchmarks

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Back to [`README.md`](README.md) · Manual install & launch flags: [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md) · Raw receipts index: [`receipts/README.md`](receipts/README.md)

---

## 1. Release Status & Pinned Stack

- **Release status:** `live_verified` (see [`ENGINE_PIN.json`](ENGINE_PIN.json)).
- **Pinned recipe fork:** `aktor-lab/hyperflare-recipes` branch `feat/muse-glimmer-1p5-exl3-unified` @ `e9ca40c4` (full SHA `e9ca40c454a276d729d84a7e2e9efbc5c46a74b1`, prior BF16 two-stage `d94002e8`, EXL3 decode/concurrency kernels `e55a84a0`, base `98b523e7e895301ee818f5cd4db6949596aab555`). Replaces the duplicate `2.51 GiB` BF16 `lm_head` in opt-in `--two-stage-lm-head` with zero-copy EXL3 MUL1 Stage-2 refinement over resident `(trellis, suh, svh)` tensors, cutting serving VRAM overhead from `+2,726 MiB` to `+158..+160 MiB` (`-2,568 MiB` / `-2.508 GiB` saved) and unlocking opt-in `--two-stage-lm-head` for 16 GB+ single-GPU `TP=1` deployments while keeping `--two-stage-lm-head` OFF by default (`14.928 / 15.029 GiB` serving on 16 GB `3.0 bpw`).
- **Pinned runtime:** `NVIDIA/hyperflare-inference` branch `main` @ `fa06ae29d` (full SHA `fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da`; benchmark runtime `95002af7`).
- **Quantizer:** `ExLlamaV3 v1.7.4` (`813d9d3f`), flags `-cb mul1 -hb 6 -vb 16 -eb 16`.
- **Verified deliverables:**
  - All 5 EXL3 target rungs (`6.0 / 5.0 / 4.0 / 3.5 / 3.0 bpw`) live in the [Hugging Face EXL3 collection](https://huggingface.co/collections/aktor-lab/muse-glimmer-15-30b-exl3-6b25c3b6fa481a4771dceb0d) with full held-out teacher-forced fidelity vs BF16 (`116` rows, `130,956` scored positions across `8` domains, eval SHA-256 `0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`).
  - Byte-exact preservation of all **`809/809` BF16 ViT-G/14 vision tensors** (`3,843,691,520 B` / `3.58 GiB`) on disk via `-vb 16`.
  - All 3 calibrated EXL3 DFlash-2 drafters (`4.0bpw-mixed`, `5.0bpw`, `6.0bpw`) live on Hugging Face and verified on the 32-prompt ExLlamaV3 acceptance gate vs `4.0 bpw` target.
  - Data-free vision quantization study (`-vb 6`, `-vb 5`, `-vb 4`, `job-a8a959143d`) across 12 images / 768 scored positions.
  - End-to-end live native Rust `flare run` (Helios runtime) 3-axis benchmarks across 4 GPU classes (`sm_120a` RTX PRO 6000, RTX 5090, RTX PRO 4500 incl. `3.0 bpw --no-vision` 16 GB fit gate, and `sm_121a` DGX Spark GB10).

---

## 2. Verified EXL3 Held-Out Fidelity vs BF16 Oracle

Protocol: teacher-forced top-64+tail KL (`batch=1`) against unquantized `meta-models/Muse-Glimmer-1.5-30B` BF16 logits (`116` held-out rows, `130,956` scored positions across `8` domains, `eval_sha256: 0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`).

### Pooled Summary (All 5 Live Rungs, `130,956` Positions)

| Rung | Hugging Face Repo & Commit | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Match | Ref PPL | Cand PPL | PPL Delta | Peak Reserved | Vision BF16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`6.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-6.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-6.0bpw) (`d76a6c89461b`) | **`0.00412`** | `0.00018` | `0.00514` | `0.04417` | **`98.54%`** | `8.4005` | `8.4079` | `+0.09%` | `24.26 GiB` | `809/809` exact |
| **`5.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-5.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-5.0bpw) (`a2dae4b83b2f`) | **`0.01395`** | `0.00088` | `0.02684` | `0.21913` | **`96.80%`** | `8.4005` | `8.3880` | **`-0.15%`** | `21.23 GiB` | `809/809` exact |
| **`4.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-4.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw) (`021284514156`) | **`0.02650`** | `0.00235` | `0.06726` | `0.45925` | **`95.39%`** | `8.4005` | `8.4055` | **`+0.06%`** | `18.46 GiB` | `809/809` exact |
| **`3.5 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-3.5bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.5bpw) (`5386e440923c`) | `0.04128` | `0.00439` | `0.12675` | `0.73932` | `93.79%` | `8.4005` | `8.4763` | `+0.90%` | `16.88 GiB` | `809/809` exact |
| **`3.0 bpw`** | [`Muse-Glimmer-1.5-30B-EXL3-3.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-3.0bpw) (`1b5f2e4dc539`) | `0.06623` | `0.00862` | `0.22016` | `1.20834` | `92.19%` | `8.4005` | `8.5865` | `+2.21%` | `15.41 GiB` | `809/809` exact |

*Additional check: `6.0 bpw` recorded `3/3` exact greedy smoke match vs BF16 (`18.65 GiB` VRAM); `3.0 bpw` uses `9.83 GiB` text VRAM (`13.68 GiB` combined with `-vb 6` vision; `13.793 GiB` peak PID VRAM in `--no-vision` 16 GB gate).*

### Per-Domain Breakdown (`4.0 bpw` vs `5.0 bpw`)

| Domain | Rows | Positions | `4.0 bpw` Mean KL | `4.0 bpw` Top-1 | `4.0 bpw` PPL Δ | `5.0 bpw` Mean KL | `5.0 bpw` Top-1 | `5.0 bpw` PPL Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`agentic`** | 16 | 16,368 | `0.06805` | `93.00%` | `+0.62%` | `0.04447` | `94.58%` | `-0.04%` |
| **`chat`** | 16 | 16,368 | `0.02775` | `94.87%` | `-0.34%` | `0.01311` | `96.52%` | `-0.39%` |
| **`code`** | 16 | 16,368 | `0.01714` | `96.49%` | `-1.10%` | `0.00670` | `97.59%` | `-0.86%` |
| **`long_context`** | 16 | 16,368 | `0.02763` | `94.64%` | `+0.56%` | `0.01248` | `96.57%` | `+0.15%` |
| **`long_context_4k`** | 4 | 16,380 | `0.02958` | `95.32%` | `+1.90%` | `0.01543` | `96.72%` | `+1.08%` |
| **`multilingual`** | 16 | 16,368 | `0.01918` | `94.98%` | `+0.26%` | `0.00838` | `96.91%` | `+0.03%` |
| **`stem`** | 16 | 16,368 | `0.00649` | `97.04%` | `-0.86%` | `0.00271` | `97.81%` | `-0.66%` |
| **`structured`** | 16 | 16,368 | `0.01622` | `96.79%` | `-0.52%` | `0.00829` | `97.67%` | `-0.49%` |
| **All (Pooled)** | **116** | **130,956** | **`0.02650`** | **`95.39%`** | **`+0.06%`** | **`0.01395`** | **`96.80%`** | **`-0.15%`** |

**Honest domain caveat:** `agentic` (`0.06805` KL at `4.0 bpw`, `0.04447` at `5.0 bpw`) and `long_context_4k` (`+1.90%` / `+1.08%` PPL delta) show the highest quantization sensitivity across the 8 domains; STEM (`0.00649` / `0.00271` KL) and code (`0.01714` / `0.00670` KL) retain the tightest parity.

---

## 3. Calibrated EXL3 DFlash-2 Drafters (32-Prompt ExLlamaV3 Acceptance Gate)

Baseline target: `aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`32` prompts, `max_new_tokens=256`, `7,481` new tokens; plain decode `84.81 tok/s`).

| Drafter Rung | Hugging Face Repo & Commit | Disk Size | Gate `tok/s` (Speedup vs Plain) | `tau` (Delta vs BF16 `2.8124`) | Acc % | Greedy Parity vs Plain |
|---|---|---:|---:|---:|---:|---:|
| **`BF16` Master** | `meta-models/Muse-Glimmer-1.5-30B-assistant` (`f8417c127ef8`) | `5.1636 GiB` | `119.93` (`1.414x`) | `2.8124` (`0.0000`) | `12.08%` | `26/32` (`81.25%`) |
| **`4.0bpw-mixed`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-4.0bpw-mixed) (`8412b274ab5d`) | **`1.5903 GiB`** (`1.7076 GB`) | **`139.21`** (**`1.641x`**) | **`2.8326`** (`+0.0202`) | **`12.22%`** | `26/32` (`81.25%`) |
| **`5.0bpw`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-5.0bpw) (`a7da707305d9`) | `1.8918 GiB` (`2.0313 GB`) | `138.18` (`1.629x`) | `2.8209` (`+0.0085`) | `12.14%` | `26/32` (`81.25%`) |
| **`6.0bpw`** | [`Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw`](https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-assistant-EXL3-6.0bpw) (`69084cda25ea`) | `2.1893 GiB` (`2.3508 GB`) | `134.02` (`1.580x`) | `2.8113` (`-0.0011`) | `12.08%` | `26/32` (`81.25%`) |

All 3 calibrated EXL3 drafters match the BF16 master drafter on the exact same `26/32` prompts (`5` length-matched token diffs plus `1` EOS/length match in summary counts) and beat BF16 master wall throughput in ExLlamaV3 due to `2.4x` to `3.2x` smaller drafter weights.

> **ExLlamaV3 serving note (`exllamav3/architecture/dflash2.py:_resolve_target`):** `DFlash2Model._resolve_target` only sets `embed_modules=2` inside the looped-target branch (`if visits:`). Because `MuseGlimmerTextModel` is non-looped (`visits is None`) yet stores `embed_norm` (`RMSNorm`) at `modules[1]`, attaching `DFlash2Model` in ExLlamaV3 skips `embed_norm` unless `_resolve_target` checks `modules[1]` on non-looped targets and sets `embed_modules=2`.

---

## 4. Vision Quantization Study (`-vb 6 / 5 / 4`, `job-a8a959143d`)

Protocol: data-free EXL3 `mul1` (`out_scales_always`) across `12` images / `768` scored positions vs unquantized BF16 ViT-G/14 reference (`809` vision tensors, `3.5797 GiB` disk / `3.6935 GiB` VRAM).

| Vision Mode | Safetensors Size | VRAM Size | Mean KL | Median KL | p95 KL | Top-1 Match | Combined w/ `3.0 bpw` | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`-vb 16` (BF16 Ref)** | `3.5797 GiB` | `3.6935 GiB` | `0.00000` | `0.00000` | `0.00000` | `100.00%` | `15.83 GiB` | Exact `809/809` tensors (default on 24+ GB) |
| **`-vb 6`** | `1.4315 GiB` (`-2.1482 GiB`) | `1.5051 GiB` (`-2.1884 GiB`) | `0.08916` | `0.00489` | `0.22825` | `93.36%` | **`13.6799 GiB`** | `300` quantized / `509` BF16; cosine mean `0.9872`, SQNR `16.27 dB`, `0/12` greedy 64-tok exact; passes `< 14.5 GiB` (`0.820 GiB` headroom) |
| **`-vb 5`** | `1.2164 GiB` | `1.2551 GiB` | `0.15693` | n/a | `0.44358` | `91.93%` | `13.4648 GiB` | Higher distortion than `-vb 6` |
| **`-vb 4`** | `1.0012 GiB` | `1.0051 GiB` | `0.17558` | n/a | `0.77664` | `89.58%` | `13.2496 GiB` | Qualitative cliff: kitten misidentified as puppy; OCR flips `Fewest` to `Fastest` |

**Recommendation:** Keep BF16 vision (`-vb 16`) on 24+ GB tiers. Use `-vb 6` only when multimodal 16 GB fit is required (`3.0 bpw + -vb 6 = 13.680 GiB`, `0.820 GiB` headroom under `14.5 GiB`). Note that data-free `-vb 6` is not strictly lossless (minor chart/OCR drift).

---

## 5. Exact Hyperflare VRAM & KV Cache Budgets (TP1, Text-Only)

`Muse-Glimmer-1.5-30B` uses `[L, L, L, G] x 13`: **39 local sliding-window layers (`window=2048`)** with `32Q / 2KV` (`head_dim=128`) and **13 global NoPE layers**. Because the 39 SWA layers are strictly bounded per continuation row (`40.00 MiB` FP8 / `80.00 MiB` BF16 at TP1), only the 13 global layers scale with context (`832 KiB` FP8 / `1.62 MiB` BF16 per 128-token page).

| EXL3 Rung | Resident Text Weights (TP1) | On-Disk w/ `-vb 16` Vision | SWA State Row (FP8 / BF16) | Global KV Page 128-tok (FP8 / BF16) | Target Single-GPU Classes |
|---|---:|---:|---:|---:|---|
| **`3.0 bpw`** | `13,151,304,068 B` (`12.25 GiB`) | `15.83 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 16 GB, 24 GB, 32 GB, 96 GB, 121 GB |
| **`3.5 bpw`** | `14,724,036,996 B` (`13.71 GiB`) | `17.29 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 16 GB (tight), 24 GB, 32 GB, 96 GB, 121 GB |
| **`4.0 bpw`** | `16,296,769,924 B` (`15.18 GiB`) | `18.76 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 24 GB, 32 GB (5090 / PRO 4500), 96 GB, 121 GB |
| **`5.0 bpw`** | `19,442,235,780 B` (`18.11 GiB`) | `21.69 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 32 GB (5090 / PRO 4500), 96 GB, 121 GB |
| **`6.0 bpw`** | `22,587,701,636 B` (`21.04 GiB`) | `24.62 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 32 GB (high-precision), 48-96 GB, 121 GB |

*Optional DFlash-2 assistant: BF16 `meta-models/Muse-Glimmer-1.5-30B-assistant` is `5.16 GiB` (`5,544,366,922 B`) on disk; QAT `W4A16_NVFP4` (`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`) is `1.87 GB` on disk; calibrated EXL3 drafters are `1.59-2.19 GiB` on disk. Add `20.00 MiB` FP8 / `40.00 MiB` BF16 draft SWA ring per continuation row.*

---

## 6. Live 4-GPU Hyperflare 3-Axis Benchmarks (`flare run`, FP8 KV)

All numbers below were measured end-to-end on native Rust `flare run` (Helios runtime) with exported native cores and zero `ignition debug-serve` numbers. Multi-domain `c=1` averages lead; code-specific and short-prompt numbers are listed separately for reference. Drafter format (`online_mxfp8` vs QAT `W4A16_NVFP4`) is labeled on every row.

| GPU (`Arch`, SMs, Peak BW) | Rung & Mode (`draft_tokens=15`) | `c=1` Multi-Domain Mean / Med (`tok/s` / `tau` / `ms/r`) | Code-Specific / Short Ref (`tok/s`) | Batched Concurrency (`tok/s`) | Uncached Prefill `2K / 8K / 32K / 64K` (`tok/s`) | Loaded / Notes |
|---|---|---:|---:|---|---|---|
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`kv_pair` live, `job-b5fd89c770`) | **`274.60`** 5-dom mean (`tau=4.549`, **`16.52 ms/r`**) | `489.50` short med (`561.37` pk) | `c=8`: `579.61` · `c=16`: **`961.52`** · `c=32`: `915.91` | `4,981.8` / `4,928.5` / `4,618.1` / n/a | `18.98 GiB` loaded, `75.38 GiB` KV; live KL `n=128`: `0.01968` (`96.88%` top-1) |
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** (`kv_pair` live, `job-b5fd89c770`) | `245.17` 5-dom mean (`tau=4.190`, `17.05 ms/r`) | `582.85` short med (`663.81` pk) | `c=8`: `795.68` · `c=16`: `835.79` · `c=32`: `869.36` | **`5,068.6`** / `4,926.7` / `4,666.0` / n/a | `20.64 GiB` loaded, `73.72 GiB` KV (`11.58M` tok) |
| **RTX PRO 6000 96 GB** (`sm_120a`, 188 SMs, 1,792 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, S2 Opt, `job-ea347979c8`) | `75.41` 5-dom mean (`13.26 ms/tok`) | `71.57` short | `c=8`: `445.37` · `c=16`: `681.87` · `c=32`: `794.30` · **`c=64`: `1,127.32`** | `4,923.6` / `4,825.8` / `4,538.8` / **`4,255.2`** | `16.24 GiB` loaded, `78.14 GiB` KV; `3.0/5.0/6.0 bpw` smoke: `77.69 / 61.57 / 55.78 tok/s` |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** (`job-498068c680`) | **`211.88`** 4-prompt mean (`18.01 ms/r`) | `259.65` code (`tau=4.72`) / `164.11` prose (`tau=2.91`) | `c=8`: **`650.94`** (`tau=10.77`) | `3,380` / `3,303` / `3,118` / n/a | Verified `job-498068c680`; 3/3 smoke exact vs Plain; **no KL parity run on Site B** |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`job-498068c680`) | `180.95` 4-prompt mean (`17.38 ms/r`) | `208.25` code (`tau=3.67`) / `153.65` prose (`tau=2.62`) | `c=8`: `602.01` (`tau=9.31`) | `3,351` / `3,266` / `3,099` / n/a | Repeated fixed-256: `727.70` NVFP4 / `753.62` MXFP8 (distinct from diverse chat) |
| **RTX 5090 32 GB** (`sm_120a`, 170 SMs, 1,792 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, `job-498068c680`) | `74.42` 4-prompt mean (`13.63 ms/tok`) | `74.47` code / `74.37` prose | `c=8`: `384.71` · `c=16`: `558.10` · **`c=32`: `691.58`** | `3,360` / `3,276` / `3,096` / n/a | `32,065 MiB` auto-sized KV pool; 0 OOM |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, 16 GB self-export, `kv=16K / 32K`) | **`196.02` / `192.14`** 5-dom mean (`tau=6.09`, **`26.05-28.58 ms/r`** steady) | `301.6` / `295.3` `quicksort` | `c=4`: **`399.33`** (`16K`) / `341.01` (`32K`) | `1,932.9` / **`1,971.5`** (`16K`) · `1,891.8` / `1,930.9` (`32K`) | **`15.553 GiB`** export peak; **`14.928 GiB`** (`16K`) / **`15.029 GiB`** (`32K`) serve (0 MiB drift); `n=256` KL `0.04554` / `0.04933` (`86.72%` / `87.50%` top-1); `k3_stage1` (`8.55 us`) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.5 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, `kv=32K`) | `157.11` 5-dom mean (`tau=5.33`, `28.53-28.77 ms/r` steady) | `279.7` `quicksort` | `c=4`: `321.08` · `c=8`: **`381.72`** | `1,725.4` / `1,904.8` / n/a / n/a | **`18.029 GiB`** export peak; **`16.932 GiB`** serve (0 MiB drift); `n=256` KL `0.04622` (`88.67%` top-1); `k3p5_stage1` (`8.56 us`) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`5e290d3c`, `kv=32K`) | `168.27` 5-dom mean (`tau=5.21`, `27.98-29.12 ms/r` steady) | `299.9` `quicksort` | `c=4`: `343.79` · `c=8`: **`397.47`** · `c=16`: `386.62` | `1,724.7` / `1,904.8` / n/a / n/a | **`20.482 GiB`** export peak; **`19.162 GiB`** serve (0 MiB drift); `n=256` KL **`0.01663`** (`89.06%` top-1); `k4_stage1` (`6.82 us`) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.0 bpw` Plain `--no-vision`** (16 GB opt-out gate) | `50.93` stream (`19.63 ms` ITL) | n/a (plain) | `c=4`: **`169.95`** | `1,998.5` / **`2,042.9`** / `1,997.9` / n/a | **`13.793 GiB` peak PID VRAM (PASS `< 14.5 GiB`)**, `n=256` med KL `0.00383` (`87.11%` top-1) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`3.5 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`job-83770d8bfb`) | `153.06` 5-dom mean (`tau=5.85`, `35.75 ms/r`) | `255.4` code (`tau=13.14`) | `c=8`: `325.06` (`tau=6.05`) | `1,471.6` / `1,915.5` / `1,851.5` / n/a | `16.86 GiB` loaded (native fractional `mul1`), med KL `0.00270` (`88.67%` top-1) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`d=15`, locked 5-dom) | **`156.82`** mean / `171.51` med (`3.24x`, `tau=4.31`, **`27.36 ms/r`**) | `336.03` short med | `c=8`: `335.15` · `c=16`: **`437.16`** | `2,048.8` / `1,931.8` / `1,914.2` / n/a | `18.41 GiB` loaded (`10.75 GiB` budget, `1,581,056` KV tok, `609/609` prefix hits); same locked 5-dom suite as PRO 6000 (`274.60` / `16.52 ms/r`) |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, locked 5-dom) | `48.46` mean (`48.53` med, `20.64 ms/r`) | `48.07` short med | `c=8`: `253.96` · `c=16`: `374.58` | `2,055.6` / `1,997.8` / `1,891.4` / n/a | `16.22 GiB` loaded (`12.57 GiB` budget, `1,925,120` KV tok, `609/609` prefix hits); `n=128` med KL `0.00218`, `top1=98.44%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` + DFlash-2 `online_mxfp8`** (`job-2769e6a5df`) | `141.35` 5-dom mean (`tau=5.48`, `36.32 ms/r`) | `244.4` code (`tau=12.25`) | `c=8`: `359.25` (`tau=7.19`) | n/a / `1,957.7` / n/a / n/a | `19.98 GiB` loaded (`11.0 GiB` KV), prior suite |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`4.0 bpw` Plain** (`--no-mtp`, `c=32`, `job-48eb25f710`, prior suite) | `44.13` stream (`45.24` decode-only) | n/a (plain) | `c=8`: `286.87` · `c=16`: `288.53` · **`c=32`: `490.60`** | `1,896.4` / `1,962.5` / `1,911.9` / n/a | `16.2 GiB` loaded, med KL `0.00181`, `top1=89.84%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`5.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`job-afaa58fc2d`) | `136.61` 5-dom mean (`tau=6.17`, `40.81 ms/r`) | `249.4` code (`tau=15.50`) | `c=8`: `317.03` (`tau=6.34`) | `1,351.6` / `1,756.9` / `1,713.2` / n/a | `21.26 GiB` loaded, med KL `0.00095`, `top1=89.06%` |
| **RTX PRO 4500 32 GB** (`sm_120a`, 82 SMs, 896 GB/s) | **`6.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`** (`job-615071adc8`) | `129.78` 5-dom mean (`tau=5.66`, `41.55 ms/r`) | `250.2` code (`tau=12.70`) | `c=8`: `316.12` (`tau=6.47`) | `1,328.9` / `1,728.4` / `1,686.8` / n/a | `24.19 GiB` loaded, med KL `0.00085`, `top1=89.84%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`3.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | **`54.43`** mean / `50.31` med (`66.77 ms/r`) · Plain `19.43` | `92.04` `spec_chat` max | `c=8`: Plain `131.08 / 143.10` · DF2 **`138.13 agg / 166.26 sum`** | `1,205.3` / `1,164.8` (DF2) · `1,234.1` / `1,179.6` (Plain) | `14.3 GiB` loaded (DF2); med KL `0.00347`, `top1=87.11%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`4.0 bpw` QAT `W4A16_NVFP4` (9-bridge / 10-bridge)** (`66c916c9`) | **`50.50` mean / `57.08` med** (`78.02 ms/r`, 9-bridge) · `45.50 / 47.36` (`77.85 ms/r`, 10-bridge) | `64.71` / `59.07` `spec_chat` max | `c=8`: `123.25 / 150.30` · Plain `c=32`: **`344.44 agg / 382.99 sum`** | `1,085.6` / `1,039.2` / `1,007.6` (Plain) | Plain `16.01`; `17.2 GiB` loaded (DF2); med KL `0.00169`, `top1=89.45%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`4.0 bpw` Full 52-Layer Fused** (`0aeccef7`) | DF2: `47.54` chat code / `49.75` prose / `43.18` conv · Plain `15.94` | `99.88` `code_short` (`tau=7.05`), `91.18` `code_long4k` | Plain `c=32`: `303.26` · DF2 `c=32`: `293.35` (`c=8`: `145.11`) | **`1,103.2`** / **`1,088.3`** / **`1,041.1`** / n/a | `n=128` KL `0.02486` (`98.44%` top-1) matched Plain vs DF2 |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`5.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | `44.56` mean / `46.47` med (`90.37 ms/r`) · Plain `13.19` | `66.24` `spec_chat` max | `c=8`: Plain `91.12 / 98.65` · DF2 `108.13 / 138.21` | `937.3` / `935.7` (DF2) · `945.4` / `940.4` (Plain) | `20.1 GiB` loaded (DF2); med KL **`0.00076`**, `top1=90.23%` |
| **DGX Spark GB10 121 GiB** (`sm_121a`, 48 SMs, 273 GB/s) | **`6.0 bpw` Plain / QAT `W4A16_NVFP4`** (`66c916c9`) | `36.43` mean / `38.31` med (`102.26 ms/r`) · Plain `11.33` | `48.34` `spec_chat` max | `c=8`: Plain `78.85 / 85.08` · DF2 `94.03 / 117.35` | `829.6` / `830.8` (DF2) · `838.7` / `828.0` (Plain) | `23.1 GiB` loaded (DF2); med KL **`0.00068`**, `top1=89.45%` |

## 6b. Verified Zero-Copy (`e9ca40c4`) & Unified (`d94002e8`) Receipts and Complete `k3..k6` Ladder (RTX PRO 4500 & RTX PRO 6000 Blackwell)

### Zero-Copy EXL3 Two-Stage Draft LM Head (`e9ca40c4`, RTX PRO 4500 Blackwell, `kv=32768`)

| Tier & Mode | Export Peak PID VRAM | Serve Peak PID VRAM (`0 MiB` drift) | Steady `ms/round` (ABBA) | `c=1` Pooled / Domain-Mean (`tok/s`) | Concurrency (`c=4` / `c=8`) | 256-Pos KL vs BF16 Ref | In-Graph `nsys` / Notes |
|---|---:|---:|---:|---:|---:|---:|---|
| **`3.0 bpw` + Zero-Copy `--two-stage-lm-head` (16 GB opt-in)** | **`15.775 GiB`** warm (`16,154 MiB`, `< 15.8 GiB`) | **`15.084 GiB`** (`16K`) / **`15.186 GiB`** (`32K`, `+160 MiB`) | `25.07 -> 24.20 ms` (**`-3.47%`** vs OFF) | `149.47 -> 156.01` (**`+4.38%`**) / `200.52 -> 207.70` (**`+3.58%`**) | `c=4`: `341.33` (`32K`), `353.00` (`16K`) | `mean=0.04933`, `med=0.00371`, `top1=87.50%`, `dPPL=+2.913%` | `3/3` smoke PASS; `0 MiB` drift; exact KL parity |
| **`4.0 bpw` + Zero-Copy `--two-stage-lm-head` (workstation)** | **`20.705 GiB`** (`21,202 MiB`, `-2,564 MiB`) | **`19.316 GiB`** (`19,780 MiB`, **`-2,568 MiB`**, `+158 MiB`) | `26.12 -> 26.33 ms` (`A1=25.93` cold boost; warm `B1=26.27` vs `A2=26.32`) | `152.93 -> 148.43` / `199.73 -> 191.82` (stochastic `tau`) | `c=4`: **`+4.30%`** (`357.50`); `c=8`: `18.54 ms/r` (**`-2.06%`**) | `mean=0.01663`, `med=0.00181`, `top1=89.06%`, `dPPL=+0.351%` | `14/14` assert-active; `26.256 ms/r`; Stage-1 `233.84 us` (`1.36x`); `0` BF16/Triton calls; draft head `0.494 ms/r` |

### Prior Unified Dual-Tier Verification on RTX PRO 4500 Blackwell (`d94002e8`, Paired 25-Trajectory ABBA vs `5e290d3c`, `kv=32768`)

| Tier & Mode | Export Peak PID VRAM | Serve Peak PID VRAM (`0 MiB` drift) | Steady `ms/round` (ABBA) | `c=1` Pooled / Domain-Mean (`tok/s`) | Concurrency (`c=4` / `c=8`) | 256-Pos KL vs BF16 Ref | In-Graph `nsys` Verification |
|---|---:|---:|---:|---:|---:|---:|---|
| **`3.0 bpw` Unified (16 GB default, `--two-stage-lm-head` OFF)** | **`15.793 GiB`** (`16,172 MiB`) | **`14.928 GiB`** (`16K`) / **`15.029 GiB`** (`32K`) | `25.49 -> 25.11 ms` (**`-1.49%`**) | `145.70 -> 149.25` (**`+2.43%`**) / `179.42 -> 200.25` (`+11.61%`) | `c=4`: `323.54 -> 335.31` (**`+3.64%`**) | `mean=0.04933`, `med=0.00371`, `top1=87.50%`, `dPPL=+2.913%` | `0 MiB` VRAM delta vs `5e290d3c`; `3/3` smoke PASS |
| **`4.0 bpw` Unified + `--two-stage-lm-head` (24-32 GB `TP=1`)** | **`23.209 GiB`** (`23,766 MiB`) | **`21.824 GiB`** (`22,348 MiB`, `+2,726 MiB`) | `27.35 -> 26.27 ms` (**`-3.97%`** wall / **`-3.99%`** GPU) | `137.54 -> 151.93` (**`+10.46%`**) / `168.66 -> 198.36` (**`+17.61%`**) | `c=4`: `+4.17%` (`336.91`); `c=8`: **`+5.78%`** (`383.49`) | `mean=0.01663`, `med=0.00181`, `top1=89.06%`, `dPPL=+0.351%` (`0.00000` drift) | `10/10` kernels active; `27.351 -> 26.233 ms/r` (**`-4.09%`**); draft head `1.400 -> 0.463 ms` (**`3.02x`**) |

### RTX PRO 6000 Blackwell `c=1..64` EXL3 Kernel ABBA (`e55a84a0`, EXL3 Kernels Only; `--two-stage-lm-head` Not Run on PRO 6000)

Paired `A1 -> B1 -> B2 -> A2` ABBA on RTX PRO 6000 Blackwell (`sm_120a`, 188 SMs, 96 GiB, `kv=32768`, `4.0 bpw`):
- **Plain (`--no-mtp`, `19,680 -> 19,678 MiB` / `19.22 GiB` peak PID VRAM):** `c=1` short `79.75 -> 82.50 tok/s` (**`+3.44%`**, `12.54 -> 12.12 ms/step`), `c=1` 5-domain mean `80.68 -> 83.38 tok/s` (**`+3.35%`**), `c=4` `+3.33%` (`+3.61%` steady), `c=8` `+3.30%` (`+3.48%` steady), `c=16` `+4.63%` (`+2.90%` steady), `c=64` `1,152.97 -> 1,167.60 tok/s` (**`+1.27%`**, steady `1,719.52 -> 1,752.53 tok/s`, **`+1.92%`**). (`c=32` had single-leg scheduling jitter in `B2`: `B1=981.44`, `B2=897.55` vs A mean `954.31`.)
- **QAT `W4A16_NVFP4` DFlash-2 (`24,738 -> 24,736 MiB` / `24.16 GiB` peak PID VRAM):** step latency improved at every concurrency (`c=1` short `15.54 -> 15.06 ms/r` `-3.12%`, mean `538.99 -> 570.27 tok/s` `+5.80%`; `c=1` 5-domain `15.26 -> 14.80 ms/r` `-2.98%`; `c=4` `-11.38%` `ms/r` / `+28.33%` agg; `c=8` `-3.05%` `ms/r` / `+13.62%` agg; `c=16` `-0.64%` `ms/r` / `+6.03%` agg / `+9.16%` steady; `c=32` `-4.02%` `ms/r` / `+2.34%` agg / `+2.94%` steady; `c=64` `7.15 -> 7.05 ms/r` `-1.33%`), 8K uncached prefill `4,784.0 -> 4,915.0 tok/s` (`+2.74%`), 256-position KL vs BF16 reference `mean_kl 0.01579 -> 0.01654`, `median_kl 0.00161 -> 0.00164`, `top1 97.27% -> 97.66%`, `dPPL +0.283% -> +0.288%`, `3/3` greedy smoke PASS.
- **Supplementary `kv=131072` probe (`24.77 GiB` peak PID VRAM):** removing KV-page preemption raises steady DFlash-2 throughput to `1,231.47 tok/s` (`c=16`), `1,185.00 tok/s` (`c=32`), and `927.75 tok/s` (`c=64`, `6.44 ms/round`).

### Complete 5-Bitrate DFlash-2 Self-Export Ladder (`k3..k6`, RTX PRO 4500 Blackwell `sm_120a`, `kv=32768`)

All five bitrates were exported with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (100 ms `nvidia-smi` PID VRAM sampling) and served natively via `flare run` with FP8 KV (`--kv-cache-extend off`, 50 ms PID VRAM sampling, `0 MiB` steady-state drift). Full `3.0 / 3.5 / 4.0 bpw` per-domain receipts live in [`receipts/pro4500_3p0_3p5_4p0_df2_selfexport_ladder.md`](receipts/pro4500_3p0_3p5_4p0_df2_selfexport_ladder.md) and [`receipts/pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json`](receipts/pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json).

| Rung (`EXL3 + QAT NVFP4 DFlash-2`) | Export Flags (`chunk / max_c / tok_cap / budget`) | 100 ms Export Peak PID VRAM | 50 ms Serving Peak PID VRAM | 5-Domain `c=1` Mean / Steady `ms/r` | Concurrency (`c=4 / c=8 / c=16`) | Uncached `2K / 8K` Prefill | 256-Pos KL (`med / p95 / mean / top1 / PPL`) | Active SM120 K+V Kernel |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`3.0 bpw`** (`kv=16384`) | `512 / 4 / 64 / 6` | **`15.553 GiB`** (`15,926 MiB`) | **`14.928 GiB`** (`15,286 MiB`) | **`196.02 tok/s`** (`26.05-28.02 ms/r`) | `c=4`: **`399.33`** (`tau=8.05`) | `1,932.9` / **`1,971.5 tok/s`** | `0.00392 / 0.145 / 0.04554 / 86.72% / +2.985%` | `exl3_kv_pair_k3_stage1` (`8.55 us`) |
| **`3.0 bpw`** (`kv=32768`) | `512 / 4 / 64 / 6` | **`15.553 GiB`** (`15,926 MiB`) | **`15.029 GiB`** (`15,390 MiB`) | **`192.14 tok/s`** (`26.56-28.58 ms/r`) | `c=4`: `341.01` (`tau=6.43`) | `1,891.8` / `1,930.9 tok/s` | `0.00371 / 0.11510 / 0.04933 / 87.50% / +2.913%` | `exl3_kv_pair_k3_stage1` (`8.55 us`) |
| **`3.5 bpw`** (`kv=32768`) | `1024 / 8 / 128 / 10` | **`18.029 GiB`** (`18,462 MiB`) | **`16.932 GiB`** (`17,338 MiB`) | `157.11 tok/s` (`28.53-28.77 ms/r`) | `c=4`: `321.08`; `c=8`: **`381.72`** | `1,725.4` / `1,904.8 tok/s` | `0.00270 / 0.07614 / 0.04622 / 88.67% / -3.754%` | `exl3_kv_pair_k3p5_stage1` (`8.56 us`) |
| **`4.0 bpw`** (`kv=32768`) | `1024 / 16 / 128 / 12` | **`20.482 GiB`** (`20,974 MiB`) | **`19.162 GiB`** (`19,622 MiB`) | `168.27 tok/s` (`27.98-29.12 ms/r`) | `c=4`: `343.79`; `c=8`: **`397.47`**; `c=16`: `386.62` | `1,724.7` / `1,904.8 tok/s` | `0.00181 / 0.04185 / 0.01663 / 89.06% / +0.351%` | `exl3_kv_pair_k4_stage1` (`6.82 us`) |
| **`5.0 bpw`** (`kv=32768`) | `1024 / 8 / 128 / 10` | **`22.424 GiB`** (`22,962 MiB`) | **`21.326 GiB`** (`21,838 MiB`) | `143.63 tok/s` (`32.68-33.92 ms/r`) | `c=4`: `275.70`; `c=8`: **`321.82`** | `1,512.7` / `1,658.4 tok/s` | `0.00067 / 0.01758 / 0.02754 / 89.84% / -2.845%` | `exl3_kv_pair_k5_stage1` (`8.43 us`) |
| **`6.0 bpw`** (`kv=32768`) | `512 / 4 / 64 / 6` | **`24.340 GiB`** (`24,924 MiB`) | **`23.818 GiB`** (`24,390 MiB`) | `124.68 tok/s` (`36.85-38.50 ms/r`) | `c=4`: **`286.78`** | `1,581.4` / `1,635.5 tok/s` | `0.00066 / 0.01327 / 0.04164 / 89.45% / -1.164%` | `exl3_kv_pair_k6_stage1` (`8.72 us`) |

**Honest ladder & unrun-checks note:** Across `3.0 -> 6.0 bpw`, `median_kl` (`0.00371 -> 0.00066`) and `p95_kl` (`0.11510 -> 0.01327`) decrease strictly monotonically, while `mean_kl` at `5.0`/`6.0 bpw` reflects a small top-5% outlier tail in `agentic`/`multilingual`/`structured` under FP8 KV (BF16-KV ablation not run). Unrun checks on `e9ca40c4`: live `sm_121a` execution (statically verified `PORTABLE` with `0/0 B` spills only), combined `--two-stage-lm-head` on RTX PRO 6000 Blackwell, multi-GPU `TP > 1` CUDA tests (`--two-stage-lm-head` rejected for `TP > 1`), live BF16 checkpoint core export with `--two-stage-lm-head` (unit-tested on SM120a GPU only), and template patch tests (`tests/preparation/test_template_patches.py`).

---

## 7. Key Benchmark Disclosures

- **Prompt-Suite & `ms/round` Apples-to-Apples Note:** On the exact same locked 5-domain suite, **RTX PRO 4500** (`896 GB/s`) delivers `48.46 tok/s` plain (`20.64 ms/r`) and **`156.82 tok/s` mean / `171.51` med** with DFlash-2 QAT `W4A16_NVFP4` (`tau=4.306`, `27.36 ms/r`, `3.24x`), scaling cleanly against **RTX PRO 6000** (`1,792 GB/s`: `75.41 tok/s` plain, `274.60 tok/s` DF2, `tau=4.549`, `16.52 ms/r`, `3.64x`). Ratios are `0.643x` plain and `0.571x` DF2. Plain `c=1` on RTX PRO 6000 (`75.41 tok/s`, `13.26 ms`) and RTX 5090 (`74.42 tok/s`, `13.63 ms`) match within `1.3%` on their identical `1,792 GB/s` GDDR7 bus.
- **RTX 5090 Site B honesty note:** All verified RTX 5090 numbers above are from **`job-498068c680`**. **KL parity was NOT run on Site B** (the BF16 reference bundle resides on Site A); all 3 greedy smoke prompts (`arith`, `code`, `json`) matched Plain character-for-character (`3/3` exact).
- **Multi-domain means vs short/code-specific numbers:** All headline `c=1` callouts use realistic multi-domain averages/medians: PRO 6000 `274.60 tok/s` (locked 5-domain mean, QAT `W4A16_NVFP4`), RTX 5090 `211.88 tok/s` (`(259.65 + 164.11) / 2` across code and prose prompts, `online_mxfp8`), PRO 4500 `156.82 tok/s` mean / `171.51` med (locked 5-domain suite, QAT `W4A16_NVFP4`), and DGX Spark GB10 `57.08` median / `50.50` mean (9-bridge `66c916c9` QAT `W4A16_NVFP4`; 10-bridge `47.36` med / `45.50` mean). On DGX Spark GB10, `382.99` at `c=32` is sum-decode (`344.44` aggregate wall).
- **Drafter format tradeoffs (`online_mxfp8` vs QAT `W4A16_NVFP4`):**
  - On bandwidth-bound **DGX Spark GB10** (`273 GB/s` LPDDR5X) and 82-SM **RTX PRO 4500** (`896 GB/s`), official QAT `W4A16_NVFP4` (`1.87 GB`) wins decisively across round latency, throughput, and VRAM headroom (`+32.2%` 5-domain mean on PRO 4500; `-5.3 ms/round` and `+13-17%` decode on GB10).
  - On **RTX 5090** (`1,792 GB/s`), `online_mxfp8` adds only `+0.63 ms/round` while boosting `tau` (`4.72` vs `3.67` on code), winning every workload. On **RTX PRO 6000**, QAT `W4A16_NVFP4` leads 5-domain mean (`274.60` vs `245.17`) and `c=16` (`961.52`), while `online_mxfp8` leads `c=8` (`795.68`) and `2K` prefill (`5,068.6`).
- **DFlash-2 logit scaling fix:** Omitted `output_multiplier` and `final_logit_softcapping` fields in `dflash_config` now default to `1.0` and `None` instead of inheriting the target model's `0.196116` multiplier and `20.0` softcap, fixing a `5.10x` logit shrink and unlocking full DFlash-2 acceptance across all four GPUs.
