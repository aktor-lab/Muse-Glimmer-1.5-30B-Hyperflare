# Muse-Glimmer-1.5-30B EXL3 on Hyperflare — Fidelity Receipts, VRAM Budgets & Benchmark Status

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Back to [`README.md`](README.md) · Manual install & launch flags: [`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md) · Raw receipts index: [`receipts/README.md`](receipts/README.md)

---

## 1. Current Status & Honest Disclosure

- **Verified today:**
  - Held-out teacher-forced fidelity (`batch=1`, `116` rows, `130,956` scored positions across `8` domains, eval pack SHA-256 `0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`) for **`4.0 bpw`** and **`5.0 bpw`** EXL3 (`ExLlamaV3 v1.7.4`, `-cb mul1 -hb 6 -vb 16 -eb 16`) vs the unquantized `meta-models/Muse-Glimmer-1.5-30B` BF16 reference.
  - Byte-exact preservation of all **`809/809` BF16 ViT-G/14 vision tensors** (`3,843,691,520 B` / `3.58 GiB`) on disk via `-vb 16`.
  - CPU-only Hyperflare recipe qualification (`aktor-lab/hyperflare-recipes@muse-glimmer-1.5-exl3`, commit `ab26cf30e` atop `d08cedc65`): `219 passed, 1 skipped` covering `Hadamard128Transform` numerical parity, `b12x.gemm.trellis_linear` tuning contracts across `sm_120` & `sm_121`, 128-aligned EXL3 TP sharding, 4-norm centered sandwich math, and `-vb 16` vision checks.
- **In progress (zero unverified speeds reported):**
  - Live Hyperflare (`ignition export` + Helios `flare run`) throughput (`tok/s`), warm TTFT, and CUDA graph capture receipts on `sm_120` (RTX PRO 6000, RTX 5090, RTX PRO 4500, 16 GB Blackwell) and `sm_121` (DGX Spark GB10).
  - Remaining EXL3 ladder rungs (`6.0 bpw`, native half-rate `3.5 bpw`, `3.0 bpw`) and DFlash-2 (`block_size=16`) speculative decoding qualification (`draft_config.py` real-schema alignment + `online_mxfp8=True` / calibrated EXL3 drafter).

---

## 2. Verified EXL3 Held-Out Fidelity vs BF16 Oracle

Protocol: teacher-forced scoring (`batch=1`) against unquantized `meta-models/Muse-Glimmer-1.5-30B` BF16 logits (`116` held-out rows, `130,956` scored positions, `eval_sha256: 0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`).

### Pooled Summary (`130,956` Positions)

| Rung | Codebook / Flags | Mean KL | Median KL | p95 KL | p99 KL | Top-1 Match | Ref PPL | Cand PPL | PPL Delta | Peak Reserved | Vision BF16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`4.0 bpw`** | `mul1`, `-hb 6 -vb 16 -eb 16` | **`0.02650`** | `0.00235` | `0.06726` | `0.45925` | **`95.39%`** | `8.4005` | `8.4055` | **`+0.06%`** | `18.46 GiB` | `809/809` exact |
| **`5.0 bpw`** | `mul1`, `-hb 6 -vb 16 -eb 16` | **`0.01395`** | `0.00088` | `0.02684` | `0.21913` | **`96.80%`** | `8.4005` | `8.3880` | **`-0.15%`** | `21.23 GiB` | `809/809` exact |
| **`6.0 bpw`** | `mul1`, `-hb 6 -vb 16 -eb 16` | *In progress* | — | — | — | — | — | — | — | — | `809/809` target |
| **`3.5 bpw`** | `mul1` half-rate, `-hb 6 -vb 16 -eb 16` | *In progress* | — | — | — | — | — | — | — | — | `809/809` target |
| **`3.0 bpw`** | `mul1`, `-hb 6 -vb 16 -eb 16` | *In progress* | — | — | — | — | — | — | — | — | `809/809` target |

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

## 3. Exact Hyperflare VRAM & KV Cache Budgets (TP1, Text-Only)

`Muse-Glimmer-1.5-30B` uses `[L, L, L, G] × 13`: **39 local sliding-window layers (`window=2048`)** with `32Q / 2KV` (`head_dim=128`) and **13 global NoPE layers**. Because the 39 SWA layers are strictly bounded per continuation row (`40.00 MiB` FP8 / `80.00 MiB` BF16 at TP1), only the 13 global layers scale with context (`832 KiB` FP8 / `1.62 MiB` BF16 per 128-token page).

| EXL3 Rung | Resident Text Weights (TP1) | On-Disk w/ `-vb 16` Vision | SWA State Row (FP8 / BF16) | Global KV Page 128-tok (FP8 / BF16) | Target Single-GPU Classes |
|---|---:|---:|---:|---:|---|
| **`3.0 bpw`** | `13,151,304,068 B` (`12.25 GiB`) | `15.83 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 16 GB, 24 GB, 32 GB, 96 GB, 121 GB |
| **`3.5 bpw`** | `14,724,036,996 B` (`13.71 GiB`) | `17.29 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 16 GB (tight), 24 GB, 32 GB, 96 GB, 121 GB |
| **`4.0 bpw`** | `16,296,769,924 B` (`15.18 GiB`) | `18.76 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 24 GB, 32 GB (5090 / PRO 4500), 96 GB, 121 GB |
| **`5.0 bpw`** | `19,442,235,780 B` (`18.11 GiB`) | `21.69 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 32 GB (5090 / PRO 4500), 96 GB, 121 GB |
| **`6.0 bpw`** | `22,587,701,636 B` (`21.04 GiB`) | `24.62 GiB` | `40.00` / `80.00 MiB` | `832 KiB` / `1.62 MiB` | 32 GB (high-precision), 48–96 GB, 121 GB |

*Optional DFlash-2 assistant (`meta-models/Muse-Glimmer-1.5-30B-assistant`): `5.16 GiB` in BF16 (or `~2.92 GiB` with `online_mxfp8=True` once enabled in `muse_glimmer`), plus `20.00 MiB` FP8 / `40.00 MiB` BF16 draft SWA ring per continuation row.*

---

## 4. Live Hyperflare Throughput Table (Pending Verified Runs)

| Hardware Class | GPU / Arch | EXL3 Rung | Mode | `c=1` Decode (`tok/s`) | Warm 8K TTFT | Clock / Power | Receipt |
|---|---|---|---|---:|---:|---|---|
| **96 GB Workstation** | RTX PRO 6000 (`sm_120`) | `4.0` / `5.0` / `6.0 bpw` | Plain & DFlash-2 | *In progress* | *In progress* | Stock `600 W` planned | Pending |
| **32 GB Flagship** | RTX 5090 (`sm_120`) | `4.0` / `5.0 bpw` | Plain & DFlash-2 | *In progress* | *In progress* | Disclosed on run | Pending |
| **32 GB Workstation** | RTX PRO 4500 (`sm_120`) | `4.0` / `5.0 bpw` | Plain & DFlash-2 | *In progress* | *In progress* | Stock `200 W` planned | Pending |
| **16 GB Consumer** | RTX 5060 Ti / 5070 Ti / 5080 (`sm_120`) | `3.0` / `3.5 bpw` | Plain | *In progress* | *In progress* | Stock planned | Pending |
| **Unified Arm64** | DGX Spark GB10 121 GiB (`sm_121`) | `4.0` / `5.0` / `6.0 bpw` | Plain & DFlash-2 | *In progress* | *In progress* | Disclosed on run | Pending |
