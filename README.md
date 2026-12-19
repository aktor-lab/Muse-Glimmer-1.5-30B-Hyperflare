<div align="center">
  <img src="assets/preview-banner.png" alt="Muse-Glimmer-1.5-30B EXL3 on Hyperflare — Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai)" width="100%" />

  <br /><br />

  <a href="https://aktorlab.com"><img src="https://img.shields.io/badge/aktorlab.com-0A0A0C?style=for-the-badge" alt="aktorlab.com" /></a>
  <a href="https://huggingface.co/aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw"><img src="https://img.shields.io/badge/Hugging_Face-EXL3_Ladder-FF4D00?style=for-the-badge&logo=huggingface&logoColor=white" alt="Hugging Face EXL3 Ladder" /></a>
  <a href="https://x.com/AktorLab"><img src="https://img.shields.io/badge/@AktorLab-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@AktorLab" /></a>
  <a href="https://x.com/lasse_ai"><img src="https://img.shields.io/badge/@lasse__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@lasse_ai" /></a>
  <a href="https://x.com/niklaslenz_ai"><img src="https://img.shields.io/badge/@niklaslenz__ai-F4F4F6?style=for-the-badge&logo=x&logoColor=0A0A0C" alt="@niklaslenz_ai" /></a>
  <a href="https://github.com/aktor-lab/aktor-verify"><img src="https://img.shields.io/badge/aktor--verify-Receipts-0A0A0C?style=for-the-badge" alt="aktor-verify" /></a>
</div>

# Muse-Glimmer-1.5-30B EXL3 on Hyperflare

Run Meta Superintelligence Labs' **[`meta-models/Muse-Glimmer-1.5-30B`](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)** (29.78B dense hybrid SWA-2048/Global NoPE multimodal transformer, 1M max context, DFlash-2 speculative decoding) locally on **NVIDIA Blackwell (`sm_120` / `sm_121`)** using **[NVIDIA Hyperflare](https://github.com/NVIDIA/hyperflare-inference)** and our pinned **[`aktor-lab/hyperflare-recipes`](https://github.com/aktor-lab/hyperflare-recipes)** dense EXL3 recipe.

All EXL3 rungs (`-cb mul1 -hb 6 -eb 16 -vb 16`) execute zero-copy through native `b12x.gemm.trellis_linear` Blackwell kernels with zero runtime `exllamav3_ext` dependency, preserving all **`809/809` BF16 ViT-G/14 vision tensors** untouched on disk while keeping text-only VRAM between `12.25` and `21.04 GiB`.

> [!IMPORTANT]
> **Hardware & Prerequisites:** Requires **NVIDIA Blackwell (`sm_120` / `sm_121`)**, **CUDA 13.0+**, **Python 3.12 (`uv`)**, **Rust toolchain** (for the Helios `flare` CLI), and **`>= 25 GB` free disk** per EXL3 checkpoint (`>= 32 GB` recommended with DFlash-2 assistant). Pre-Blackwell GPUs are unsupported.

---

## Quick Start

### Option 1 — 3-Step Manual Install & Run

```bash
# 1. Clone pinned recipe branch and install ignition + Helios flare CLI
git clone --branch muse-glimmer-1.5-exl3 https://github.com/aktor-lab/hyperflare-recipes.git && cd hyperflare-recipes && uv sync

# 2. Download verified EXL3 checkpoint (4.0 bpw or 5.0 bpw; weights upload in progress)
hf download aktor-lab/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --local-dir ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw

# 3. Export native Helios core and start the local OpenAI-compatible server (port 8000)
uv run ignition export ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --gpus 0 --no-mtp --kv-cache-dtype fp8 --max-concurrency 8 --context 262144
flare run ./weights/Muse-Glimmer-1.5-30B-EXL3-4.0bpw --gpus 0 --port 8000
```

### Option 2 — Install with Your Coding Agent (Copy-Paste Prompt)

Paste this into **Claude Code, Codex, Cursor, Antigravity, or OpenCode**:

```text
Set up and run Muse-Glimmer-1.5-30B EXL3 on Hyperflare locally using https://github.com/aktor-lab/Muse-Glimmer-1.5-30B-Hyperflare.
Follow AGENTS.md and ENGINE_PIN.json strictly: check GPU compute_cap (>=12.0), CUDA (>=13.0), Python 3.12, and free disk (>=25 GB) first;
never modify drivers/CUDA or run sudo without asking; clone aktor-lab/hyperflare-recipes@muse-glimmer-1.5-exl3 and verify commit ab26cf30e;
export and serve the chosen EXL3 checkpoint via ignition export + flare run; smoke test /v1/models and /v1/chat/completions;
then run aktor-verify against the live server and report the receipt.png path and verified numbers.
```

*(Need step-by-step Rust `flare` CLI build commands, BF16 KV exact checks, TP2/TP4 sharding, or DFlash-2 flags? See **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)**.)*

---

## Hardware / Quant Tiers & Verified Receipts

EXL3 held-out fidelity is measured teacher-forced (`batch=1`) against the unquantized `meta-models/Muse-Glimmer-1.5-30B` BF16 oracle across **`116` held-out rows / `130,956` scored positions** (`8` domains). Live Hyperflare `sm_120`/`sm_121` `tok/s` speed runs are in progress and will populate this table upon verified completion.

| EXL3 Rung | Target GPUs (`sm_120` / `sm_121`) | Text VRAM / On-Disk | Held-Out KL vs BF16 | Top-1 / PPL Delta | Hyperflare `tok/s` & Status |
|---|---|---|---|---|---|
| **`4.0 bpw`** | RTX 5090, PRO 4500/6000, DGX Spark (24–121 GB) | `15.18` / `18.76 GiB` | **`0.0265`** (med `0.0024`) | **`95.39%`** / `+0.06%` | Fidelity verified · live `tok/s` **in progress** ([`BENCHMARKS.md`](BENCHMARKS.md)) |
| **`5.0 bpw`** | RTX 5090, PRO 4500/6000, DGX Spark (32–121 GB) | `18.11` / `21.69 GiB` | **`0.0139`** (med `0.0009`) | **`96.80%`** / `-0.15%` | Fidelity verified · live `tok/s` **in progress** ([`BENCHMARKS.md`](BENCHMARKS.md)) |
| **`6.0 bpw`** | PRO 6000 96 GB, RTX 5090 32 GB, DGX Spark 121 GB | `18.65 GiB` VRAM / `24.62 GiB` disk | **`0.0041`** | **`98.54%`** | Fidelity verified · live `tok/s` **in progress** |
| **`3.5 bpw`** | 16-24 GB Consumer / Workstation (`mul1` half-rate) | `13.71` / `17.29 GiB` | *In progress* | *In progress* | Quant & live `tok/s` **in progress** |
| **`3.0 bpw`** | RTX 5060 Ti / 5070 Ti / 5080 16 GB, 24 GB+ | `9.83 GiB` VRAM / `15.83 GiB` disk | **`0.0662`** | **`92.19%`** | Fidelity verified · live `tok/s` **in progress** |

### What Matters at a Glance
- **Verified EXL3 fidelity (vs BF16 oracle):** `6.0 bpw` hits `0.0041` KL (`98.54%` top-1, `18.65 GiB` VRAM); `5.0 bpw` hits `0.0139` KL (`96.80%` top-1, `8.3880` vs `8.4005` PPL, `-0.15%`); `4.0 bpw` hits `0.0265` KL (`95.39%` top-1, `8.4055` vs `8.4005` PPL, `+0.06%`); `3.0 bpw` hits `0.0662` KL (`92.19%` top-1, `9.83 GiB` VRAM).
- **Exact BF16 vision preservation (`-vb 16`):** All `809/809` ViT-G/14 vision tensors (`3.58 GiB`) stay byte-identical to BF16 on disk; Hyperflare text export validates `-vb 16` preservation and excludes vision bytes from text VRAM (`40 MiB` FP8 SWA-2048 state row, `832 KiB` FP8 global KV page at TP1).
- **Honest status - zero unverified speeds:** Live Hyperflare `sm_120` (RTX PRO 6000, RTX 5090, RTX PRO 4500) and `sm_121` (DGX Spark GB10) `tok/s` receipts, DFlash-2 acceleration (`block_size=16`), and the `3.5` bpw rung are **in progress** - zero fabricated or extrapolated throughput numbers are listed.
- **Full tables & methodology:** Per-domain KL breakdowns (`agentic`, `chat`, `code`, `long_context`, `long_context_4k`, `multilingual`, `stem`, `structured`), VRAM budgets, and DFlash-2 notes live in **[`BENCHMARKS.md`](BENCHMARKS.md)**.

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
- **Upstream weights & tooling:** Base model `meta-models/Muse-Glimmer-1.5-30B` and DFlash-2 assistant `meta-models/Muse-Glimmer-1.5-30B-assistant` are Apache-2.0 (Meta Superintelligence Labs / Inco AI); quantization uses `ExLlamaV3` (`v1.7.4`) and runtime serving uses `NVIDIA/hyperflare-inference` — see **[`NOTICE`](NOTICE)**.
- **Equal co-authors:** Built by equal collaborators **Lasse ([@lasse_ai](https://x.com/lasse_ai))** and **Niklas Lenz ([@niklaslenz_ai](https://x.com/niklaslenz_ai))** ([Aktor Lab](https://github.com/aktor-lab) · [aktorlab.com](https://aktorlab.com)).

---

## For Coding Agents & Automation

- **Machine-readable pins & contracts:** **[`ENGINE_PIN.json`](ENGINE_PIN.json)** (engine/recipe commits, verified `3.0`/`4.0`/`5.0`/`6.0` bpw fidelity receipts, banner data) · **[`aktor.json`](aktor.json)** (`aktor-verify` manifest) · **[`AGENTS.md`](AGENTS.md)** (agent checklist).

| Hardware Class | Recipe Repo & Branch | Pinned Commit | CUDA Arch |
|---|---|---|---|
| **RTX PRO 6000 / 5090 / PRO 4500 / 16 GB** | `aktor-lab/hyperflare-recipes` (`muse-glimmer-1.5-exl3`) | `ab26cf30e` (base `d08cedc65`) | `sm_120` |
| **DGX Spark GB10 121 GiB (Arm64)** | `aktor-lab/hyperflare-recipes` (`muse-glimmer-1.5-exl3`) | `ab26cf30e` (base `d08cedc65`) | `sm_121` |
| **Helios Runtime (`flare` CLI)** | `NVIDIA/hyperflare-inference` (`main`) | `fa06ae29d` | `sm_120` / `sm_121` |

- **Preflight & benchmark hygiene:** Verify `compute_cap >= 12.0`, `nvcc >= 13.0`, Python 3.12, and `>= 25 GB` free disk before exporting; run warm-server benchmarks at stock clocks (disclose any power/clock cap), use `--kv-cache-dtype bf16` for exact KV parity checks, and never edit `receipt.json`.
- **Verification exit codes (`aktor-verify`):** `0` = pass (report `receipt.png`), `2` = sanity fail, `3` = below expected range, `1` = tool error.
- **Deep references:** **[`BENCHMARKS.md`](BENCHMARKS.md)** · **[`docs/MANUAL_INSTALL.md`](docs/MANUAL_INSTALL.md)** · **[`receipts/`](receipts/)**.
