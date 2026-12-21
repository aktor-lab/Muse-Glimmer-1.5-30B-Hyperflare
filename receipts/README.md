# Receipts Index (`receipts/`)

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Sanitized verification receipts and benchmark reports for `Muse-Glimmer-1.5-30B` EXL3 on NVIDIA Hyperflare (`sm_120` / `sm_121`). Local paths, hostnames, and internal worktree names are never committed here; all published numbers match their raw measurement logs verbatim and mirror [`ENGINE_PIN.json`](../ENGINE_PIN.json) and [`BENCHMARKS.md`](../BENCHMARKS.md).

## 1. Verified 5-Rung EXL3 Fidelity Receipts (vs BF16 Oracle)

Protocol: teacher-forced top-64+tail KL (`batch=1`, `116` held-out rows, `130,956` scored positions across `8` domains, `eval_sha256: 0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`, `ExLlamaV3 v1.7.4`, `-cb mul1 -hb 6 -vb 16 -eb 16`). All 5 rungs preserve **`809/809` BF16 ViT-G/14 vision tensors exact**.

- **`6.0 bpw`** (`d76a6c89461b`, `21.04 GiB` text / `24.62 GiB` disk): Mean KL **`0.00412`** (median `0.00018`, p95 `0.00514`, p99 `0.04417`), Top-1 **`98.54%`**, PPL `8.4079` vs `8.4005` (`+0.09%`), peak reserved `24.26 GiB`, `3/3` greedy smoke exact vs BF16.
- **`5.0 bpw`** (`a2dae4b83b2f`, `18.11 GiB` text / `21.69 GiB` disk): Mean KL **`0.01395`** (median `0.00088`, p95 `0.02684`, p99 `0.21913`), Top-1 **`96.80%`**, PPL `8.3880` vs `8.4005` (`-0.15%`), peak reserved `21.23 GiB`.
- **`4.0 bpw`** (`021284514156`, `15.18 GiB` text / `18.76 GiB` disk): Mean KL **`0.02650`** (median `0.00235`, p95 `0.06726`, p99 `0.45925`), Top-1 **`95.39%`**, PPL `8.4055` vs `8.4005` (`+0.06%`), peak reserved `18.46 GiB`.
- **`3.5 bpw`** (`5386e440923c`, `13.71 GiB` text / `17.29 GiB` disk): Mean KL `0.04128` (median `0.00439`, p95 `0.12675`, p99 `0.73932`), Top-1 `93.79%`, PPL `8.4763` vs `8.4005` (`+0.90%`), peak reserved `16.88 GiB`.
- **`3.0 bpw`** (`1b5f2e4dc539`, `12.25 GiB` text / `15.83 GiB` disk): Mean KL `0.06623` (median `0.00862`, p95 `0.22016`, p99 `1.20834`), Top-1 `92.19%`, PPL `8.5865` vs `8.4005` (`+2.21%`), peak reserved `15.41 GiB`.

## 2. Calibrated EXL3 DFlash-2 Drafter Receipts (32-Prompt ExLlamaV3 Gate)

Target: `Muse-Glimmer-1.5-30B-EXL3-4.0bpw` (`32` prompts, `max_new_tokens=256`, `7,481` new tokens; plain `84.81 tok/s`; BF16 master `f8417c127ef8` `5.1636 GiB`: `119.93 tok/s`, `1.414x`, `tau=2.8124`, `12.08%` acc, `26/32` greedy parity).

- **`4.0bpw-mixed`** (`8412b274ab5d`, `1.5903 GiB`): **`139.21 tok/s`** (**`1.641x`**), **`tau=2.8326`** (`+0.0202` vs BF16), `12.22%` acc, `26/32` greedy parity.
- **`5.0bpw`** (`a7da707305d9`, `1.8918 GiB`): `138.18 tok/s` (`1.629x`), `tau=2.8209` (`+0.0085` vs BF16), `12.14%` acc, `26/32` greedy parity.
- **`6.0bpw`** (`69084cda25ea`, `2.1893 GiB`): `134.02 tok/s` (`1.580x`), `tau=2.8113` (`-0.0011` vs BF16), `12.08%` acc, `26/32` greedy parity.

## 3. Vision Quantization Study (`-vb 6 / 5 / 4`, `job-a8a959143d`)

Data-free EXL3 `mul1` (`out_scales_always`, `12` images / `768` scored positions) vs BF16 ViT-G/14 reference (`809` tensors, `3.5797 GiB` disk / `3.6935 GiB` VRAM).

- **`-vb 6`:** `1.4315 GiB` disk / `1.5051 GiB` VRAM (`300` quantized, `509` BF16), mean KL `0.08916` (med `0.00489`, p95 `0.22825`), `93.36%` top-1, cosine mean `0.9872`, SQNR `16.27 dB`, `0/12` greedy 64-tok exact; `3.0 bpw + -vb 6 = 13.6799 GiB` (passes `< 14.5 GiB` 16 GB fit with `0.820 GiB` headroom).
- **`-vb 5`:** `1.2164 GiB` disk / `1.2551 GiB` VRAM, mean KL `0.15693` (p95 `0.44358`), `91.93%` top-1; `13.4648 GiB` combined with `3.0 bpw`.
- **`-vb 4`:** `1.0012 GiB` disk / `1.0051 GiB` VRAM, mean KL `0.17558` (p95 `0.77664`), `89.58%` top-1; `13.2496 GiB` combined with `3.0 bpw` (qualitative cliff: kitten misidentified as puppy; OCR flips `Fewest` to `Fastest`).

## 4. Verified 4-GPU Live Hyperflare 3-Axis Receipts (`flare run`, FP8 KV)

Pinned recipe fork: `aktor-lab/hyperflare-recipes` (`feat/muse-glimmer-1p5-exl3-unified` @ `e9ca40c4`, prior BF16 two-stage `d94002e8`, EXL3 kernels `e55a84a0`, base `98b523e7`). Runtime: `NVIDIA/hyperflare-inference` (`main` @ `fa06ae29d`, benchmark runtime `95002af7`).

### Zero-Copy EXL3 Two-Stage Draft LM Head (`e9ca40c4`), Unified (`d94002e8` & `e55a84a0`), and 5.0 / 6.0 bpw Rungs

- **RTX PRO 4500 Blackwell zero-copy `3.0 bpw` + `--two-stage-lm-head` (`e9ca40c4`, 16 GB opt-in):** `15.775 GiB` warm export (`< 15.8 GiB`), `15.084 GiB` (`16K`) / `15.186 GiB` (`32K`) serve (`+160 MiB` overhead, `0 MiB` drift); paired 25-trajectory ABBA at `kv=32768` vs `3.0 bpw` OFF: `25.07 -> 24.20 ms/round` (`-3.47%`), `c=1` domain-mean `200.52 -> 207.70 tok/s` (`+3.58%`), pooled `149.47 -> 156.01 tok/s` (`+4.38%`), exact `256`-pos KL `mean_kl=0.04933` (`87.50%` top-1, `dPPL=+2.913%`), `3/3` smoke PASS.
- **RTX PRO 4500 Blackwell zero-copy `4.0 bpw` + `--two-stage-lm-head` (`e9ca40c4`, `kv=32768`):** `20.705 GiB` export (`-2,564 MiB`), `19.316 GiB` (`19,780 MiB`, `-2,568 MiB` / `-2.508 GiB` saved, `+158 MiB` overhead, `0 MiB` drift) serve; `nsys` `26.256 ms/round` (`14/14` assert-active, `0` BF16 refine calls, `0` Triton calls, Stage-1 `1.36x` faster `317.20 -> 233.84 us`, draft head `0.494 ms/rd`); paired ABBA vs `d94002e8` BF16 two-stage: `c=4` `+4.30%` (`342.76 -> 357.50 tok/s`), `c=8` round ms `-2.06%` (`18.93 -> 18.54 ms`), warm `B1` (`26.27 ms`) matches `d94002e8` and beats warm `A2` (`26.32 ms`, while cold-boost `A1` ran at `25.93 ms`), exact `256`-pos KL `mean_kl=0.01663` (`89.06%` top-1, `dPPL=+0.351%`).

- **RTX PRO 4500 Blackwell unified `3.0 bpw` (`d94002e8`, `--two-stage-lm-head` OFF, 16 GB default):** `15.793 GiB` export peak, `14.928 GiB` (`16K`) / `15.029 GiB` (`32K`) serve (`0 MiB` drift, `0 MiB` delta vs `5e290d3c`); paired 25-trajectory ABBA vs `5e290d3c` at `kv=32768`: `25.49 -> 25.11 ms/round` (`-1.49%`), `c=1` pooled `145.70 -> 149.25 tok/s` (`+2.43%`), `c=4` `323.54 -> 335.31 tok/s` (`+3.64%`), `256`-pos KL `mean_kl=0.04933` (`87.50%` top-1, `dPPL=+2.913%`), `3/3` smoke PASS.
- **RTX PRO 4500 Blackwell unified `4.0 bpw` + `--two-stage-lm-head` (`d94002e8`, `kv=32768`, 24-32 GB `TP=1`):** `23.209 GiB` export peak, `21.824 GiB` (`+2,726 MiB`) serve (`0 MiB` drift); paired 25-trajectory ABBA vs `5e290d3c`: `27.35 -> 26.27 ms/round` (`-3.97%` wall / `-3.99%` GPU replay), `c=1` pooled `137.54 -> 151.93 tok/s` (`+10.46%`), `c=1` domain-mean `168.66 -> 198.36 tok/s` (`+17.61%`), `c=4` `+4.17%`, `c=8` `+5.78%`, `256`-pos KL `mean_kl=0.01663` (`89.06%` top-1, `dPPL=+0.351%`, `0.00000` KL drift); `nsys` `27.351 -> 26.233 ms/round` (`-4.09%`), draft head `1.400 -> 0.463 ms/round` (`3.02x`, `10/10` kernels active in-graph).
- **RTX PRO 6000 Blackwell `c=1..64` EXL3 kernel ABBA (`e55a84a0` EXL3 kernel track only; `--two-stage-lm-head` not run on PRO 6000):** Plain (`19.22 GiB` peak): `c=1` short `79.75 -> 82.50 tok/s` (`+3.44%`), 5-domain `80.68 -> 83.38 tok/s` (`+3.35%`), `c=4` `+3.33%`, `c=8` `+3.30%`, `c=16` `+4.63%`, `c=64` `1,152.97 -> 1,167.60 tok/s` (`+1.27%`, steady `+1.92%`). QAT `W4A16_NVFP4` DFlash-2 (`24.16 GiB` peak): `ms/round` improved across `c=1..64` (`c=1` short `15.54 -> 15.06 ms/r` `-3.12%`, 5-domain `15.26 -> 14.80 ms/r` `-2.98%`, `c=4` `-11.38%`, `c=8` `-3.05%`, `c=16` `-0.64%`, `c=32` `-4.02%`, `c=64` `7.15 -> 7.05 ms/r` `-1.33%`), 8K prefill `4,784 -> 4,915 tok/s` (`+2.74%`), `256`-pos KL `mean_kl=0.01654` (`97.66%` top-1).
- **RTX PRO 4500 Blackwell `5.0 bpw` & `6.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 (`kv=32768`, 32 GB self-export):** `5.0 bpw`: `22.424 GiB` export peak, `21.326 GiB` serve (`0 MiB` drift), `143.63 tok/s` 5-domain mean (`32.68-33.92 ms/r`), `c=4` `275.70` / `c=8` `321.82 tok/s`, `2K/8K` prefill `1,512.7 / 1,658.4`, `256`-pos KL `med=0.00067 / p95=0.01758 / mean=0.02754` (`89.84%` top-1), `k5_stage1` active. `6.0 bpw`: `24.340 GiB` export peak, `23.818 GiB` serve (`0 MiB` drift), `124.68 tok/s` 5-domain mean (`36.85-38.50 ms/r`), `c=4` `286.78 tok/s`, `2K/8K` prefill `1,581.4 / 1,635.5`, `256`-pos KL `med=0.00066 / p95=0.01327 / mean=0.04164` (`89.45%` top-1), `k6_stage1` active.
- **Unrun checks disclosed:** live `sm_121a` execution on `e9ca40c4` (statically verified `PORTABLE` only), combined `--two-stage-lm-head` on RTX PRO 6000 Blackwell, `TP > 1` CUDA tests, live BF16 export with `--two-stage-lm-head`, and template patch tests.

### Verified 3.0 / 3.5 / 4.0 bpw DFlash-2 Self-Export Ladder (`5e290d3c`, RTX PRO 4500 `sm_120a`)

Sanitized machine-readable and markdown receipts:
- [`pro4500_3p0_3p5_4p0_df2_selfexport_ladder.md`](pro4500_3p0_3p5_4p0_df2_selfexport_ladder.md)
- [`pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json`](pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json)

Summary (`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, FP8 KV, 100 ms export PID VRAM sampling, 50 ms serve PID VRAM sampling, `0 MiB` serving drift):
- **`3.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 (`chunk=512`, `max_c=4`, `tok_cap=64`, `budget=6`):** `15.553 GiB` (`15,926 MiB`) export peak; `14.928 GiB` (`15,286 MiB`) serve at `16K` KV (`196.02 tok/s` 5-domain mean, `26.05-28.02 ms/r` steady, `c=4` `399.33`, `8K` prefill `1,971.5 tok/s`, `256`-pos KL `0.04554`, `86.72%` top-1); `15.029 GiB` (`15,390 MiB`) serve at `32K` KV (`192.14 tok/s` 5-domain mean, `26.56-28.58 ms/r` steady, `c=4` `341.01`, `8K` prefill `1,930.9 tok/s`, `256`-pos KL `0.04933`, `87.50%` top-1); `exl3_kv_pair_k3_stage1` (`8.55 us`) active in captured graphs.
- **`3.5 bpw` + QAT `W4A16_NVFP4` DFlash-2 (`chunk=1024`, `max_c=8`, `tok_cap=128`, `budget=10`, `kv=32768`):** `18.029 GiB` (`18,462 MiB`) export peak; `16.932 GiB` (`17,338 MiB`) serve; `157.11 tok/s` 5-domain mean (`28.53-28.77 ms/r` steady); `c=4` `321.08` / `c=8` `381.72 tok/s`; `8K` prefill `1,904.8 tok/s`; `256`-pos KL `0.04622` (`88.67%` top-1); `exl3_kv_pair_k3p5_stage1` (`8.56 us`) active in captured graphs.
- **`4.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 (`chunk=1024`, `max_c=16`, `tok_cap=128`, `budget=12`, `kv=32768`):** `20.482 GiB` (`20,974 MiB`) export peak; `19.162 GiB` (`19,622 MiB`) serve; `168.27 tok/s` 5-domain mean (`27.98-29.12 ms/r` steady); `c=4` `343.79` / `c=8` `397.47` / `c=16` `386.62 tok/s`; `8K` prefill `1,904.8 tok/s`; `256`-pos KL `0.01663` (`89.06%` top-1); `exl3_kv_pair_k4_stage1` (`6.82 us`) active in captured graphs.
- *Honest note:* 5-domain `tok/s` varies with greedy `tau` across prompts (`3.0 bpw` drew `tau=7.50` on `json_schema` vs `3.86` at `3.5 bpw` and `3.10` at `4.0 bpw`), while steady `ms/round` is bitrate-monotonic (`26.05-28.58` / `28.53-28.77` / `27.98-29.12 ms/r`).

### Full 4-GPU Historical & Cross-GPU Reference Summary

- **RTX PRO 6000 96 GB (`sm_120a`, 188 SMs, 1,792 GB/s):**
  - `job-ea347979c8` (`4.0 bpw` Plain): `75.41 tok/s` 5-domain mean (`13.26 ms`), `c=64` **`1,127.32 tok/s`**, `2K/8K/32K/64K` prefill `4,923.6 / 4,825.8 / 4,538.8 / 4,255.2 tok/s`, live KL `n=128` `0.01968` (`96.88%` top-1).
  - `job-b5fd89c770` (`4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`, `kv_pair` live): **`274.60 tok/s`** 5-domain mean (`tau=4.549`, `16.52 ms/r`), `c=16` **`961.52 tok/s`**, `2K/8K/32K` prefill `4,981.8 / 4,928.5 / 4,618.1 tok/s`, live KL `n=128` `0.01968` (`96.88%` top-1).
  - `job-b5fd89c770` (`4.0 bpw` + DFlash-2 `online_mxfp8`, `kv_pair` live): `245.17 tok/s` 5-domain mean (`tau=4.190`, `17.05 ms/r`), `c=8` `795.68 tok/s`, `2K` prefill **`5,068.6 tok/s`**.
  - Smoke rungs (`job-b5fd89c770`, `job-9de7181fe6`): Plain `3.0 / 5.0 / 6.0 bpw` = `77.69 / 61.57 / 55.78 tok/s`.
- **RTX 5090 32 GB (`sm_120a`, 170 SMs, 1,792 GB/s, Site B `job-498068c680`):**
  - `4.0 bpw` Plain: `74.42 tok/s` 4-prompt mean (`13.63 ms`), `c=32` **`691.58 tok/s`**, `2K/8K/32K` prefill `3,360 / 3,276 / 3,096 tok/s`.
  - `4.0 bpw` + DFlash-2 `online_mxfp8`: **`211.88 tok/s`** 4-prompt mean (`259.65` code / `164.11` prose, `18.01 ms/r`), `c=8` **`650.94 tok/s`**, `2K/8K/32K` prefill `3,380 / 3,303 / 3,118 tok/s`.
  - `4.0 bpw` + DFlash-2 QAT `W4A16_NVFP4`: `180.95 tok/s` 4-prompt mean (`208.25` code / `153.65` prose, `17.38 ms/r`), `c=8` `602.01 tok/s`, `2K/8K/32K` prefill `3,351 / 3,266 / 3,099 tok/s`.
  - **Honesty disclosure:** Site-B RTX 5090 `job-498068c680` has **`3/3` exact greedy smoke parity** vs Plain (`arith`, `code`, `json`) and **no KL parity run** (the BF16 reference bundle resides on Site A).
- **RTX PRO 4500 32 GB (`sm_120a`, 82 SMs, 896 GB/s):**
  - `job-5c0d1945ef` (`3.0 bpw` Plain `--no-vision`, 16 GB gate): **`13.793 GiB` peak PID VRAM (PASS `< 14.5 GiB`)**, `50.93 tok/s` stream, `c=4` `169.95 tok/s`, `2K/8K/32K` prefill `1,998.5 / 2,042.9 / 1,997.9 tok/s`, live KL `n=256` med `0.00383` (`87.11%` top-1).
  - `job-83770d8bfb` (`3.5 bpw` + QAT `W4A16_NVFP4`): `153.06 tok/s` 5-dom mean (`tau=5.85`), `c=8` `325.06 tok/s`, med KL `0.00270` (`88.67%` top-1).
  - `4.0 bpw` Plain (locked 5-dom): `48.46 tok/s` mean (`48.53` med, `20.64 ms/r`), `c=8` `253.96` / `c=16` `374.58`, `1,925,120` KV tokens, `609/609` prefix hits, `n=128` med KL `0.00218` (`98.44%` top-1).
  - `4.0 bpw` + QAT `W4A16_NVFP4` (`d=15`, locked 5-dom): **`156.82 tok/s`** mean / `171.51` med (`3.24x`, `tau=4.306`, `27.36 ms/r`), `c=8` `335.15` / `c=16` **`437.16`**, `1,581,056` KV tokens, `609/609` prefix hits (exact same locked 5-dom suite as PRO 6000 `274.60 tok/s` / `16.52 ms/r`).
  - `job-48eb25f710` (`4.0 bpw` Plain, prior suite): `44.13 tok/s` stream, `c=32` **`490.60 tok/s`**, med KL `0.00181` (`89.84%` top-1).
  - `job-472de85bae` (`4.0 bpw` + QAT `W4A16_NVFP4`, prior suite): `186.80 tok/s` 5-dom mean (`tau=6.47`, `33.33 ms/r` / `30.31` steady), `c=16` `392.06 tok/s`.
  - `job-2769e6a5df` (`4.0 bpw` + `online_mxfp8`): `141.35 tok/s` 5-dom mean (`tau=5.48`), `c=8` `359.25 tok/s`.
  - `job-afaa58fc2d` (`5.0 bpw` + QAT `W4A16_NVFP4`): `136.61 tok/s` 5-dom mean (`tau=6.17`), `c=8` `317.03 tok/s`, med KL `0.00095` (`89.06%` top-1).
  - `job-615071adc8` (`6.0 bpw` + QAT `W4A16_NVFP4`): `129.78 tok/s` 5-dom mean (`tau=5.66`), `c=8` `316.12 tok/s`, med KL `0.00085` (`89.84%` top-1).
- **DGX Spark GB10 121 GiB (`sm_121a`, 48 SMs, 273 GB/s):**
  - `66c916c9` Pareto (`3.0 / 4.0 / 5.0 / 6.0 bpw`, Plain + QAT `W4A16_NVFP4`): `4.0 bpw` 9-bridge (`gb10-tp1-202612190253`) `57.08` med / `50.50` mean (`78.02 ms/r`); 10-bridge `47.36` med / `45.50` mean (`77.85 ms/r`); Plain `c=32` `344.44 agg / 382.99 sum tok/s`; `n=256` med KL `0.00347 / 0.00169 / 0.00076 / 0.00068`.
  - `0aeccef7` (`4.0 bpw` Full 52-Layer Fused, `gb10-tp1-202612190621` / `gb10-tp1-202612190700`): Plain `15.94` (`c=32` `303.26`), DF2 `code_short` `99.88` (`tau=7.05`), `code_long4k` `91.18`, `2K/8K/32K` prefill **`1,103.2 / 1,088.3 / 1,041.1 tok/s`**, matched `n=128` live KL `0.02486` (`98.44%` top-1).

*Pending live `aktor-verify` CLI seal: `aktor.json` stays `"status": "STAGING"` until `aktor-verify` seals a live `receipt.json` + `receipt.png` against `e9ca40c4`. Unverified probes or runs without independent checks must not be committed here.*
