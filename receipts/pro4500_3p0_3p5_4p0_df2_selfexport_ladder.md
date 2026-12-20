# Muse-Glimmer-1.5-30B EXL3 + QAT W4A16_NVFP4 DFlash-2: 16 GB Self-Export & 3.0 / 3.5 / 4.0 bpw Ladder Receipt

**Date:** 2026-12-20
**Authors:** Equal collaborators Lasse (`@lasse_ai`) and Niklas Lenz (`@niklaslenz_ai`)
**Pinned Recipes:** `aktor-lab/hyperflare-recipes` branch `feat/muse-glimmer-1p5-exl3-unified` @ `5e290d3c436ac4b2a4351c5e885d8c1c9619502e` (multi-bitrate K+V commit `a535ea1c942f1cf291720eda5640797c6eeea9c0`, base `4faae971eda6077eaee77580416a987997c7a0aa`)
**Pinned Runtime:** `NVIDIA/hyperflare-inference` branch `main` @ `fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da`
**Hardware:** NVIDIA RTX PRO 4500 Blackwell (`sm_120a`, 82 SMs, 896 GB/s GDDR7, 32,623 MiB VRAM), single-GPU TP1, native Rust Helios (`flare run`)
**Machine-Readable JSON:** [`pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json`](pro4500_3p0_3p5_4p0_df2_selfexport_ladder.json)

---

## Summary

All three rungs of the Muse-Glimmer-1.5-30B EXL3 + QAT `W4A16_NVFP4` DFlash-2 ladder (`3.0`, `3.5`, and `4.0 bpw`) were exported with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (100 ms `nvidia-smi` PID VRAM sampling) and verified under native Rust `flare run` with FP8 KV (`--kv-cache-extend off`, 50 ms PID VRAM sampling, `0 MiB` steady-state drift across idle, smoke, `c=1`, concurrency, uncached `2K`/`8K` prefill, and 256-position KL evaluation).

- **16 GB Consumer Self-Export (`< 15.8 GiB`) and Serving (`< 15.2 GiB` at 16K and 32K KV):** `3.0 bpw` + QAT `W4A16_NVFP4` DFlash-2 (`--prefill-chunk-size 512 --max-concurrency 4 --speculative-token-capacity 64 --speculative-graph-budget 6`) peaks at **`15.553 GiB`** (`15,926 MiB`, 2,983 samples) during `ignition export` and serves flat at **`14.928 GiB`** (`15,286 MiB`) at `16,384` KV tokens and **`15.029 GiB`** (`15,390 MiB`) at `32,768` KV tokens.
- **Active Multi-Bitrate SM120 Fused K+V Kernels:** `nsys --cuda-graph-trace=node` confirms `exl3_kv_pair_k3_stage1` (`8.55 us`, `2,808` calls), `exl3_kv_pair_k3p5_stage1` (`8.56 us`, `2,860` calls), and `exl3_kv_pair_k4_stage1` (`6.82 us`, `2,288` calls) alongside `exl3_kv_pair_k4_reduce_had128` (`5.08-5.30 us`) active inside captured graphs.

## 3-Rung Ladder Results

| Rung (`EXL3 + QAT NVFP4 DFlash-2`) | Export Flags (`chunk / max_c / tok_cap / budget`) | 100 ms Export Peak PID VRAM | 50 ms Serving Peak PID VRAM | 5-Domain `c=1` Mean / Steady `ms/r` | Concurrency (`c=4 / c=8 / c=16`) | Uncached `2K / 8K` Prefill | 256-Pos KL (`mean / median / top1 / PPL`) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`3.0 bpw`** (`kv=16384`) | `512 / 4 / 64 / 6` | **`15.553 GiB`** (`15,926 MiB`) | **`14.928 GiB`** (`15,286 MiB`) | **`196.02 tok/s`** (`26.05-28.02 ms/r`) | `c=4`: **`399.33`** (`tau=8.05`) | `1,932.9` / **`1,971.5 tok/s`** | `0.04554` / `0.00392` / `86.72%` / `+2.985%` |
| **`3.0 bpw`** (`kv=32768`) | `512 / 4 / 64 / 6` | **`15.553 GiB`** (`15,926 MiB`) | **`15.029 GiB`** (`15,390 MiB`) | **`192.14 tok/s`** (`26.56-28.58 ms/r`) | `c=4`: `341.01` (`tau=6.43`) | `1,891.8` / `1,930.9 tok/s` | `0.04933` / `0.00371` / `87.50%` / `+2.913%` |
| **`3.5 bpw`** (`kv=32768`) | `1024 / 8 / 128 / 10` | **`18.029 GiB`** (`18,462 MiB`) | **`16.932 GiB`** (`17,338 MiB`) | `157.11 tok/s` (`28.53-28.77 ms/r`) | `c=4`: `321.08` · `c=8`: **`381.72`** | `1,725.4` / `1,904.8 tok/s` | `0.04622` / `0.00270` / `88.67%` / `-3.754%` |
| **`4.0 bpw`** (`kv=32768`) | `1024 / 16 / 128 / 12` | **`20.482 GiB`** (`20,974 MiB`) | **`19.162 GiB`** (`19,622 MiB`) | `168.27 tok/s` (`27.98-29.12 ms/r`) | `c=4`: `343.79` · `c=8`: **`397.47`** · `c=16`: `386.62` | `1,724.7` / `1,904.8 tok/s` | **`0.01663`** / `0.00181` / `89.06%` / `+0.351%` |

## Per-Domain `c=1` Breakdown (`temperature=0.0`, `reasoning_effort=low`)

| Domain | `3.0 bpw` (`kv=16384`) | `3.0 bpw` (`kv=32768`) | `3.5 bpw` (`kv=32768`) | `4.0 bpw` (`kv=32768`) |
|---|---:|---:|---:|---:|
| `code_quicksort` | `301.6 tok/s` (`tau=12.25`, `40.62 ms/r`) | `295.3 tok/s` (`tau=12.25`, `41.48 ms/r`) | `279.7 tok/s` (`tau=12.25`, `43.80 ms/r`) | `299.9 tok/s` (`tau=10.58`, `35.57 ms/r`) |
| `code_dijkstra` | `129.3 tok/s` (`tau=3.36`, `26.05 ms/r`) | `126.8 tok/s` (`tau=3.36`, `26.56 ms/r`) | `120.5 tok/s` (`tau=3.43`, `28.71 ms/r`) | `154.2 tok/s` (`tau=4.46`, `29.12 ms/r`) |
| `code_rbtree` | `168.8 tok/s` (`tau=4.47`, `26.61 ms/r`) | `165.6 tok/s` (`tau=4.47`, `27.12 ms/r`) | `145.9 tok/s` (`tau=4.18`, `28.77 ms/r`) | `173.3 tok/s` (`tau=5.00`, `28.97 ms/r`) |
| `json_schema` | `268.8 tok/s` (`tau=7.50`, `28.02 ms/r`) | `263.5 tok/s` (`tau=7.50`, `28.58 ms/r`) | `135.2 tok/s` (`tau=3.86`, `28.70 ms/r`) | `110.0 tok/s` (`tau=3.10`, `28.38 ms/r`) |
| `prose_raft` | `111.6 tok/s` (`tau=2.89`, `26.06 ms/r`) | `109.5 tok/s` (`tau=2.89`, `26.56 ms/r`) | `104.3 tok/s` (`tau=2.95`, `28.53 ms/r`) | `104.0 tok/s` (`tau=2.90`, `27.98 ms/r`) |
| **5-Domain Mean** | **`196.02 tok/s`** (`tau=6.09`, `29.47 ms/r`) | **`192.14 tok/s`** (`tau=6.09`, `30.06 ms/r`) | **`157.11 tok/s`** (`tau=5.33`, `31.70 ms/r`) | **`168.27 tok/s`** (`tau=5.21`, `30.00 ms/r`) |

## Honest Notes & Limitations

1. **Greedy `tau` variance vs bitrate-monotonic `ms/round`:** 5-domain `tok/s` varies with greedy `tau` across prompts (`3.0 bpw` drew `tau=7.50` on `json_schema` vs `3.86` at `3.5 bpw` and `3.10` at `4.0 bpw`), while steady `ms/round` (excluding short 98-128 token `code_quicksort`) scales monotonically with bitrate (`26.05-28.58` / `28.53-28.77` / `27.98-29.12 ms/r`).
2. **Export measurement scope:** 100 ms `nvidia-smi` PID sampling ran on a 32 GB RTX PRO 4500 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Physical 16 GB consumer GPUs (~15.9 GiB usable) have ~360 MiB headroom above the `15.553 GiB` export peak when display compositor VRAM overhead is minimal.
3. **Verification scope:** All three cores passed 3/3 greedy smoke (`arith`, `code`, `json`), 256-position KL vs BF16 reference, CPU pytest (777 passed, 53 skipped), and SM120a GPU pytest (81 passed, 1 skipped). Unrun checks: SM121a live GPU execution, TP2/TP4 multi-GPU CUDA tests, template patch tests, and BF16 Muse-Glimmer checkpoint export.
