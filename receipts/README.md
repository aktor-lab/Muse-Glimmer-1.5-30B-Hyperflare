# Receipts Index (`receipts/`)

Equal collaborators: **Lasse (`@lasse_ai`)** & **Niklas Lenz (`@niklaslenz_ai`)**.

Sanitized verification receipts and benchmark reports for `Muse-Glimmer-1.5-30B` EXL3 on NVIDIA Hyperflare (`sm_120` / `sm_121`). Local paths, hostnames, and internal worktree names are never committed here; all published numbers match their raw measurement logs verbatim.

## Verified Fidelity Receipts (Recorded in `ENGINE_PIN.json` & `BENCHMARKS.md`)

- **EXL3 `4.0 bpw` vs BF16 Oracle** (`eval_sha256: 0352066c28883a206c19041e93ae6724142ea1bb455bf060f26d23ae3001e374`, `116` held-out rows / `130,956` scored positions, `batch=1`):
  - Mean KL **`0.02650`** (median `0.00235`, p95 `0.06726`, p99 `0.45925`), Top-1 **`95.39%`**, PPL `8.4055` vs `8.4005` (`+0.06%`), peak reserved `18.46 GiB`, **`809/809` BF16 vision tensors exact (`-vb 16`)**.
- **EXL3 `5.0 bpw` vs BF16 Oracle** (identical eval pack & protocol):
  - Mean KL **`0.01395`** (median `0.00088`, p95 `0.02684`, p99 `0.21913`), Top-1 **`96.80%`**, PPL `8.3880` vs `8.4005` (`-0.15%`), peak reserved `21.23 GiB`, **`809/809` BF16 vision tensors exact (`-vb 16`)**.

## Pending Live Hyperflare Receipts

- `sm_120` (RTX PRO 6000 96 GB, RTX 5090 32 GB, RTX PRO 4500 32 GB, 16 GB Blackwell) warm-server plain & DFlash-2 throughput, TTFT, and logit parity receipts.
- `sm_121` (DGX Spark GB10 121 GiB) warm-server plain & DFlash-2 throughput, TTFT, and logit parity receipts.
- `6.0 bpw`, native half-rate `3.5 bpw`, and `3.0 bpw` EXL3 fidelity + vision-preservation receipts.

Unverified probes or runs without independent checks must not be committed here.
