#!/usr/bin/env bash
set -euo pipefail

# Automated CPU-only dry-run test suite for ./install.sh.
# Equal collaborators: Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai).

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INSTALL_SH="${REPO_ROOT}/install.sh"

PASS_COUNT=0
FAIL_COUNT=0

pass() {
  PASS_COUNT=$((PASS_COUNT + 1))
  printf '  [PASS] %s\n' "$1"
}

fail() {
  FAIL_COUNT=$((FAIL_COUNT + 1))
  printf '  [FAIL] %s\n' "$1" >&2
}

assert_contains() {
  local label="$1"
  local haystack="$2"
  local needle="$3"
  if [[ "$haystack" == *"$needle"* ]]; then
    pass "$label"
  else
    fail "${label} (missing: '${needle}')"
  fi
}

assert_not_contains() {
  local label="$1"
  local haystack="$2"
  local needle="$3"
  if [[ "$haystack" != *"$needle"* ]]; then
    pass "$label"
  else
    fail "${label} (unexpectedly found: '${needle}')"
  fi
}

assert_cmd_lines_clean() {
  local label="$1"
  local output="$2"
  local export_line
  local run_line
  export_line="$(printf '%s\n' "$output" | grep -E 'Export core' || true)"
  run_line="$(printf '%s\n' "$output" | grep -E 'Serve core' || true)"

  assert_contains "${label}: export sets expandable_segments" "$export_line" "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
  assert_not_contains "${label}: export has no --no-vision" "$export_line" "--no-vision"
  assert_not_contains "${label}: flare run has no --no-vision" "$run_line" "--no-vision"
  assert_contains "${label}: flare run targets <EXPORTED_CORE_DIR>" "$run_line" "<EXPORTED_CORE_DIR>"
  assert_not_contains "${label}: flare run does not target weights dir" "$run_line" "/weights/"
}

run_dry() {
  local mock_gpu="$1"
  local mock_arch="$2"
  shift 2
  CUDA_VISIBLE_DEVICES="" \
    MUSE_INSTALL_MOCK_GPU="$mock_gpu" \
    MUSE_INSTALL_MOCK_ARCH="$mock_arch" \
    bash "$INSTALL_SH" --dry-run "$@" 2>&1
}

printf '== 1. Syntax & static checks ==\n'
if bash -n "$INSTALL_SH"; then
  pass "bash -n install.sh"
else
  fail "bash -n install.sh"
fi

if [[ -x "$INSTALL_SH" ]]; then
  pass "install.sh is executable"
else
  fail "install.sh is executable"
fi

if command -v shellcheck >/dev/null 2>&1; then
  if shellcheck "$INSTALL_SH"; then
    pass "shellcheck install.sh"
  else
    fail "shellcheck install.sh"
  fi
else
  printf '  [SKIP] shellcheck not installed\n'
fi

if bash "$INSTALL_SH" --help >/dev/null; then
  pass "install.sh --help exits 0"
else
  fail "install.sh --help exits 0"
fi

printf '\n== 2. Profile: RTX PRO 6000 (97887 MiB, sm_120, x86_64) ==\n'
OUT="$(run_dry "NVIDIA RTX PRO 6000 Blackwell Workstation Edition,97887,12.0" "x86_64")"
assert_contains "pinned recipes commit e9ca40c4" "$OUT" "e9ca40c4"
assert_contains "PRO 6000 rung 4.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-4.0bpw"
assert_contains "PRO 6000 drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "PRO 6000 context 1048576" "$OUT" "--context 1048576"
assert_contains "PRO 6000 max-concurrency 16" "$OUT" "--max-concurrency 16"
assert_contains "PRO 6000 speculative-graph-budget 16" "$OUT" "--speculative-graph-budget 16"
assert_contains "PRO 6000 no-mtp-adaptive-verification" "$OUT" "--no-mtp-adaptive-verification"
assert_not_contains "PRO 6000 nvfp4 omits --online-mxfp8" "$OUT" "--online-mxfp8"
assert_not_contains "PRO 6000 omits --memory-limit" "$OUT" "--memory-limit"
assert_not_contains "PRO 6000 omits --kv-cache-limit" "$OUT" "--kv-cache-limit"
assert_cmd_lines_clean "PRO 6000" "$OUT"

printf '\n== 3. Profile: RTX 5090 (32607 MiB, sm_120, x86_64) ==\n'
OUT="$(run_dry "NVIDIA GeForce RTX 5090,32607,12.0" "x86_64")"
assert_contains "RTX 5090 rung 4.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-4.0bpw"
assert_contains "RTX 5090 drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "RTX 5090 context 262144" "$OUT" "--context 262144"
assert_contains "RTX 5090 max-concurrency 8" "$OUT" "--max-concurrency 8"
assert_contains "RTX 5090 mxfp8 tip" "$OUT" "--drafter mxfp8"
assert_contains "RTX 5090 1M context tip" "$OUT" "--context 1048576"
assert_not_contains "RTX 5090 nvfp4 omits --online-mxfp8" "$OUT" "--online-mxfp8"
assert_not_contains "RTX 5090 omits --memory-limit" "$OUT" "--memory-limit"
assert_not_contains "RTX 5090 omits --kv-cache-limit" "$OUT" "--kv-cache-limit"
assert_cmd_lines_clean "RTX 5090" "$OUT"

printf '\n== 4. Profile: RTX PRO 4500 (32607 MiB, sm_120, x86_64) ==\n'
OUT="$(run_dry "NVIDIA RTX PRO 4500 Blackwell,32607,12.0" "x86_64")"
assert_contains "PRO 4500 rung 4.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-4.0bpw"
assert_contains "PRO 4500 drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "PRO 4500 context 262144" "$OUT" "--context 262144"
assert_contains "PRO 4500 max-concurrency 8" "$OUT" "--max-concurrency 8"
assert_not_contains "PRO 4500 no 5090 mxfp8 tip" "$OUT" "RTX 5090"
assert_cmd_lines_clean "PRO 4500" "$OUT"

printf '\n== 5. Profile: 24 GB Blackwell (24576 MiB, sm_120, x86_64) ==\n'
OUT="$(run_dry "NVIDIA GeForce RTX 5080 Ti,24576,12.0" "x86_64")"
assert_contains "24 GB rung 3.5" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-3.5bpw"
assert_contains "24 GB drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "24 GB context 262144" "$OUT" "--context 262144"
assert_contains "24 GB max-concurrency 4" "$OUT" "--max-concurrency 4"
assert_contains "24 GB speculative-graph-budget 10" "$OUT" "--speculative-graph-budget 10"
assert_not_contains "24 GB omits --memory-limit" "$OUT" "--memory-limit"
assert_not_contains "24 GB omits --kv-cache-limit" "$OUT" "--kv-cache-limit"
assert_cmd_lines_clean "24 GB" "$OUT"

printf '\n== 6. Profile: 16 GB Blackwell (16311 MiB, sm_120, x86_64) ==\n'
OUT="$(run_dry "NVIDIA GeForce RTX 5060 Ti,16311,12.0" "x86_64")"
assert_contains "16 GB rung 3.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-3.0bpw"
assert_contains "16 GB drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "16 GB prefill-chunk-size 512" "$OUT" "--prefill-chunk-size 512"
assert_contains "16 GB context 131072" "$OUT" "--context 131072"
assert_contains "16 GB max-concurrency 4" "$OUT" "--max-concurrency 4"
assert_contains "16 GB speculative-token-capacity 64" "$OUT" "--speculative-token-capacity 64"
assert_contains "16 GB speculative-graph-budget 6" "$OUT" "--speculative-graph-budget 6"
assert_contains "16 GB no-mtp-adaptive-verification" "$OUT" "--no-mtp-adaptive-verification"
assert_contains "16 GB kv-cache-limit 32768" "$OUT" "--kv-cache-limit 32768"
assert_not_contains "16 GB default omits --no-mtp" "$OUT" "--no-mtp "
assert_not_contains "16 GB default omits --two-stage-lm-head" "$OUT" "--two-stage-lm-head"
assert_not_contains "16 GB nvfp4 omits --online-mxfp8" "$OUT" "--online-mxfp8"
assert_not_contains "16 GB omits --memory-limit" "$OUT" "--memory-limit"
assert_cmd_lines_clean "16 GB" "$OUT"

printf '\n== 6b. Profile: 16 GB Blackwell explicit --drafter off fallback ==\n'
OUT="$(run_dry "NVIDIA GeForce RTX 5080,16303,12.0" "x86_64" --drafter off)"
assert_contains "16 GB opt-out rung 3.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-3.0bpw"
assert_contains "16 GB opt-out --no-mtp" "$OUT" "--no-mtp"
assert_contains "16 GB opt-out kv-cache-limit 32768" "$OUT" "--kv-cache-limit 32768"
assert_not_contains "16 GB opt-out no assistant download" "$OUT" "Download drafter"
assert_not_contains "16 GB opt-out no speculative-token-capacity" "$OUT" "--speculative-token-capacity"
assert_not_contains "16 GB opt-out no speculative-graph-budget" "$OUT" "--speculative-graph-budget"
assert_cmd_lines_clean "16 GB opt-out" "$OUT"

printf '\n== 7. Profile: DGX Spark GB10 (124610 MiB, sm_121, aarch64) ==\n'
OUT="$(run_dry "NVIDIA GB10,124610,12.1" "aarch64")"
GB10_RUN_LINE="$(printf '%s\n' "$OUT" | grep -E 'Serve core' || true)"
assert_contains "GB10 rung 4.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-4.0bpw"
assert_contains "GB10 drafter nvfp4" "$OUT" "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
assert_contains "GB10 context 262144" "$OUT" "--context 262144"
assert_contains "GB10 max-concurrency 16" "$OUT" "--max-concurrency 16"
assert_contains "GB10 speculative-graph-budget 16" "$OUT" "--speculative-graph-budget 16"
assert_contains "GB10 summary displays kv-cache-limit=memory" "$OUT" "kv-cache-limit=memory"
assert_contains "GB10 summary displays memory-limit=96G" "$OUT" "memory-limit=96G"
assert_contains "GB10 serve passes --kv-cache-limit memory" "$GB10_RUN_LINE" "--kv-cache-limit memory"
assert_contains "GB10 serve passes --memory-limit 96G" "$GB10_RUN_LINE" "--memory-limit 96G"
assert_cmd_lines_clean "GB10" "$OUT"

printf '\n== 7b. Profile: DGX Spark GB10 user overrides (--max-concurrency 8 --memory-limit 64G) ==\n'
OUT="$(run_dry "NVIDIA GB10,124610,12.1" "aarch64" --max-concurrency 8 --memory-limit 64G)"
GB10_OVR_RUN_LINE="$(printf '%s\n' "$OUT" | grep -E 'Serve core' || true)"
assert_contains "GB10 override max-concurrency 8" "$OUT" "--max-concurrency 8"
assert_contains "GB10 override summary displays memory-limit=64G" "$OUT" "memory-limit=64G"
assert_contains "GB10 override serve passes --kv-cache-limit memory" "$GB10_OVR_RUN_LINE" "--kv-cache-limit memory"
assert_contains "GB10 override serve passes --memory-limit 64G" "$GB10_OVR_RUN_LINE" "--memory-limit 64G"
assert_not_contains "GB10 override serve drops 96G" "$GB10_OVR_RUN_LINE" "--memory-limit 96G"
assert_cmd_lines_clean "GB10 override" "$OUT"

printf '\n== 8. Pre-Blackwell rejection (RTX 4090, sm_89) ==\n'
if OUT="$(run_dry "NVIDIA GeForce RTX 4090,24564,8.9" "x86_64")"; then
  fail "RTX 4090 must exit non-zero"
else
  pass "RTX 4090 exited non-zero"
  assert_contains "RTX 4090 error mentions Blackwell" "$OUT" "Blackwell"
fi

printf '\n== 9. Insufficient VRAM rejection (< 14500 MiB) ==\n'
if OUT="$(run_dry "NVIDIA GeForce RTX 5050,8192,12.0" "x86_64")"; then
  fail "8 GB GPU must exit non-zero"
else
  pass "8 GB GPU exited non-zero"
  assert_contains "8 GB error mentions Insufficient VRAM" "$OUT" "Insufficient VRAM"
fi

printf '\n== 10. Override flags (--rung 5.0 --drafter mxfp8 --context 1048576 ...) ==\n'
FAKE_WORKDIR="${REPO_ROOT}/.tmp-dry-run-nonexistent-$$"
OUT="$(run_dry "NVIDIA GeForce RTX 5090,32607,12.0" "x86_64" \
  --rung 5.0 \
  --drafter mxfp8 \
  --context 1048576 \
  --kv-cache-limit memory \
  --memory-limit 96G \
  --prefix-cache-memory 16G \
  --dir "$FAKE_WORKDIR")"
assert_contains "override rung 5.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-5.0bpw"
assert_contains "override drafter BF16 repo" "$OUT" "Muse-Glimmer-1.5-30B-assistant"
assert_contains "override --online-mxfp8" "$OUT" "--online-mxfp8"
assert_contains "override --context 1048576" "$OUT" "--context 1048576"
assert_contains "override --kv-cache-limit memory" "$OUT" "--kv-cache-limit memory"
assert_contains "override --memory-limit 96G" "$OUT" "--memory-limit 96G"
assert_contains "override --prefix-cache-memory 16G" "$OUT" "--prefix-cache-memory 16G"
assert_cmd_lines_clean "override" "$OUT"

if [[ ! -e "$FAKE_WORKDIR" ]]; then
  pass "--dry-run did not create workdir"
else
  fail "--dry-run unexpectedly created ${FAKE_WORKDIR}"
fi

printf '\n== 11. Opt-in --two-stage-lm-head (32 GB and 16 GB allowed; < 15 GB and --drafter off rejected) ==\n'
OUT="$(run_dry "NVIDIA RTX PRO 4500 Blackwell,32607,12.0" "x86_64" --two-stage-lm-head)"
assert_contains "32 GB opt-in passes --two-stage-lm-head" "$OUT" "--two-stage-lm-head"
assert_cmd_lines_clean "32 GB two-stage" "$OUT"

OUT="$(run_dry "NVIDIA GeForce RTX 5060 Ti,16311,12.0" "x86_64" --two-stage-lm-head)"
assert_contains "16 GB opt-in passes --two-stage-lm-head" "$OUT" "--two-stage-lm-head"
assert_contains "16 GB opt-in keeps rung 3.0" "$OUT" "Muse-Glimmer-1.5-30B-EXL3-3.0bpw"
assert_cmd_lines_clean "16 GB two-stage" "$OUT"

if OUT="$(run_dry "NVIDIA Blackwell 14.5 GB Test GPU,14800,12.0" "x86_64" --two-stage-lm-head)"; then
  fail "< 15 GB with --two-stage-lm-head must exit non-zero"
else
  pass "< 15 GB with --two-stage-lm-head exited non-zero"
fi

if OUT="$(run_dry "NVIDIA RTX PRO 4500 Blackwell,32607,12.0" "x86_64" --drafter off --two-stage-lm-head)"; then
  fail "--drafter off with --two-stage-lm-head must exit non-zero"
else
  pass "--drafter off with --two-stage-lm-head exited non-zero"
fi

printf '\n========================================\n'
printf 'Results: %d passed, %d failed\n' "$PASS_COUNT" "$FAIL_COUNT"
printf '========================================\n'
if [[ "$FAIL_COUNT" -gt 0 ]]; then
  exit 1
fi
