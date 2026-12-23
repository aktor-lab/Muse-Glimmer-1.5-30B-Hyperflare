#!/usr/bin/env bash
set -euo pipefail

# One-command installer and launcher for Muse-Glimmer-1.5-30B EXL3 on NVIDIA Hyperflare.
# Equal collaborators: Lasse (@lasse_ai) & Niklas Lenz (@niklaslenz_ai).
# Never uses sudo and never modifies GPU drivers or CUDA toolkits.

RECIPES_REPO="https://github.com/aktor-lab/hyperflare-recipes.git"
RECIPES_BRANCH="feat/muse-glimmer-1p5-exl3-unified"
RECIPES_COMMIT="e9ca40c454a276d729d84a7e2e9efbc5c46a74b1"
RECIPES_SHORT="e9ca40c4"

RUNTIME_REPO="https://github.com/NVIDIA/hyperflare-inference.git"
RUNTIME_COMMIT="fa06ae29d6d5f3a83ad32d6aba53ee91f3bfc5da"
RUNTIME_SHORT="fa06ae29d"

HF_TARGET_PREFIX="aktor-lab/Muse-Glimmer-1.5-30B-EXL3"
HF_NVFP4_DRAFTER="meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
HF_BF16_DRAFTER="meta-models/Muse-Glimmer-1.5-30B-assistant"

DRY_RUN=0
EXPORT_ONLY=0
TWO_STAGE_LM_HEAD=0
USER_RUNG=""
USER_DRAFTER=""
USER_CONTEXT=""
USER_MAX_CONCURRENCY=""
USER_PREFILL_CHUNK_SIZE=""
USER_SPECULATIVE_TOKEN_CAPACITY=""
USER_KV_CACHE_LIMIT=""
USER_KV_CACHE_LIMIT_SET=0
USER_MEMORY_LIMIT=""
USER_PREFIX_CACHE_MEMORY=""
USER_PREFIX_CACHE_DISK=""
GPU="0"
HOST="127.0.0.1"
PORT="8000"
WORKDIR="./.muse-glimmer"

usage() {
  cat <<'EOF'
Usage: ./install.sh [OPTIONS]

Auto-detects your NVIDIA Blackwell GPU (sm_120 / sm_121), clones the pinned
Hyperflare stack, downloads the optimal EXL3 checkpoint (and DFlash-2 assistant
when recommended), exports the native Helios core, and serves an
OpenAI-compatible endpoint.

Options:
  --help, -h                     Show this help message and exit
  --dry-run                      Print detected profile and exact commands without downloading/building/running
  --export-only                  Download, build, and export the core, then exit without starting flare run
  --rung <R>                     EXL3 target rung: 3.0 | 3.5 | 4.0 | 5.0 | 6.0
  --drafter <D>                  DFlash-2 drafter: nvfp4 | mxfp8 | bf16 | off
  --context <N>                     Max context length in tokens (e.g. 131072, 262144, 1048576)
  --max-concurrency <N>             Max concurrent sequences
  --prefill-chunk-size <N>          Prefill chunk size in tokens (e.g. 512, 1024)
  --speculative-token-capacity <N>  DFlash-2 speculative token capacity (e.g. 64, 128)
  --two-stage-lm-head               Opt-in zero-copy EXL3 two-stage DFlash-2 draft LM head (>= 16 GB TP1; +158..+160 MiB VRAM, default off)
  --kv-cache-limit <MODE|N>         Pass --kv-cache-limit to flare run (e.g. memory, 32768)
  --memory-limit <SIZE>          Pass --memory-limit to flare run (e.g. 96G)
  --prefix-cache-memory <SIZE>   Pass --prefix-cache-memory to flare run (e.g. 16G)
  --prefix-cache-disk <DIR>      Pass --prefix-cache-disk to flare run
  --gpu <INDEX>                  GPU index for nvidia-smi and --gpus (default: 0)
  --host <ADDR>                  Bind host address for flare run (default: 127.0.0.1)
  --port <N>                     Server port for flare run (default: 8000)
  --dir <WORKDIR>                Working directory for repos, weights, and core cache (default: ./.muse-glimmer)

Environment overrides (testing):
  MUSE_INSTALL_MOCK_GPU="name,mem_mib,cc"   Override nvidia-smi detection
  MUSE_INSTALL_MOCK_ARCH="x86_64|aarch64"   Override uname -m detection

Examples:
  ./install.sh
  ./install.sh --dry-run
  ./install.sh --rung 5.0 --drafter mxfp8 --context 1048576
  ./install.sh --memory-limit 64G                           # cap DGX Spark unified memory (default: 96G)
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

warn() {
  printf 'WARN: %s\n' "$*" >&2
}

require_value() {
  local opt="$1"
  local remaining="$2"
  if [[ "$remaining" -lt 2 ]]; then
    die "Missing value for ${opt}. Run ./install.sh --help for usage."
  fi
}

trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  s="${s%"${s##*[![:space:]]}"}"
  printf '%s' "$s"
}

resolve_path() {
  local p="$1"
  if [[ "$p" == "/" ]]; then
    printf '/\n'
  elif [[ "$p" == /* ]]; then
    printf '%s\n' "${p%/}"
  else
    p="${p#./}"
    p="${p%/}"
    if [[ -z "$p" || "$p" == "." ]]; then
      printf '%s\n' "${PWD%/}"
    else
      printf '%s/%s\n' "${PWD%/}" "$p"
    fi
  fi
}

format_cmd() {
  local out=""
  local arg
  local rendered
  for arg in "$@"; do
    if [[ "$arg" == "<EXPORTED_CORE_DIR>" ]]; then
      rendered="$arg"
    else
      printf -v rendered '%q' "$arg"
    fi
    if [[ -z "$out" ]]; then
      out="$rendered"
    else
      out="$out $rendered"
    fi
  done
  printf '%s' "$out"
}

compute_hash() {
  local input="$1"
  if command -v sha256sum >/dev/null 2>&1; then
    printf '%s' "$input" | sha256sum | awk '{print substr($1, 1, 16)}'
  elif command -v shasum >/dev/null 2>&1; then
    printf '%s' "$input" | shasum -a 256 | awk '{print substr($1, 1, 16)}'
  else
    die "Neither sha256sum nor shasum found on PATH."
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --help|-h)
      usage
      exit 0
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --export-only)
      EXPORT_ONLY=1
      shift
      ;;
    --two-stage-lm-head)
      TWO_STAGE_LM_HEAD=1
      shift
      ;;
    --rung)
      require_value "$1" "$#"
      USER_RUNG="$2"
      shift 2
      ;;
    --drafter)
      require_value "$1" "$#"
      USER_DRAFTER="$2"
      shift 2
      ;;
    --context)
      require_value "$1" "$#"
      USER_CONTEXT="$2"
      shift 2
      ;;
    --max-concurrency)
      require_value "$1" "$#"
      USER_MAX_CONCURRENCY="$2"
      shift 2
      ;;
    --prefill-chunk-size)
      require_value "$1" "$#"
      USER_PREFILL_CHUNK_SIZE="$2"
      shift 2
      ;;
    --speculative-token-capacity)
      require_value "$1" "$#"
      USER_SPECULATIVE_TOKEN_CAPACITY="$2"
      shift 2
      ;;
    --kv-cache-limit)
      require_value "$1" "$#"
      USER_KV_CACHE_LIMIT="$2"
      USER_KV_CACHE_LIMIT_SET=1
      shift 2
      ;;
    --memory-limit)
      require_value "$1" "$#"
      USER_MEMORY_LIMIT="$2"
      shift 2
      ;;
    --prefix-cache-memory)
      require_value "$1" "$#"
      USER_PREFIX_CACHE_MEMORY="$2"
      shift 2
      ;;
    --prefix-cache-disk)
      require_value "$1" "$#"
      USER_PREFIX_CACHE_DISK="$2"
      shift 2
      ;;
    --gpu)
      require_value "$1" "$#"
      GPU="$2"
      shift 2
      ;;
    --host)
      require_value "$1" "$#"
      HOST="$2"
      shift 2
      ;;
    --port)
      require_value "$1" "$#"
      PORT="$2"
      shift 2
      ;;
    --dir)
      require_value "$1" "$#"
      WORKDIR="$2"
      shift 2
      ;;
    *)
      die "Unknown option: $1 (run ./install.sh --help for usage)"
      ;;
  esac
done

# Validate numeric flags.
[[ "$GPU" =~ ^[0-9]+$ ]] || die "--gpu must be a non-negative integer (got '${GPU}')."
[[ "$PORT" =~ ^[0-9]+$ ]] || die "--port must be a positive integer (got '${PORT}')."
if [[ "$PORT" -lt 1 || "$PORT" -gt 65535 ]]; then
  die "--port must be between 1 and 65535 (got '${PORT}')."
fi
if [[ -n "$USER_RUNG" ]]; then
  case "$USER_RUNG" in
    3.0|3.5|4.0|5.0|6.0) ;;
    *) die "--rung must be one of: 3.0, 3.5, 4.0, 5.0, 6.0 (got '${USER_RUNG}')." ;;
  esac
fi
if [[ -n "$USER_DRAFTER" ]]; then
  case "$USER_DRAFTER" in
    nvfp4|mxfp8|bf16|off) ;;
    *) die "--drafter must be one of: nvfp4, mxfp8, bf16, off (got '${USER_DRAFTER}')." ;;
  esac
fi
if [[ -n "$USER_CONTEXT" ]]; then
  [[ "$USER_CONTEXT" =~ ^[0-9]+$ && "$USER_CONTEXT" -gt 0 ]] || die "--context must be a positive integer (got '${USER_CONTEXT}')."
fi
if [[ -n "$USER_MAX_CONCURRENCY" ]]; then
  [[ "$USER_MAX_CONCURRENCY" =~ ^[0-9]+$ && "$USER_MAX_CONCURRENCY" -gt 0 ]] || die "--max-concurrency must be a positive integer (got '${USER_MAX_CONCURRENCY}')."
fi
if [[ -n "$USER_PREFILL_CHUNK_SIZE" ]]; then
  [[ "$USER_PREFILL_CHUNK_SIZE" =~ ^[0-9]+$ && "$USER_PREFILL_CHUNK_SIZE" -gt 0 ]] || die "--prefill-chunk-size must be a positive integer (got '${USER_PREFILL_CHUNK_SIZE}')."
fi
if [[ -n "$USER_SPECULATIVE_TOKEN_CAPACITY" ]]; then
  [[ "$USER_SPECULATIVE_TOKEN_CAPACITY" =~ ^[0-9]+$ && "$USER_SPECULATIVE_TOKEN_CAPACITY" -gt 0 ]] || die "--speculative-token-capacity must be a positive integer (got '${USER_SPECULATIVE_TOKEN_CAPACITY}')."
fi

# Detect architecture and GPU.
if [[ -n "${MUSE_INSTALL_MOCK_ARCH:-}" ]]; then
  ARCH="$MUSE_INSTALL_MOCK_ARCH"
else
  ARCH="$(uname -m)"
fi

if [[ -n "${MUSE_INSTALL_MOCK_GPU:-}" ]]; then
  GPU_LINE="$MUSE_INSTALL_MOCK_GPU"
else
  command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found. Install NVIDIA Blackwell drivers or set MUSE_INSTALL_MOCK_GPU for --dry-run testing."
  GPU_ALL="$(nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader,nounits)" || die "Failed to query GPUs with nvidia-smi."
  LINE_NUM=$((GPU + 1))
  GPU_LINE="$(printf '%s\n' "$GPU_ALL" | sed -n "${LINE_NUM}p")"
  if [[ -z "$GPU_LINE" ]]; then
    die "GPU index ${GPU} not found in nvidia-smi output."
  fi
fi

IFS=',' read -r RAW_NAME RAW_MEM RAW_CC _ <<< "$GPU_LINE"
GPU_NAME="$(trim "${RAW_NAME:-}")"
GPU_MEM_RAW="$(trim "${RAW_MEM:-}")"
GPU_CC="$(trim "${RAW_CC:-}")"

[[ -n "$GPU_NAME" && -n "$GPU_MEM_RAW" && -n "$GPU_CC" ]] || die "Unable to parse GPU info line: '${GPU_LINE}'. Expected 'name,mem_mib,compute_cap'."

# Support integer MiB values (strip optional decimal part defensively).
GPU_MEM_MIB="${GPU_MEM_RAW%%.*}"
[[ "$GPU_MEM_MIB" =~ ^[0-9]+$ ]] || die "Unable to parse GPU memory MiB as integer: '${GPU_MEM_RAW}'."

if [[ ! "$GPU_CC" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
  die "Unable to parse compute capability: '${GPU_CC}'."
fi
CC_MAJOR="${BASH_REMATCH[1]}"
CC_MINOR="${BASH_REMATCH[2]}"

# Reject pre-Blackwell GPUs cleanly.
if (( 10#$CC_MAJOR < 12 )); then
  die "Unsupported GPU '${GPU_NAME}' (compute capability ${GPU_CC}). Muse-Glimmer-1.5-30B Hyperflare EXL3 requires NVIDIA Blackwell (compute_cap >= 12.0: sm_120 or sm_121)."
fi

# Auto-select verified hardware profile.
GPU_NAME_UPPER="${GPU_NAME^^}"
AUTO_KV_DTYPE="fp8"
AUTO_DRAFT_TOKENS="15"
AUTO_GRAPH_BUDGET=""
AUTO_PREFILL_CHUNK_SIZE=""
AUTO_SPECULATIVE_TOKEN_CAPACITY=""
AUTO_KV_CACHE_LIMIT=""
AUTO_MEMORY_LIMIT=""
KV_NOTE=""
TIPS=()

if [[ "$GPU_CC" == "12.1" || "$GPU_NAME_UPPER" == *"GB10"* || ( "$ARCH" == "aarch64" && 10#$CC_MAJOR -ge 12 ) ]]; then
  PROFILE_NAME="DGX Spark GB10 (sm_121 / Arm64)"
  AUTO_RUNG="4.0"
  AUTO_DRAFTER="nvfp4"
  AUTO_GRAPH_BUDGET="16"
  AUTO_MAX_CONCURRENCY="16"
  AUTO_CONTEXT="262144"
  AUTO_KV_CACHE_LIMIT="memory"
  AUTO_MEMORY_LIMIT="96G"
  KV_NOTE="~12M-14M shared FP8 KV pool across 16 concurrent agents; 39 bounded SWA-2048 circular rings + 13 FP8 global layers"
  TIPS+=("Tip (DGX Spark): defaults to --kv-cache-limit memory --memory-limit 96G (~12M-14M shared FP8 KV pool across 16 concurrent agents); pass --memory-limit <SIZE> (e.g. --memory-limit 64G) to reserve less unified memory.")
elif (( 10#$GPU_MEM_MIB >= 80000 )); then
  PROFILE_NAME="RTX PRO 6000 / >= 80 GiB Blackwell (sm_120)"
  AUTO_RUNG="4.0"
  AUTO_DRAFTER="nvfp4"
  AUTO_GRAPH_BUDGET="16"
  AUTO_MAX_CONCURRENCY="16"
  AUTO_CONTEXT="1048576"
  KV_NOTE="auto-fills ~75 GiB (~11.8M FP8 KV pool)"
elif (( 10#$GPU_MEM_MIB >= 28000 )); then
  PROFILE_NAME="32 GB Blackwell (sm_120)"
  AUTO_RUNG="4.0"
  AUTO_DRAFTER="nvfp4"
  AUTO_GRAPH_BUDGET="16"
  AUTO_MAX_CONCURRENCY="8"
  AUTO_CONTEXT="262144"
  KV_NOTE="auto-fills ~12.7 GiB (~1.89M FP8 KV pool)"
  TIPS+=("Tip: pass --context 1048576 to enable the full 1M context window.")
  if [[ "$GPU_NAME_UPPER" == *"5090"* ]]; then
    TIPS+=("Tip (RTX 5090): try optional --drafter mxfp8 for higher tau on 1,792 GB/s GDDR7 (uses 5.16 GiB BF16 assistant on disk).")
  fi
elif (( 10#$GPU_MEM_MIB >= 22000 )); then
  PROFILE_NAME="24 GB Blackwell (sm_120)"
  AUTO_RUNG="3.5"
  AUTO_DRAFTER="nvfp4"
  AUTO_GRAPH_BUDGET="10"
  AUTO_MAX_CONCURRENCY="4"
  AUTO_CONTEXT="262144"
  KV_NOTE="auto-sized FP8 KV pool"
elif (( 10#$GPU_MEM_MIB >= 14500 )); then
  PROFILE_NAME="16 GB Blackwell (sm_120)"
  AUTO_RUNG="3.0"
  AUTO_DRAFTER="nvfp4"
  AUTO_PREFILL_CHUNK_SIZE="512"
  AUTO_SPECULATIVE_TOKEN_CAPACITY="64"
  AUTO_GRAPH_BUDGET="6"
  AUTO_MAX_CONCURRENCY="4"
  AUTO_CONTEXT="131072"
  AUTO_KV_CACHE_LIMIT="32768"
  KV_NOTE="capped at 32768 tokens (verified 15.553 GiB export peak, 15.029 GiB serve @ 32K / 14.928 GiB @ 16K)"
  TIPS+=("Tip (16 GB): pass --drafter off for plain EXL3 (--no-mtp, 13.793 GiB peak VRAM) or --kv-cache-limit 16384 for 14.928 GiB serving.")
else
  die "Insufficient VRAM on '${GPU_NAME}' (${GPU_MEM_MIB} MiB). Minimum supported is 14,500 MiB (16 GB Blackwell tier with 3.0 bpw + QAT W4A16_NVFP4 DFlash-2 or --drafter off)."
fi

# Apply user overrides.
RUNG="${USER_RUNG:-$AUTO_RUNG}"
DRAFTER="${USER_DRAFTER:-$AUTO_DRAFTER}"
CONTEXT="${USER_CONTEXT:-$AUTO_CONTEXT}"
MAX_CONCURRENCY="${USER_MAX_CONCURRENCY:-$AUTO_MAX_CONCURRENCY}"
PREFILL_CHUNK_SIZE="${USER_PREFILL_CHUNK_SIZE:-$AUTO_PREFILL_CHUNK_SIZE}"
SPECULATIVE_TOKEN_CAPACITY="${USER_SPECULATIVE_TOKEN_CAPACITY:-$AUTO_SPECULATIVE_TOKEN_CAPACITY}"
KV_DTYPE="$AUTO_KV_DTYPE"
if [[ "$USER_KV_CACHE_LIMIT_SET" -eq 1 ]]; then
  KV_CACHE_LIMIT="$USER_KV_CACHE_LIMIT"
else
  KV_CACHE_LIMIT="$AUTO_KV_CACHE_LIMIT"
fi
MEMORY_LIMIT="${USER_MEMORY_LIMIT:-$AUTO_MEMORY_LIMIT}"
PREFIX_CACHE_MEMORY="$USER_PREFIX_CACHE_MEMORY"
PREFIX_CACHE_DISK="$USER_PREFIX_CACHE_DISK"

DRAFT_TOKENS="$AUTO_DRAFT_TOKENS"
GRAPH_BUDGET="$AUTO_GRAPH_BUDGET"
if [[ "$DRAFTER" != "off" && -z "$GRAPH_BUDGET" ]]; then
  if (( 10#$GPU_MEM_MIB < 22000 )); then
    GRAPH_BUDGET="6"
  elif (( 10#$GPU_MEM_MIB < 28000 )); then
    GRAPH_BUDGET="10"
  else
    GRAPH_BUDGET="16"
  fi
fi

if [[ "$TWO_STAGE_LM_HEAD" -eq 1 && "$DRAFTER" == "off" ]]; then
  die "--two-stage-lm-head accelerates DFlash-2 draft shortlist selection and cannot be combined with --drafter off."
fi
if [[ "$TWO_STAGE_LM_HEAD" -eq 1 && 10#$GPU_MEM_MIB -lt 15360 ]]; then
  die "--two-stage-lm-head adds +158..+160 MiB serving VRAM and targets >= 16 GB (>= 15,360 MiB) single-GPU deployments (detected ${GPU_MEM_MIB} MiB)."
fi

# Resolve model and drafter repositories.
MODEL_REPO="${HF_TARGET_PREFIX}-${RUNG}bpw"
DRAFTER_REPO=""
DRAFTER_ONLINE_MXFP8=0
DRAFTER_DESC="off (--no-mtp)"
MIN_DISK_GB=25

case "$DRAFTER" in
  nvfp4)
    DRAFTER_REPO="$HF_NVFP4_DRAFTER"
    DRAFTER_ONLINE_MXFP8=0
    DRAFTER_DESC="nvfp4 (${HF_NVFP4_DRAFTER}, QAT W4A16_NVFP4)"
    MIN_DISK_GB=32
    ;;
  mxfp8)
    DRAFTER_REPO="$HF_BF16_DRAFTER"
    DRAFTER_ONLINE_MXFP8=1
    DRAFTER_DESC="mxfp8 (${HF_BF16_DRAFTER}, --online-mxfp8)"
    MIN_DISK_GB=32
    ;;
  bf16)
    DRAFTER_REPO="$HF_BF16_DRAFTER"
    DRAFTER_ONLINE_MXFP8=0
    DRAFTER_DESC="bf16 (${HF_BF16_DRAFTER})"
    MIN_DISK_GB=32
    ;;
  off)
    DRAFTER_REPO=""
    DRAFTER_ONLINE_MXFP8=0
    DRAFTER_DESC="off (--no-mtp)"
    MIN_DISK_GB=25
    ;;
esac

# Check prerequisites and free disk space.
MISSING_TOOLS=()
for tool in git uv cargo nvcc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    MISSING_TOOLS+=("$tool")
  fi
done

if command -v hf >/dev/null 2>&1; then
  HF_CMD=(hf)
  HF_TOOL_DESC="hf (on PATH)"
else
  HF_CMD=(uvx --from huggingface_hub hf)
  HF_TOOL_DESC="uvx --from huggingface_hub hf (fallback)"
fi

if [[ ${#MISSING_TOOLS[@]} -gt 0 ]]; then
  if [[ "$DRY_RUN" -eq 1 ]]; then
    warn "Missing tools on PATH (ignored in --dry-run): ${MISSING_TOOLS[*]}"
  else
    die "Missing required tools on PATH: ${MISSING_TOOLS[*]}. Install them and re-run."
  fi
fi

if command -v nvcc >/dev/null 2>&1; then
  NVCC_VER="$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | tail -n 1 || true)"
  if [[ -n "$NVCC_VER" ]]; then
    NVCC_MAJOR="${NVCC_VER%%.*}"
    if (( 10#$NVCC_MAJOR < 13 )); then
      if [[ "$DRY_RUN" -eq 1 ]]; then
        warn "Detected nvcc ${NVCC_VER}; CUDA 13.0+ is required (ignored in --dry-run)."
      else
        die "Detected nvcc ${NVCC_VER}; CUDA Toolkit 13.0+ is required."
      fi
    fi
  fi
fi

WORKDIR_ABS="$(resolve_path "$WORKDIR")"
DISK_CHECK_DIR="$WORKDIR_ABS"
while [[ ! -d "$DISK_CHECK_DIR" && "$DISK_CHECK_DIR" != "/" ]]; do
  DISK_CHECK_DIR="$(dirname "$DISK_CHECK_DIR")"
done
FREE_DISK_GB="$(df -Pk "$DISK_CHECK_DIR" | awk 'NR==2 {print int($4 / 1024 / 1024)}')"
if [[ -n "$FREE_DISK_GB" && "$FREE_DISK_GB" =~ ^[0-9]+$ ]]; then
  if (( 10#$FREE_DISK_GB < MIN_DISK_GB )); then
    if [[ "$DRY_RUN" -eq 1 ]]; then
      warn "Low free disk on ${DISK_CHECK_DIR}: ${FREE_DISK_GB} GiB free, recommend >= ${MIN_DISK_GB} GiB (ignored in --dry-run)."
    else
      die "Insufficient free disk space on ${DISK_CHECK_DIR}: ${FREE_DISK_GB} GiB free, need >= ${MIN_DISK_GB} GiB."
    fi
  fi
fi

# Paths inside workdir.
RECIPES_DIR="${WORKDIR_ABS}/hyperflare-recipes"
RUNTIME_DIR="${WORKDIR_ABS}/hyperflare-inference"
FLARE_BIN="${RUNTIME_DIR}/target/release/flare"
WEIGHTS_DIR="${WORKDIR_ABS}/weights"
MODEL_DIR="${WEIGHTS_DIR}/Muse-Glimmer-1.5-30B-EXL3-${RUNG}bpw"
ASSISTANT_DIR="${MODEL_DIR}/assistant"
ASSISTANT_STAMP="${ASSISTANT_DIR}/.muse_drafter_repo"
CORES_DIR="${WORKDIR_ABS}/cores"
LOGS_DIR="${WORKDIR_ABS}/logs"

# Build exact ignition export and flare run command arrays.
EXPORT_CMD=(
  env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  uv run --directory "$RECIPES_DIR" ignition export "$MODEL_DIR"
  --gpus "$GPU"
  --kv-cache-dtype "$KV_DTYPE"
)
if [[ -n "$PREFILL_CHUNK_SIZE" ]]; then
  EXPORT_CMD+=(--prefill-chunk-size "$PREFILL_CHUNK_SIZE")
fi
EXPORT_CMD+=(
  --max-concurrency "$MAX_CONCURRENCY"
  --context "$CONTEXT"
)
if [[ "$DRAFTER" == "off" ]]; then
  EXPORT_CMD+=(--no-mtp)
else
  EXPORT_CMD+=(
    --mtp-draft-tokens "$DRAFT_TOKENS"
    --no-mtp-adaptive-verification
  )
  if [[ -n "$SPECULATIVE_TOKEN_CAPACITY" ]]; then
    EXPORT_CMD+=(--speculative-token-capacity "$SPECULATIVE_TOKEN_CAPACITY")
  fi
  EXPORT_CMD+=(
    --speculative-graph-budget "$GRAPH_BUDGET"
  )
  if [[ "$DRAFTER_ONLINE_MXFP8" -eq 1 ]]; then
    EXPORT_CMD+=(--online-mxfp8)
  fi
  if [[ "$TWO_STAGE_LM_HEAD" -eq 1 ]]; then
    EXPORT_CMD+=(--two-stage-lm-head)
  fi
fi

build_run_cmd() {
  local target_core="$1"
  RUN_CMD=(
    "$FLARE_BIN" run "$target_core"
    --gpus "$GPU"
    --host "$HOST"
    --port "$PORT"
  )
  if [[ -n "$KV_CACHE_LIMIT" ]]; then
    RUN_CMD+=(--kv-cache-limit "$KV_CACHE_LIMIT")
  fi
  if [[ -n "$MEMORY_LIMIT" ]]; then
    RUN_CMD+=(--memory-limit "$MEMORY_LIMIT")
  fi
  if [[ -n "$PREFIX_CACHE_MEMORY" ]]; then
    RUN_CMD+=(--prefix-cache-memory "$PREFIX_CACHE_MEMORY")
  fi
  if [[ -n "$PREFIX_CACHE_DISK" ]]; then
    RUN_CMD+=(--prefix-cache-disk "$PREFIX_CACHE_DISK")
  fi
}

GPU_MEM_GIB="$(awk -v m="$GPU_MEM_MIB" 'BEGIN {printf "%.1f", m / 1024.0}')"
KV_LIMIT_DISPLAY="${KV_CACHE_LIMIT:-auto}"
if [[ -n "$MEMORY_LIMIT" ]]; then
  KV_LIMIT_DISPLAY="${KV_LIMIT_DISPLAY}, memory-limit=${MEMORY_LIMIT}"
fi
PREFIX_DISPLAY="default"
if [[ -n "$PREFIX_CACHE_MEMORY" || -n "$PREFIX_CACHE_DISK" ]]; then
  PREFIX_DISPLAY="mem=${PREFIX_CACHE_MEMORY:-default} disk=${PREFIX_CACHE_DISK:-default}"
fi

# Print summary banner.
printf '========================================================================\n'
printf 'Muse-Glimmer-1.5-30B EXL3 on NVIDIA Hyperflare\n'
printf '========================================================================\n'
printf 'Detected GPU     : [%s] %s (%s MiB / %s GiB, cc %s, %s)\n' "$GPU" "$GPU_NAME" "$GPU_MEM_MIB" "$GPU_MEM_GIB" "$GPU_CC" "$ARCH"
printf 'Selected profile : %s\n' "$PROFILE_NAME"
printf 'Target rung      : %s bpw (%s)\n' "$RUNG" "$MODEL_REPO"
printf 'DFlash-2 drafter : %s\n' "$DRAFTER_DESC"
if [[ "$TWO_STAGE_LM_HEAD" -eq 1 ]]; then
  printf 'Draft LM head    : zero-copy EXL3 two-stage shortlist (--two-stage-lm-head, +158..+160 MiB VRAM)\n'
fi
printf 'Context / Conc.  : %s tokens / max-concurrency %s\n' "$CONTEXT" "$MAX_CONCURRENCY"
printf 'KV cache         : dtype=%s, kv-cache-limit=%s (%s)\n' "$KV_DTYPE" "$KV_LIMIT_DISPLAY" "$KV_NOTE"
printf 'Prefix cache     : %s\n' "$PREFIX_DISPLAY"
printf 'HF downloader    : %s\n' "$HF_TOOL_DESC"
printf 'Pinned recipes   : %s (%s @ %s)\n' "$RECIPES_REPO" "$RECIPES_BRANCH" "$RECIPES_SHORT"
printf 'Pinned runtime   : %s (@ %s)\n' "$RUNTIME_REPO" "$RUNTIME_SHORT"
printf 'Workdir          : %s (free disk on %s: %s GiB, min %s GiB)\n' "$WORKDIR_ABS" "$DISK_CHECK_DIR" "${FREE_DISK_GB:-unknown}" "$MIN_DISK_GB"
printf 'OpenAI endpoint  : http://%s:%s/v1\n' "$HOST" "$PORT"
if [[ ${#TIPS[@]} -gt 0 ]]; then
  printf '%s\n' '------------------------------------------------------------------------'
  for tip in "${TIPS[@]}"; do
    printf '%s\n' "$tip"
  done
fi
printf '%s\n' '------------------------------------------------------------------------'
printf 'Planned commands:\n'
printf '  1. Download target  : %s\n' "$(format_cmd "${HF_CMD[@]}" download "$MODEL_REPO" --local-dir "$MODEL_DIR")"
if [[ -n "$DRAFTER_REPO" ]]; then
  printf '  2. Download drafter : %s\n' "$(format_cmd "${HF_CMD[@]}" download "$DRAFTER_REPO" --local-dir "$ASSISTANT_DIR")"
  printf '  3. Export core      : %s\n' "$(format_cmd "${EXPORT_CMD[@]}")"
  build_run_cmd "<EXPORTED_CORE_DIR>"
  if [[ "$EXPORT_ONLY" -eq 1 ]]; then
    printf '  4. Serve (--export-only set; will exit after export)\n'
  else
    printf '  4. Serve core       : %s\n' "$(format_cmd "${RUN_CMD[@]}")"
  fi
else
  printf '  2. Export core      : %s\n' "$(format_cmd "${EXPORT_CMD[@]}")"
  build_run_cmd "<EXPORTED_CORE_DIR>"
  if [[ "$EXPORT_ONLY" -eq 1 ]]; then
    printf '  3. Serve (--export-only set; will exit after export)\n'
  else
    printf '  3. Serve core       : %s\n' "$(format_cmd "${RUN_CMD[@]}")"
  fi
fi
printf '========================================================================\n'

if [[ "$DRY_RUN" -eq 1 ]]; then
  printf 'Dry run complete. No files were downloaded, built, or launched.\n'
  exit 0
fi

# Create workspace directories.
mkdir -p "$WEIGHTS_DIR" "$CORES_DIR" "$LOGS_DIR"

# 1. Clone / verify pinned hyperflare-recipes and sync Python env.
if [[ ! -d "$RECIPES_DIR/.git" ]]; then
  printf '==> Cloning %s (%s)...\n' "$RECIPES_REPO" "$RECIPES_BRANCH"
  git clone --branch "$RECIPES_BRANCH" "$RECIPES_REPO" "$RECIPES_DIR"
fi
CURRENT_RECIPES_COMMIT="$(git -C "$RECIPES_DIR" rev-parse HEAD)"
if [[ "$CURRENT_RECIPES_COMMIT" != "$RECIPES_COMMIT" ]]; then
  printf '==> Checking out pinned recipes commit %s...\n' "$RECIPES_SHORT"
  git -C "$RECIPES_DIR" fetch origin "$RECIPES_BRANCH"
  git -C "$RECIPES_DIR" checkout --detach "$RECIPES_COMMIT"
  CURRENT_RECIPES_COMMIT="$(git -C "$RECIPES_DIR" rev-parse HEAD)"
fi
[[ "$CURRENT_RECIPES_COMMIT" == "$RECIPES_COMMIT" ]] || die "hyperflare-recipes commit mismatch: got ${CURRENT_RECIPES_COMMIT}, expected ${RECIPES_COMMIT}."
printf '==> Syncing Python environment in %s...\n' "$RECIPES_DIR"
(cd "$RECIPES_DIR" && uv sync)

# 2. Clone / verify pinned hyperflare-inference and build flare CLI.
if [[ ! -d "$RUNTIME_DIR/.git" ]]; then
  printf '==> Cloning %s...\n' "$RUNTIME_REPO"
  git clone "$RUNTIME_REPO" "$RUNTIME_DIR"
fi
CURRENT_RUNTIME_COMMIT="$(git -C "$RUNTIME_DIR" rev-parse HEAD)"
if [[ "$CURRENT_RUNTIME_COMMIT" != "$RUNTIME_COMMIT" ]]; then
  printf '==> Checking out pinned runtime commit %s...\n' "$RUNTIME_SHORT"
  git -C "$RUNTIME_DIR" fetch origin
  git -C "$RUNTIME_DIR" checkout --detach "$RUNTIME_COMMIT"
  CURRENT_RUNTIME_COMMIT="$(git -C "$RUNTIME_DIR" rev-parse HEAD)"
fi
[[ "$CURRENT_RUNTIME_COMMIT" == "$RUNTIME_COMMIT" ]] || die "hyperflare-inference commit mismatch: got ${CURRENT_RUNTIME_COMMIT}, expected ${RUNTIME_COMMIT}."

RUNTIME_BUILD_STAMP="${RUNTIME_DIR}/.muse_built_commit"
NEED_BUILD=1
if [[ -x "$FLARE_BIN" && -f "$RUNTIME_BUILD_STAMP" ]]; then
  if [[ "$(tr -d '\r\n' < "$RUNTIME_BUILD_STAMP")" == "$RUNTIME_COMMIT" ]]; then
    NEED_BUILD=0
  fi
fi
if [[ "$NEED_BUILD" -eq 1 ]]; then
  printf '==> Building flare-cli (%s)...\n' "$RUNTIME_SHORT"
  (cd "$RUNTIME_DIR" && cargo build --release -p flare-cli)
  printf '%s\n' "$RUNTIME_COMMIT" > "$RUNTIME_BUILD_STAMP"
else
  printf '==> Reusing built flare-cli (%s)\n' "$FLARE_BIN"
fi

# 3. Download target weights (idempotent).
if [[ -f "$MODEL_DIR/config.json" ]]; then
  printf '==> Reusing existing target weights at %s\n' "$MODEL_DIR"
else
  printf '==> Downloading %s to %s...\n' "$MODEL_REPO" "$MODEL_DIR"
  "${HF_CMD[@]}" download "$MODEL_REPO" --local-dir "$MODEL_DIR"
fi

# 4. Download DFlash-2 assistant if enabled (idempotent with repo stamp check).
if [[ -n "$DRAFTER_REPO" ]]; then
  NEED_DRAFTER_DL=1
  if [[ -f "$ASSISTANT_DIR/config.json" ]]; then
    if [[ -f "$ASSISTANT_STAMP" ]]; then
      EXISTING_DRAFTER_REPO="$(tr -d '\r\n' < "$ASSISTANT_STAMP")"
      if [[ "$EXISTING_DRAFTER_REPO" == "$DRAFTER_REPO" ]]; then
        NEED_DRAFTER_DL=0
      fi
    else
      NEED_DRAFTER_DL=0
      warn "Reusing pre-existing assistant directory at ${ASSISTANT_DIR} (no stamp file found)."
    fi
  fi
  if [[ "$NEED_DRAFTER_DL" -eq 1 ]]; then
    printf '==> Downloading DFlash-2 assistant %s to %s...\n' "$DRAFTER_REPO" "$ASSISTANT_DIR"
    mkdir -p "$ASSISTANT_DIR"
    "${HF_CMD[@]}" download "$DRAFTER_REPO" --local-dir "$ASSISTANT_DIR"
    printf '%s\n' "$DRAFTER_REPO" > "$ASSISTANT_STAMP"
  else
    printf '==> Reusing existing DFlash-2 assistant at %s\n' "$ASSISTANT_DIR"
  fi
fi

# 5. Reuse exported core via profile stamp file or run ignition export.
PROFILE_KEY="rung=${RUNG}|drafter=${DRAFTER}|two_stage_lm_head=${TWO_STAGE_LM_HEAD}|context=${CONTEXT}|max_concurrency=${MAX_CONCURRENCY}|prefill_chunk=${PREFILL_CHUNK_SIZE}|spec_tok_cap=${SPECULATIVE_TOKEN_CAPACITY}|kv_dtype=${KV_DTYPE}|graph_budget=${GRAPH_BUDGET}|draft_tokens=${DRAFT_TOKENS}|gpu=${GPU}|gpu_cc=${GPU_CC}|recipes=${RECIPES_COMMIT}|runtime=${RUNTIME_COMMIT}"
PROFILE_HASH="$(compute_hash "$PROFILE_KEY")"
STAMP_FILE="${CORES_DIR}/${PROFILE_HASH}.core_path"
CORE_DIR=""

if [[ -f "$STAMP_FILE" ]]; then
  CANDIDATE_CORE="$(tr -d '\r\n' < "$STAMP_FILE")"
  if [[ -n "$CANDIDATE_CORE" && -d "$CANDIDATE_CORE" ]]; then
    CORE_DIR="$CANDIDATE_CORE"
    printf '==> Reusing exported Helios core (%s): %s\n' "$PROFILE_HASH" "$CORE_DIR"
  fi
fi

if [[ -z "$CORE_DIR" ]]; then
  LOG_FILE="${LOGS_DIR}/export-${PROFILE_HASH}.log"
  printf '==> Exporting Helios core (log: %s)...\n' "$LOG_FILE"
  "${EXPORT_CMD[@]}" 2>&1 | tee "$LOG_FILE"
  CORE_DIR="$(sed -n 's/^.*Exported cache entry:[[:space:]]*//p' "$LOG_FILE" | tail -n 1 | tr -d '\r')"
  if [[ -z "$CORE_DIR" || ! -d "$CORE_DIR" ]]; then
    die "Failed to parse a valid exported core directory from 'Exported cache entry:' in ${LOG_FILE}."
  fi
  printf '%s\n' "$CORE_DIR" > "$STAMP_FILE"
  printf '==> Saved exported core path: %s\n' "$CORE_DIR"
fi

if [[ "$EXPORT_ONLY" -eq 1 ]]; then
  printf 'Export complete: %s\n' "$CORE_DIR"
  exit 0
fi

# 6. Serve the exported Helios core.
build_run_cmd "$CORE_DIR"
printf '==> Starting OpenAI-compatible server at http://%s:%s/v1\n' "$HOST" "$PORT"
printf '==> Exec: %s\n' "$(format_cmd "${RUN_CMD[@]}")"
exec "${RUN_CMD[@]}"
