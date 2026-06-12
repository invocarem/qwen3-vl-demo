#!/usr/bin/env bash
# DGX Spark (GB10) unified-memory report.
#
# nvidia-smi cannot show total GPU VRAM on Spark (unified memory → "Not Supported").
# docker stats only counts cgroup RSS and misses most vLLM/CUDA allocations.
#
# This script combines:
#   - /proc/meminfo  → real pool headroom (MemAvailable)
#   - nvidia-smi --query-compute-apps → per-process CUDA allocations (best per-app view)
#   - docker top     → map vLLM worker PIDs to container names
#
# Usage:
#   ./scripts/spark-mem.sh
#   ./scripts/spark-mem.sh --cuda    # also run PyTorch cuda.mem_get_info (needs project venv)
#   ./scripts/spark-mem.sh --json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

USE_CUDA=0
JSON=0
for arg in "$@"; do
  case "$arg" in
    --cuda) USE_CUDA=1 ;;
    --json) JSON=1 ;;
    -h|--help)
      sed -n '2,14p' "$0" | sed 's/^# \?//'
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (try --help)" >&2
      exit 1
      ;;
  esac
done

kib_to_gib() {
  awk -v kib="$1" 'BEGIN { printf "%.1f", kib / 1024 / 1024 }'
}

mib_to_gib() {
  awk -v mib="$1" 'BEGIN { printf "%.1f", mib / 1024 }'
}

read_meminfo() {
  local key="$1"
  awk -v k="$key" '$1 == k ":" { print $2; exit }' /proc/meminfo
}

# Classify a compute process by comm / cmdline / docker membership.
classify_process() {
  local pid="$1"
  local comm="$2"
  local docker_name=""

  if command -v docker >/dev/null 2>&1; then
    while IFS= read -r cname; do
      [[ -z "$cname" ]] && continue
      if docker top "$cname" -o pid 2>/dev/null | tail -n +2 | grep -qx "$pid"; then
        docker_name="$cname"
        break
      fi
    done < <(docker ps --format '{{.Names}}' 2>/dev/null || true)
  fi

  case "$comm" in
    *VLLM::Worker*)
      if [[ -n "$docker_name" ]]; then
        printf 'DeepSeek/vLLM (%s)' "$docker_name"
      else
        printf 'DeepSeek/vLLM'
      fi
      ;;
    *VLLM::Engine*)
      printf 'vLLM engine (orchestrator)'
      ;;
    *vllm*)
      printf 'vLLM parent'
      ;;
    *qwen3-vl*|*qwen3_vl*)
      printf 'Qwen3-VL'
      ;;
    *python*)
      if [[ -n "$docker_name" ]]; then
        printf 'python in %s' "$docker_name"
      else
        printf 'python (host)'
      fi
      ;;
    *)
      if [[ -n "$docker_name" ]]; then
        printf '%s in %s' "$comm" "$docker_name"
      else
        printf '%s' "$comm"
      fi
      ;;
  esac
}

MEM_TOTAL_KIB="$(read_meminfo MemTotal)"
MEM_AVAIL_KIB="$(read_meminfo MemAvailable)"
MEM_FREE_KIB="$(read_meminfo MemFree)"
SWAP_TOTAL_KIB="$(read_meminfo SwapTotal)"
SWAP_FREE_KIB="$(read_meminfo SwapFree)"

MEM_TOTAL_GIB="$(kib_to_gib "$MEM_TOTAL_KIB")"
MEM_AVAIL_GIB="$(kib_to_gib "$MEM_AVAIL_KIB")"
MEM_USED_GIB="$(awk -v t="$MEM_TOTAL_KIB" -v a="$MEM_AVAIL_KIB" 'BEGIN { printf "%.1f", (t - a) / 1024 / 1024 }')"
SWAP_USED_GIB="$(awk -v t="$SWAP_TOTAL_KIB" -v f="$SWAP_FREE_KIB" 'BEGIN { if (t > 0) printf "%.1f", (t - f) / 1024 / 1024; else print "0.0" }')"

# nvidia-smi compute-apps: per-process CUDA memory (works on Spark; GPU total bar does not).
declare -a GPU_PIDS GPU_COMMS GPU_MIB GPU_LABELS
GPU_SUM_MIB=0

if command -v nvidia-smi >/dev/null 2>&1; then
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    pid="$(echo "$line" | awk -F', ' '{gsub(/^ +| +$/, "", $1); print $1}')"
    comm="$(echo "$line" | awk -F', ' '{gsub(/^ +| +$/, "", $2); print $2}')"
    mib="$(echo "$line" | awk -F', ' '{gsub(/ MiB$/, "", $3); gsub(/^ +| +$/, "", $3); print $3}')"
    [[ "$pid" =~ ^[0-9]+$ ]] || continue
    [[ "$mib" =~ ^[0-9]+$ ]] || continue
    label="$(classify_process "$pid" "$comm")"
    GPU_PIDS+=("$pid")
    GPU_COMMS+=("$comm")
    GPU_MIB+=("$mib")
    GPU_LABELS+=("$label")
    GPU_SUM_MIB=$((GPU_SUM_MIB + mib))
  done < <(nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>/dev/null || true)
fi

GPU_SUM_GIB="$(mib_to_gib "$GPU_SUM_MIB")"
OTHER_GIB="$(awk -v used="$MEM_USED_GIB" -v gpu="$GPU_SUM_GIB" 'BEGIN { printf "%.1f", used - gpu }')"

CUDA_FREE_GIB=""
CUDA_TOTAL_GIB=""
if [[ "$USE_CUDA" -eq 1 ]]; then
  if [[ -d "${PROJECT_DIR}/.venv" ]]; then
    _cuda_out="$(
      cd "$PROJECT_DIR" && uv run python -c "
import torch
if torch.cuda.is_available():
    f, t = torch.cuda.mem_get_info(0)
    print(f'{f / 2**30:.1f} {t / 2**30:.1f}')
else:
    print('NA NA')
" 2>/dev/null || echo "NA NA"
    )"
    read -r CUDA_FREE_GIB CUDA_TOTAL_GIB <<< "$_cuda_out"
  else
    CUDA_FREE_GIB="NA"
    CUDA_TOTAL_GIB="NA"
  fi
fi

# Headroom hints for Qwen alongside DeepSeek.
if awk -v a="$MEM_AVAIL_GIB" 'BEGIN { exit !(a >= 12) }'; then
  QWEN_HINT="OK for Qwen3-VL-8B (4-bit)"
elif awk -v a="$MEM_AVAIL_GIB" 'BEGIN { exit !(a >= 8) }'; then
  QWEN_HINT="Tight — Qwen3-VL-8B may OOM at load; 4B 4-bit safer"
else
  QWEN_HINT="Low — use Qwen3-VL-4B 4-bit or lower DeepSeek gpu_memory_utilization"
fi

if [[ "$JSON" -eq 1 ]]; then
  printf '{'
  printf '"hostname":"%s",' "$(hostname)"
  printf '"mem_total_gib":%s,' "$MEM_TOTAL_GIB"
  printf '"mem_available_gib":%s,' "$MEM_AVAIL_GIB"
  printf '"mem_used_gib":%s,' "$MEM_USED_GIB"
  printf '"swap_used_gib":%s,' "$SWAP_USED_GIB"
  printf '"gpu_compute_sum_gib":%s,' "$GPU_SUM_GIB"
  printf '"other_used_gib":%s,' "$OTHER_GIB"
  printf '"qwen_hint":"%s",' "$QWEN_HINT"
  printf '"processes":['
  first=1
  for i in "${!GPU_PIDS[@]}"; do
    [[ $first -eq 1 ]] && first=0 || printf ','
    printf '{"pid":%s,"comm":"%s","mib":%s,"gib":%s,"label":"%s"}' \
      "${GPU_PIDS[$i]}" "${GPU_COMMS[$i]}" "${GPU_MIB[$i]}" \
      "$(mib_to_gib "${GPU_MIB[$i]}")" "${GPU_LABELS[$i]}"
  done
  printf ']}'
  exit 0
fi

HOST="$(hostname)"
LINE="================================================================"

printf '%s\n' "$LINE"
printf 'DGX Spark memory report — %s\n' "$HOST"
printf '%s\n\n' "$LINE"

printf 'UNIFIED MEMORY POOL (use this on Spark — not nvidia-smi totals)\n'
printf '  Total:      %6s GiB\n' "$MEM_TOTAL_GIB"
printf '  Available:  %6s GiB  ← headroom for new workloads\n' "$MEM_AVAIL_GIB"
printf '  Used (est): %6s GiB  (= total − available)\n' "$MEM_USED_GIB"
printf '  Swap used:  %6s GiB\n\n' "$SWAP_USED_GIB"

printf 'CUDA COMPUTE PROCESSES (nvidia-smi --query-compute-apps)\n'
printf '  Per-process MiB is the best Spark-native breakdown for DeepSeek/Qwen.\n'
printf '  GPU header "Not Supported" is expected on GB10 unified memory.\n\n'

if [[ ${#GPU_PIDS[@]} -eq 0 ]]; then
  printf '  (no compute processes reported)\n\n'
else
  printf '  %-8s  %8s  %8s  %s\n' "PID" "MiB" "GiB" "Service"
  printf '  %-8s  %8s  %8s  %s\n' "--------" "--------" "--------" "------------------------------"
  for i in "${!GPU_PIDS[@]}"; do
    printf '  %-8s  %8s  %8s  %s\n' \
      "${GPU_PIDS[$i]}" \
      "${GPU_MIB[$i]}" \
      "$(mib_to_gib "${GPU_MIB[$i]}")" \
      "${GPU_LABELS[$i]}"
  done
  printf '\n  CUDA-reported compute total: %s GiB (%s MiB)\n' "$GPU_SUM_GIB" "$GPU_SUM_MIB"
  printf '  Other (OS, page cache, non-CUDA): ~%s GiB\n\n' "$OTHER_GIB"
fi

if command -v docker >/dev/null 2>&1; then
  printf 'DOCKER (cgroup RSS — NOT reliable for vLLM on Spark)\n'
  while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    printf '  %s\n' "$line"
  done < <(docker stats --no-stream --format '  {{.Name}}: {{.MemUsage}} ({{.MemPerc}})' 2>/dev/null | grep -i vllm || true)
  printf '  ↑ Ignore these for vLLM sizing; use CUDA compute table above.\n\n'
fi

if [[ "$USE_CUDA" -eq 1 && -n "$CUDA_FREE_GIB" && "$CUDA_FREE_GIB" != "NA" ]]; then
  printf 'PYTORCH CUDA VIEW (optional — same unified pool)\n'
  printf '  Free:  %s GiB\n' "$CUDA_FREE_GIB"
  printf '  Total: %s GiB\n\n' "$CUDA_TOTAL_GIB"
fi

printf 'QWEN HEADROOM: %s\n\n' "$QWEN_HINT"

printf 'NOTES\n'
printf '  • free -h "available" ≈ MemAvailable above — primary gauge on Spark.\n'
printf '  • DeepSeek size ≈ VLLM::Worker row in the CUDA table (~85–95 GiB at util 0.76–0.83).\n'
printf '  • vLLM startup log: "Model loading took X GiB" + "Available KV cache memory".\n'
printf '  • DGX Dashboard: https://localhost:11000\n'
printf '%s\n' "$LINE"
