#!/usr/bin/env bash
# nvmap-preflight.sh - Pre-launch unified memory & nvmap page-pool reclamation for NVIDIA Orin.
#
# On Jetson / DRIVE Orin (unified memory), exiting GPU processes may leave pages pinned
# in the Tegra nvmap page pool for tens of seconds. `MemAvailable` can appear sufficient
# while `/sys/kernel/debug/nvmap/iovmm/free_size` is still too low for `ninfer-serve`.
#
# Usage:
#   nvmap-preflight.sh [NEED_GIB] [--no-kill]
#   nvmap-preflight.sh 26            # Wait until nvmap free_size >= 26 GiB (default)
#   nvmap-preflight.sh 26 --no-kill  # Reclaim and wait without killing residual processes
set -u

NEED_GIB="${1:-26}"
NO_KILL=0
[ "${2:-}" = "--no-kill" ] && NO_KILL=1

NVMAP_FREE="/sys/kernel/debug/nvmap/iovmm/free_size"

nvmap_gib() {
  local v
  v=$(cat "$NVMAP_FREE" 2>/dev/null | grep -oE '[0-9]+' | head -1)
  [ -z "$v" ] && { echo 0; return; }
  awk -v b="$v" 'BEGIN{printf "%.1f", b/1073741824}'
}

echo "[preflight] Target nvmap free >= ${NEED_GIB} GiB"

if [ "$NO_KILL" = "0" ]; then
  for pat in 'ninfer-serve' 'ninfer-multicall'; do
    pids=$(ps -eo pid,args 2>/dev/null | awk -v p="$pat" '$0 ~ p && $0 !~ /awk|nvmap-preflight/ {print $1}')
    if [ -n "$pids" ]; then
      echo "[preflight] Cleaning up residual processes matching '$pat': $pids"
      # shellcheck disable=SC2086
      kill -9 $pids 2>/dev/null || true
    fi
  done
  sleep 2
fi

sync
echo 1 > /sys/module/nvmap/parameters/shrink_page_pools 2>/dev/null || true
echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true

if [ ! -r "$NVMAP_FREE" ]; then
  echo "[preflight] $NVMAP_FREE unavailable; shrink_page_pools + drop_caches applied."
  exit 0
fi

# Poll up to ~180 seconds (20 x 3s + 40 x 6s)
for i in $(seq 1 60); do
  cur=$(nvmap_gib)
  ok=$(awk -v a="$cur" -v b="$NEED_GIB" 'BEGIN{print (a>=b)?1:0}')
  if [ "$ok" = "1" ]; then
    echo "[preflight] OK: nvmap=${cur} GiB (${i} probes)"
    exit 0
  fi
  if [ "$i" -le 20 ]; then sleep 3; else sleep 6; fi
done

cur=$(nvmap_gib)
echo "[preflight] ERROR: timeout with nvmap=${cur} GiB < required ${NEED_GIB} GiB" >&2
exit 1
