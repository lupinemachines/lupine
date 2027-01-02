#!/usr/bin/env bash
# End-to-end multi-session GPU quota isolation stress test.
# Starts lupine_driver_server with per-identity quotas, runs session-a
# (GPU memory, VMM map-then-release, host staging, handles, callbacks),
# session-lanes-async (async + cross-thread sync over max_lanes),
# session-lanes-big (80 MiB payload over max_lanes), and session-req (bulk copy
# over max_outstanding_requests) concurrently with session-b (continuous GPU
# kernels + large allocs), SIGKILLs the server connection child for
# session-crash to verify parent reaper cleanup, and checks /metrics.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$repo_root/build}"
PORT="${LUPINE_TEST_PORT:-${LUPINE_QUOTA_TEST_PORT:-15542}}"
WORK_DIR="${WORK_DIR:-/tmp/lupine-agent-299}"
mkdir -p "$WORK_DIR"

SERVER_BIN="$BUILD_DIR/lupine_driver_server"
CLIENT_LIB="$BUILD_DIR/libcuda.so.1"
TEST_BIN="$WORK_DIR/quota_isolation_workload"

if [[ ! -x "$SERVER_BIN" || ! -f "$CLIENT_LIB" ]]; then
  echo "missing built server or client in $BUILD_DIR" >&2
  exit 1
fi

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
if [[ ! -x "$NVCC" ]]; then
  NVCC="$(command -v nvcc)"
fi

echo "Building quota_isolation_workload..."
"$NVCC" -std=c++17 -O2 -arch=native --cudart=shared "$repo_root/test/quota_isolation_workload.cu" -o "$TEST_BIN" -lcuda -L/usr/local/cuda/lib64/stubs

QUOTA_CONF="$WORK_DIR/quotas.conf"
cat > "$QUOTA_CONF" <<'EOF'
[default]
gpu_memory_bytes = 256MiB
host_staging_bytes = 64MiB
max_handles = 128
max_lanes = 16
max_callbacks = 32
max_sidecar_objects = 128
max_outstanding_requests = 16

[identity:session-a]
gpu_memory_bytes = 32MiB
host_staging_bytes = 16MiB
max_handles = 12
max_lanes = 4
max_callbacks = 2
max_outstanding_requests = 8

[identity:session-b]
gpu_memory_bytes = 128MiB
host_staging_bytes = 64MiB
max_handles = 64
max_lanes = 16
max_callbacks = 16
max_outstanding_requests = 16

[identity:session-lanes-*]
gpu_memory_bytes = 128MiB
max_lanes = 2

[identity:session-crash]
gpu_memory_bytes = 32MiB

[identity:session-req]
max_lanes = 8
max_outstanding_requests = 1
EOF

SERVER_LOG="$WORK_DIR/server.log"
SERVER_PID=""
CRASH_CLIENT_PID=""

cleanup() {
  if [[ -n "$CRASH_CLIENT_PID" ]]; then
    kill -9 "$CRASH_CLIENT_PID" 2>/dev/null || true
    wait "$CRASH_CLIENT_PID" 2>/dev/null || true
  fi
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

LUPINE_PORT="$PORT" "$SERVER_BIN" --quota-config "$QUOTA_CONF" >"$SERVER_LOG" 2>&1 &
SERVER_PID=$!

for _ in $(seq 1 50); do
  if curl -fsS "http://127.0.0.1:${PORT}/metrics" >/dev/null 2>&1; then
    break
  fi
  sleep 0.1
done

if ! curl -fsS "http://127.0.0.1:${PORT}/metrics" | grep -q "lupine_quota_enabled 1"; then
  echo "Server /metrics did not report lupine_quota_enabled 1" >&2
  cat "$SERVER_LOG" >&2
  exit 1
fi

CLIENT_ENV=(
  "LUPINE_SERVER=127.0.0.1:${PORT}"
  "LUPINE_REAL_LIBCUDA=/nonexistent"
  "LD_LIBRARY_PATH=${BUILD_DIR}:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
  "LD_PRELOAD=${CLIENT_LIB}"
)

echo "Starting crash-cleanup session (session-crash)..."
READY_FILE="$WORK_DIR/crash_ready"
rm -f "$READY_FILE"
env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-crash" \
  "$TEST_BIN" session-crash "$READY_FILE" &
CRASH_CLIENT_PID=$!

for _ in $(seq 1 100); do
  [[ -f "$READY_FILE" ]] && break
  sleep 0.1
done
if [[ ! -f "$READY_FILE" ]]; then
  echo "session-crash failed to reach ready state" >&2
  cat "$SERVER_LOG" >&2
  exit 1
fi

METRICS_LIVE="$(curl -fsS "http://127.0.0.1:${PORT}/metrics")"
echo "$METRICS_LIVE" | grep -q 'lupine_quota_usage{identity="session-crash".*quota="gpu_memory_bytes"} 25165824'
CRASH_SERVER_CHILD_PID="$(echo "$METRICS_LIVE" | sed -n 's/^lupine_quota_usage{identity="session-crash",server_pid="\([0-9]*\)".*quota="gpu_memory_bytes"} .*/\1/p' | head -n 1)"
if [[ -z "$CRASH_SERVER_CHILD_PID" || "$CRASH_SERVER_CHILD_PID" == "$SERVER_PID" ]]; then
  echo "FAIL: could not resolve forked server child PID for session-crash" >&2
  echo "$METRICS_LIVE" >&2
  exit 1
fi

echo "Running session-a, session-lanes-async, session-lanes-big, session-req, and session-b concurrently..."
env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-b" \
  timeout 60 "$TEST_BIN" session-b 50 &
PID_B=$!

env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-a" \
  timeout 60 "$TEST_BIN" session-a &
PID_A=$!

env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-lanes-async" \
  timeout 30 "$TEST_BIN" session-lanes-async &
PID_LANES_ASYNC=$!

env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-lanes-big" \
  timeout 30 "$TEST_BIN" session-lanes-big &
PID_LANES_BIG=$!

env "${CLIENT_ENV[@]}" LUPINE_WORKLOAD_ID="session-req" \
  timeout 30 "$TEST_BIN" session-req &
PID_REQ=$!

# SIGKILL the forked server connection child itself (not just the client) to
# exercise the production parent waitpid -> lupine_quota_unregister_pid path.
sleep 0.3
echo "SIGKILLing server connection child PID=$CRASH_SERVER_CHILD_PID for session-crash..."
kill -9 "$CRASH_SERVER_CHILD_PID" 2>/dev/null || true
kill -9 "$CRASH_CLIENT_PID" 2>/dev/null || true
wait "$CRASH_CLIENT_PID" 2>/dev/null || true
CRASH_CLIENT_PID=""

wait "$PID_A"
wait "$PID_LANES_ASYNC"
wait "$PID_LANES_BIG"
wait "$PID_REQ"
wait "$PID_B"

for _ in $(seq 1 40); do
  METRICS_AFTER="$(curl -fsS "http://127.0.0.1:${PORT}/metrics")"
  if ! echo "$METRICS_AFTER" | grep -q '^lupine_quota_usage{'; then
    break
  fi
  sleep 0.1
done

METRICS_AFTER="$(curl -fsS "http://127.0.0.1:${PORT}/metrics")"
echo "--- Post-run quota metrics ---"
echo "$METRICS_AFTER" | grep '^lupine_quota_' || true

if echo "$METRICS_AFTER" | grep -q '^lupine_quota_usage{'; then
  echo "FAIL: leaked active lupine_quota_usage after all clients exited" >&2
  exit 1
fi

for q in gpu_memory_bytes host_staging_bytes handles callbacks; do
  if ! echo "$METRICS_AFTER" | grep -Eq "^lupine_quota_session_rejected_total\{identity=\"session-a\",quota=\"${q}\"\} [1-9]"; then
    echo "FAIL: missing session-a rejection counter for quota=${q}" >&2
    exit 1
  fi
done
for id in session-lanes-async session-lanes-big; do
  if ! echo "$METRICS_AFTER" | grep -Eq "^lupine_quota_session_rejected_total\{identity=\"${id}\",quota=\"lanes\"\} [1-9]"; then
    echo "FAIL: missing ${id} rejection counter for quota=lanes" >&2
    exit 1
  fi
done
if ! echo "$METRICS_AFTER" | grep -Eq '^lupine_quota_session_rejected_total\{identity="session-crash",quota="gpu_memory_bytes"\} [1-9]'; then
  echo "FAIL: missing session-crash rejection counter after server child SIGKILL" >&2
  exit 1
fi
if ! echo "$METRICS_AFTER" | grep -Eq '^lupine_quota_session_rejected_total\{identity="session-req",quota="outstanding_requests"\} [1-9]'; then
  echo "FAIL: missing session-req rejection counter for outstanding_requests" >&2
  exit 1
fi
if echo "$METRICS_AFTER" | grep -q 'identity="session-b"'; then
  echo "FAIL: session-b should have zero rejections and zero leaked usage" >&2
  exit 1
fi

echo "quota_isolation_stress_test: PASS"
