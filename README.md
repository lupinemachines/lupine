# LUPINE: GPU-over-IP

LUPINE (formerly SCUDA) is a GPU over IP bridge allowing GPUs on remote machines
to be attached to CPU-only machines.

## Quick Start

Use the published GHCR images. The examples below pin CUDA 13.3.1 on
Ubuntu 24.04; other published tags use the same
`cuda-<cuda-version>-ubuntu<ubuntu-version>` format.

Run the server on the GPU machine:

```bash
docker run --rm --gpus all -p 14833:14833 \
  ghcr.io/lupinemachines/lupine-server:cuda-13.3.1-ubuntu24.04
```

Run the client pointing at that server:

```bash
docker run --rm -it \
  -e LUPINE_SERVER=<server>:14833 \
  ghcr.io/lupinemachines/lupine-client:cuda-13.3.1-ubuntu24.04 \
  nvidia-smi
```

Example output from a real run against a remote RTX 4090:

```text
Mon May 18 15:40:46 2026
+---------------------------------------------------------------------------------------+
| NVIDIA-SMI 535.288.01             Driver Version: 590.48.01    CUDA Version: 13.1     |
|-----------------------------------------+----------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |         Memory-Usage | GPU-Util  Compute M. |
|                                         |                      |               MIG M. |
|=========================================+======================+======================|
|   0  NVIDIA GeForce RTX 4090        On  | 00000000:01:00.0  On |                  Off |
| 30%   52C    P8              22W / 450W |      8MiB / 24564MiB |      0%      Default |
|                                         |                      |                  N/A |
+-----------------------------------------+----------------------+----------------------+

+---------------------------------------------------------------------------------------+
| Processes:                                                                            |
|  GPU   GI   CI        PID   Type   Process name                            GPU Memory |
|        ID   ID                                                             Usage      |
|=======================================================================================|
|  No running processes found                                                           |
+---------------------------------------------------------------------------------------+
```

Inside the client container, `LD_LIBRARY_PATH=/opt/lupine/lib` is already set,
so CUDA driver users pick up the LUPINE `libcuda.so.1` shim and NVML users such
as `nvidia-smi` pick up the LUPINE `libnvidia-ml.so.1` shim automatically.

## Prometheus Metrics

Linux servers built with CUDA and NVML expose Prometheus metrics on the RPC
port without monitoring-specific configuration:

```bash
curl http://<server>:14833/metrics
```

The endpoint reports host GPU memory capacity, memory use and utilization,
plus memory and utilization for each connected client process. It also exports
the mapping between client identity, the Lupine connection child, and the host
PID reported by NVML. Values are collected when `/metrics` is requested, so
the server does no background NVML polling.

## Per-Session Resource Quotas

Servers can enforce per-session resource limits so a single client cannot
exhaust GPU memory, host staging memory, handles, RPC lanes, callbacks, sidecar
objects, or concurrent in-flight requests for the entire host. All limits
default to unlimited (`0`) with negligible fast-path overhead when unconfigured.

### Configuration

Limits can be configured with environment variables, a config file, CLI flags,
or a combination of all three. Byte limits accept integer bytes or binary
suffixes (`K`/`KiB`, `M`/`MiB`, `G`/`GiB`, `T`/`TiB`); `0` or `unlimited`
disables a limit.

Global default environment variables and CLI flags:

| Quota | Environment variable | CLI flag |
|---|---|---|
| GPU device & managed memory | `LUPINE_QUOTA_GPU_MEMORY_BYTES` | `--quota-gpu-memory-bytes` |
| Host pinned & staging memory | `LUPINE_QUOTA_HOST_STAGING_BYTES` | `--quota-host-staging-bytes` |
| Tracked CUDA handles | `LUPINE_QUOTA_MAX_HANDLES` | `--quota-max-handles` |
| Active RPC lanes | `LUPINE_QUOTA_MAX_LANES` | `--quota-max-lanes` |
| Pending / registered callbacks | `LUPINE_QUOTA_MAX_CALLBACKS` | `--quota-max-callbacks` |
| Sidecar objects (ioctl fds, shared host mappings) | `LUPINE_QUOTA_MAX_SIDECAR_OBJECTS` | `--quota-max-sidecar-objects` |
| Concurrent in-flight RPC requests | `LUPINE_QUOTA_MAX_OUTSTANDING_REQUESTS` | `--quota-max-outstanding-requests` |

Per-identity / per-workload-id overrides match the session's
`x-lupine-workload-id` header (set by `LUPINE_WORKLOAD_ID` or
`LUPINE_SERVER=<host>#<workload-id>`). Provide overrides through a config file
(`LUPINE_QUOTA_CONFIG` or `--quota-config`), the `LUPINE_QUOTA_OVERRIDES`
environment variable, or repeatable `--quota-override` CLI flags:

```ini
# quotas.conf
[default]
gpu_memory_bytes = 2GiB
host_staging_bytes = 256MiB
max_handles = 4096
max_lanes = 64
max_callbacks = 128
max_sidecar_objects = 512
max_outstanding_requests = 128

[identity:team-a:*]
gpu_memory_bytes = 512MiB
max_handles = 256

[identity:team-a:worker-0]
gpu_memory_bytes = 1GiB
max_lanes = unlimited
```

Inline override syntax separates rules with `;` and fields with `,`:

```bash
LUPINE_QUOTA_OVERRIDES="identity=job-123:worker-0,gpu_memory_bytes=512MiB,max_handles=256;identity=team-b:*,max_lanes=16" \
  ./build/lupine_driver_server
```

Precedence:
1. Global defaults: config file `[default]` < `LUPINE_QUOTA_*` env vars < `--quota-*` CLI flags.
2. Identity overrides merge onto global defaults: wildcard prefix rules (longest matching `*`-suffixed prefix wins) < exact identity match. Explicitly specifying `0` or `unlimited` in an override lifts a global default for that resource.
3. For identical patterns, config file < `LUPINE_QUOTA_OVERRIDES` < `--quota-override`.

### Error Behavior and Cleanup

Quota rejections fail explicitly without corrupting other sessions, and quota
enforcement fails closed if configuration is invalid or the session registry is
full. Session identity is bound immutably from the transport
`x-lupine-workload-id` header at connection registration.

- **GPU memory (`gpu_memory_bytes`)**: CUDA allocation APIs (including VMM
  `cuMemCreate` / `cuMemMap` / `cuMemUnmap` and `cuGraphAddMemAllocNode`)
  return `CUDA_ERROR_OUT_OF_MEMORY`, and `cuMemGetInfo` reports capacity and
  free memory clamped to the session's effective GPU memory limit.
- **Host staging memory (`host_staging_bytes`)**: `cuMemHostAlloc`,
  `cuMemAllocHost`, and copy/graph staging allocations evict idle pooled DtoH
  staging buffers first, then return `CUDA_ERROR_OUT_OF_MEMORY`.
- **Tracked handles (`handles`)**: Context, stream, event, module, library,
  link state, graph, array, pool, texture/surface, and external/imported
  resource creation APIs return `CUDA_ERROR_OUT_OF_MEMORY`.
- **Callbacks (`callbacks`)**: `cuLaunchHostFunc`, `cuStreamAddCallback`,
  `cuLogsRegisterCallback`, and graph host nodes return
  `CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES` (surfaced at the next synchronize for
  fire-and-forget calls).
- **Sidecar objects (`sidecar_objects`)**: Device ioctl descriptor opens return
  `EMFILE`, shareable IPC broker exports return `CUDA_ERROR_OUT_OF_MEMORY`, and
  excess shared-host publications fall back cleanly.
- **Active lanes (`lanes`) & outstanding requests (`outstanding_requests`)**:
  Internal control/DtoH-push/bulk-worker lanes and free/destroy/teardown RPCs
  are exempt. When a session exceeds `max_lanes` or `max_outstanding_requests`,
  the server logs the quota violation, increments the rejection counter, and
  closes the offending session's connection cleanly so blocked writers, async
  ticket waiters, and bulk workers unwind immediately without deadlocking or
  disrupting any other session.

Accounting is released automatically on normal free/destroy/completion,
context teardown/reset (including context-bound host allocations), request
cancellation, client disconnect, and abrupt connection child crash cleanup
(reaped via `SIGCHLD` in the server parent).

### Quota Prometheus Metrics

When `/metrics` is scraped, the server exports:
- `lupine_quota_enabled` (gauge): `1` when any quota is configured, `0` otherwise.
- `lupine_quota_dropped_sessions_total` (counter): Sessions rejected because the quota registry was full.
- `lupine_quota_usage{identity,server_pid,session,quota}` (gauge): Current resource usage for each active session across all 7 quota dimensions.
- `lupine_quota_limit{identity,server_pid,session,quota}` (gauge): Effective per-session limit (`0` = unlimited).
- `lupine_quota_rejected_total{quota}` (counter): Cumulative server-wide operations rejected by quota type.
- `lupine_quota_session_rejected_total{identity,quota}` (counter): Cumulative rejected operations per identity and quota type (persists monotonically across session disconnects and crashes; identities beyond the 4,096-entry table aggregate under `identity="__other__"`).

## Client compatibility

The client is the CUDA driver API (`libcuda.so.1` / `libcuda.dylib` /
`nvcuda.dll`) and NVML, and on Linux the NCCL and nvSHMEM shims, which cannot
work through the driver by itself. Programs run their own CUDA runtime and
libraries against it, so only driver calls cross the wire. The Python
package's platform wheels carry the client, as does the `client` image;
`LUPINE_LIBDIR` points at another client for development. The wire format
changes only in backwards-compatible ways, so a client keeps working with newer
servers.

Linux client objects target the manylinux_2_28 ABI (glibc 2.28) and statically
include their private C++, HTTP/2, and TLS dependencies. They therefore work on
newer glibc distributions, including Ubuntu 22.04, without requiring host copies
of libstdc++, nghttp2, or OpenSSL. Linux clients require glibc 2.28 or newer;
CentOS/RHEL 7 and Ubuntu 18.04 are no longer supported.

### CUDA and OpenGL interop

On Linux, mapping a registered OpenGL buffer or texture copies its contents
to the remote CUDA device. Unmapping copies changes back. Write-discard skips
the upload and read-only skips the download. Use the same current GL context
throughout and unregister the object before changing its storage. Check any
pending GL errors first, since the client consumes them when it checks its own
GL calls. Local CUDA devices use the native driver.

## Graceful Server Checkpoints

On Linux, `SIGTERM` stops the server from accepting connections, asks every
connection child to finish its in-flight CUDA calls, and waits for those
children to exit. This graceful drain happens in the open-source server with
no extra runtime dependency.

Each connection child looks for `liblupinecr.so.0`, then `liblupinecr.so`, and
uses the versioned provider ABI in
[`checkpoint_provider.h`](checkpoint_provider.h). A missing or incompatible
provider is a no-op; the server still drains and exits normally. The provider
is loaded before the child's first CUDA call so it can observe RM/UVM activity
needed to discover allocations.

A connection's workload ID (see [Optional client id](#optional-client-id))
identifies it. The
optional provider receives it to restore the connection before its first CUDA
RPC and checkpoint it after shutdown has drained. For a connection without
one, restore is skipped and checkpoint receives a null identifier. Providers own storage configuration, file layout, and any fallback
policy for unkeyed connections; Lupine does not select a checkpoint directory.

`LUPINE_CHECKPOINT_LIBRARY` can override the provider library path for a
private deployment.

## Connection Stability

Each client/server connection is a single long-lived TCP stream. Long-running
workloads sit idle for long stretches (between training steps, during host-side
data loading, inside long kernels), and stateful middleboxes — cloud load
balancers, NAT gateways, conntrack tables, firewalls — silently reap idle flows
far sooner than the kernel's default 2-hour keepalive. The next RPC then fails
fatally. Lupine keeps these connections alive and resilient without retrying
RPCs (which would break CUDA semantics):

RPC request and response bodies are compressed with `content-encoding: zstd`
by default, at level -1, using one streaming Zstd frame per HTTP/2 body and a
512 KiB history window. RPC boundaries flush the stream without resetting its
history. On Linux the authenticated shared-memory handshake also checks
whether the client and worker share a network namespace. When they do,
subsequent HTTP/2 lanes and auxiliary connections use identity in both
directions. The initial dispatch stream keeps zstd. Shared-memory lanes
bypass HTTP/2 entirely, even across namespaces. If the mapping or namespace
information is unavailable, including with older workers, HTTP/2 keeps zstd.

- **TCP keepalive** is enabled on every connection (client *and* server) with a
  60s idle interval, 15s between probes, and 3 unanswered probes before giving
  up. Probes are sent only while idle, so active transfers pay no latency cost,
  and a dead peer is detected in ~105s instead of hanging on the TCP
  retransmit timer.
- **Connect retry** rides out a server that is not reachable yet (e.g. still
  provisioning): a connection is attempted a few times with exponential
  backoff, and each attempt is bounded by a deadline so a packet-filtered port
  is detected quickly rather than blocking for the full SYN-retransmit window.

Socket buffer sizes are left to the OS, which auto-tunes on modern kernels.

## Trace Logging

Set `LUPINE_TRACE` on the client, server, or both to enable trace logging.
`LUPINE_TRACE=0` or an unset value disables tracing. `LUPINE_TRACE=1` writes
trace output to stdout, `LUPINE_TRACE=2` writes it to stderr, and any other
non-empty value is treated as a file path opened in append mode.

```bash
# trace to stdout
LUPINE_TRACE=1 ./your_cuda_program

# trace to stderr
LUPINE_TRACE=2 ./server

# trace to a file
LUPINE_TRACE=/tmp/lupine.trace ./your_cuda_program
```

The same `LUPINE_TRACE` variable controls both client and server tracing;
`LUPINE_SERVER_TRACE` is no longer used.

## Device `printf` Forwarding

LUPINE inspects uploaded PTX and cubin symbol data for `vprintf`, the CUDA device
`printf` implementation. Until an image that may use device stdout is loaded,
synchronization avoids stdout redirection and its process-global lock, allowing
independent RPC lanes to synchronize concurrently. Fully opaque compressed
fatbins are treated conservatively as potentially using device stdout.

After a device-output-capable image is loaded, context, stream, and event
synchronization captures server fd 1 and forwards the bounded CUDA `printf`
buffer to the client's stdout. Capture remains process-global so output from
concurrent synchronization lanes is not misattributed.

## Multi-GPU Across Multiple Servers

The client accepts a comma-separated `LUPINE_SERVER` list. Devices are exposed as
one local ordinal list in server order: all GPUs from the first server, then all
GPUs from the next server, and so on.

Run a server on each GPU machine:

```bash
# on gpu-host-a
docker run --rm --gpus all -p 14833:14833 \
  ghcr.io/lupinemachines/lupine-server:cuda-13.3.1-ubuntu24.04

# on gpu-host-b
docker run --rm --gpus all -p 14833:14833 \
  ghcr.io/lupinemachines/lupine-server:cuda-13.3.1-ubuntu24.04
```

Point the client at both servers:

```bash
docker run --rm --network host \
  -e LUPINE_SERVER=gpu-host-a:14833,gpu-host-b:14833 \
  ghcr.io/lupinemachines/lupine-client:cuda-13.3.1-ubuntu24.04 \
  nvidia-smi -L
```

Expected output lists both remote GPUs:

```text
GPU 0: NVIDIA GeForce RTX 4090 (UUID: GPU-...)
GPU 1: NVIDIA GeForce RTX 4090 (UUID: GPU-...)
```

An entry may name its own workload as `<server>#<workload id>`. Its
connections then identify themselves with that ID instead of
`LUPINE_WORKLOAD_ID`, so one process can reach several workloads behind the
same gateway, one device each:

```bash
LUPINE_SERVER=https://gateway.example#lease-a,https://gateway.example#lease-b
```

An entry whose workload ID is invalid is skipped rather than given the shared
one.

CUDA driver applications use the same `LUPINE_SERVER` value:

```bash
docker run --rm --network host \
  -e LUPINE_SERVER=gpu-host-a:14833,gpu-host-b:14833 \
  ghcr.io/lupinemachines/lupine-client:cuda-13.3.1-ubuntu24.04 \
  ./your_cuda_program
```

Cross-server device-to-device and peer (`cuMemcpyDtoD` / `cuMemcpyPeer`) copies are
supported: when the source and destination live on different servers, the client
transparently stages the data through itself (device->host on one server, then
host->device on the other). Direct server-to-server transfers that avoid that
client hop, cross-server peer-access enablement, and `cuMemcpy3DPeer` are not
implemented yet.
Same-server operations route by handle ownership.

Prefix an endpoint with `https://` when the Lupine server is behind a
TLS-terminating proxy. Both CUDA applications and NVML tools such as
`nvidia-smi` use the scheme and verify the proxy certificate against the
system trust store and the Mozilla CA certificates the client carries. HTTPS defaults to port 443; plain and `http://` endpoints
default to port 14833.

The server listens on IPv4 and IPv6. Write an IPv6 address in brackets when it
carries a port, as in `LUPINE_SERVER=[fd00::1]:14833`.

For a specific CUDA version:

```bash
docker pull ghcr.io/lupinemachines/lupine-client:cuda-12.4.1-ubuntu22.04
docker pull ghcr.io/lupinemachines/lupine-server:cuda-12.4.1-ubuntu22.04
```

Client images contain the CUDA driver, NCCL, nvSHMEM, NVML, and HIP shims,
their runtime dependencies, and `nvidia-smi`. Programs bring their own CUDA
runtime and libraries. They are based on Ubuntu and contain neither the CUDA
nor ROCm SDK. The `-slim` tags remain available as compatibility aliases with the same
SDK-free contents, for example
`ghcr.io/lupinemachines/lupine-client:cuda-13.3.1-ubuntu24.04-slim`.

The server image is also based on Ubuntu. It installs the CUDA compatibility
runtime and, on amd64, the ROCm HIP runtime so one image can serve either NVIDIA
or AMD GPUs; the older separate HIP server Dockerfile is no longer needed.

## Slow Start for the Skeptics

This path derives a small PyTorch client image from the published LUPINE client
image and runs the `microgpt_train` test against a remote GPU. It is
intentionally explicit so it is easy to see which side is the CPU-only client
and which side owns the GPU.

Create a PyTorch client Dockerfile in the repo root:

```dockerfile
# Dockerfile.pytorch-lupine
FROM ghcr.io/lupinemachines/lupine-client:cuda-13.3.1-ubuntu24.04

ARG DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages \
    --index-url https://download.pytorch.org/whl/cu132 \
    torch

COPY test/pytorch_lupine_tests.py /opt/lupine/test/pytorch_lupine_tests.py

ENV LD_LIBRARY_PATH=/opt/lupine/lib:${LD_LIBRARY_PATH}

CMD ["python3", "/opt/lupine/test/pytorch_lupine_tests.py", "microgpt_train"]
```

Build it:

```bash
docker build -f Dockerfile.pytorch-lupine -t lupine-pytorch:cuda-13.3 .
```

Run the server on the GPU machine:

```bash
docker run --rm --gpus all -p 14833:14833 \
  ghcr.io/lupinemachines/lupine-server:cuda-13.3.1-ubuntu24.04
```

Run the PyTorch client from the CPU-only machine:

```bash
docker run --rm \
  -e LUPINE_SERVER=<server>:14833 \
  lupine-pytorch:cuda-13.3
```

Expected success looks like:

```text
microgpt first_loss=... last_loss=...
microgpt_train: PASS
```

## Local development

Building the binaries requires running codegen first. The repository provides a
containerized runner so local development and CI use the same CUDA and HIP
headers, Python, parser, and formatter versions. Docker is the only host
dependency.

### Run codegen

```bash
./codegen/run.sh
```

Ensure there are no errors in the output of the codegen.

### Run cmake

```sh
cmake -S . -B build
cmake --build build
```

CMake builds the CUDA driver shim at `build/libcuda.so.1`, the NCCL shim at
`build/libnccl.so.2` on Linux (when NCCL 2.14.3 or newer headers are found
beside the toolkit's or through `-DLUPINE_NCCL_INCLUDE_DIR=<dir>`), the nvSHMEM
shim at `build/libnvshmem_host.so.3` on Linux (when nvSHMEM 3 headers carrying
`nvshmem_host.h` are found beside the toolkit's or through
`-DLUPINE_NVSHMEM_INCLUDE_DIR=<dir>`), the NVML shim at
`build/libnvidia-ml.so.1`, the HIP shim at `build/libamdhip64.so.1`, and the
server at `build/lupine_driver_server`. A program runs against NVIDIA's own
CUDA runtime and libraries on the client; the driver shim forwards the `cu*`
calls they make, and the NCCL shim forwards `nccl*` calls on the driver shim's
connections, so the two must come from the same build. The server loads the
machine's `libnccl.so.2` by name.

nvSHMEM is the exception: it forwards nothing at all.
Its PEs hold a partitioned global address space over the GPUs of a job, reading
and writing each other's symmetric heap from inside kernels, and a client is
not one of them. The process that owns a GPU here is the server, which serves
many clients at once, while nvSHMEM keeps its PE identity, its symmetric heap
and its teams in process-global state with no handle to tell one job from
another; its heap sits outside the identity VA arena a client reserves; and its
device half never reaches a host shim. So the shim loads, answers the version
and status queries truthfully, and refuses everything else -
`nvshmemid_hostlib_init_attr` with `NVSHMEMX_ERROR_NOT_SUPPORTED`, the
allocators and peer pointers with null, the collectives with an error - rather
than return a value it cannot mean. That is enough for PyTorch, whose
`libtorch_cuda.so` reaches `libnvshmem_host.so.3` through `libtorch_nvshmem.so`
in its `NEEDED` and never calls it unless a program asks for symmetric memory.

A communicator whose ranks sit behind different servers needs those servers to
reach each other: NCCL's bootstrap and transport run between the server
processes, so settings such as `NCCL_SOCKET_IFNAME` belong in each server's
environment. Drive such ranks from a thread each, as separate processes would;
a group reaching two servers from one thread returns `ncclInvalidUsage`.

The Lupine server must be running before initiating client commands.

```sh
./local.sh server
```

If successful, the server will start:

```bash
Server listening on port 14833...
```

## Running the client

For local development, preload the built `libcuda.so.1` before executing CUDA
commands. The published client image sets `LD_LIBRARY_PATH` for you instead.

Once the server above is running:

```sh
# update to your desired IP/port
export LUPINE_SERVER=<server>:14833

LD_PRELOAD=./build/libcuda.so.1 python3 -c "import torch; print(torch.cuda.is_available())"

# or

LD_PRELOAD=./build/libcuda.so.1 nvidia-smi
```

A service in front of its servers, such as one that authenticates or places
clients, can take part in each connection through a library named by
`LUPINE_CONNECTION_LIBRARY` ([`client_api.h`](client_api.h)). Its
`lupine_client_connect_headers_v1` adds headers: the client still dials and
secures each connection, then sends them in a `CONNECT` request, as a client
does to a proxy, and speaks HTTP/2 once the service accepts, following a 307
or 308 to its `Location`. The `CONNECT` request carries the connection's
workload ID too (see [Optional client id](#optional-client-id)). The library
can also name the servers, with `lupine_client_servers_v1`, so that
`LUPINE_SERVER` isn't needed.

A service may hold a `CONNECT` until it can serve it. With
`LUPINE_CONNECT_PROGRESS=1`, the client asks it to say why
(`x-lupine-progress: 1`) and prints the `Lupine-Progress` field of each
interim (1xx) answer to stderr while it waits. It is off by default.

You can also use the local shell script to run your commands.

```
./local.sh run
```

The opt-in [HIP / ROCm test runners](test/rocm/README.md) build and run upstream
hip-tests, rocm-examples, and rocBLAS/hipBLAS clients locally or against an SSH
server. They include native baseline runs and a separate CTest project; AMD
hardware tests are not enabled in CI.

## Questions

1. **What does LUPINE stand for?** Nothing, it just looks cool in all caps.
2. **Does this support authentication? TLS?** Indirectly, yes. It's a plain HTTP/2 server, so you can front it with whatever TLS/auth server you want.
3. **Was this repo AI-generated?** A chunk of it, yes. I mean, would you want to hand write hundreds of tedious API stubs? No? Me neither.
4. **Doesn't this incur a lot of latency?** Surprisingly, no! You will see device transfers get slower because this is basically bottlenecking a PCIe link over the network, but there is very little overhead besides that. For things like model training and inference, once the model is on the GPU very little data transfer happens to the host. As a result, it might be faster than you expect.
5. **Can I do remote video encoding/decoding?** This is probably one use case we wouldn't recommend because that's a lot heavier on the PCIe link. It works in theory though, so if you do have access to a 1 Tbps link it might work for you.

## Prior Art

This project is inspired by some existing proprietary solutions:

- https://www.thundercompute.com/
- https://www.juicelabs.co/
- https://en.wikipedia.org/wiki/RCUDA

### Optional client id

`client_id` on the monitoring metrics is the client process id. Set
`LUPINE_WORKLOAD_ID` to use that value instead, for example `job-123:worker-0`.
Lupine does not interpret it. Processes that report the same value, from the
same address and hostname and with the same process name, share one series for
a device. `client_pid` on `lupine_server_connection_info` stays the process id
either way. The value is attribution metadata, not an authentication credential.

Each connection also carries a workload ID in its `x-lupine-workload-id`
request header, so a checkpoint provider or a service in front of the servers
can tell which workload it belongs to: `LUPINE_WORKLOAD_ID`, or by default the
machine's boot session ID, which every process on the machine shares,
including those in its containers. Metrics take only `LUPINE_WORKLOAD_ID`.

The identifier must be valid UTF-8 and at most 256 bytes, without control
characters or surrounding spaces. Empty means unset; invalid values are
ignored without truncation or disrupting GPU calls. Clients read it when they
open their connections.
The existing metadata version is unchanged: the value is an optional trailing
extension. Older servers ignore it; newer servers treat metadata from older
clients as unset and keep the process id.

`lupine_server_connection_info`, `lupine_client_device_memory_used_bytes` and
`lupine_client_device_utilization_percent` carry this `client_id`. Connections
from the same client process that report different values keep the process id.
Disconnecting removes the value with its connection registry entry.
