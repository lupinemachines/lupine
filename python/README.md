# lupine Python package

CUDA on any host. Each platform wheel carries the native LUPINE client for
Linux (x86_64, aarch64), macOS (universal2), or Windows (amd64, arm64): the
CUDA **driver API** (`libcuda` / `nvcuda.dll`) and **NVML**. The program's own
CUDA runtime and libraries run against it: on Linux and Windows x86_64 the CUDA
`torch` wheels bundle them, and a natively compiled program brings its own.
NCCL and nvSHMEM cannot work through the driver alone, so the Linux wheels
also carry their shims, which load when no native copy (an `nvidia-nccl-*`
wheel or a system library) is installed.

Each wheel contains the adapter, the loader, and its platform's client. No local
NVIDIA driver or CUDA toolkit is needed. PyTorch on Apple silicon also needs the
[macOS runtime](#arm64-macos-cuda-runtime).

```python
import lupine

with lupine.connect(host="gpu-host:14833") as session:
    import torch

    device = session.device()
    x = torch.arange(8, device=device, dtype=torch.float32)
    print((x * 2).cpu())  # tensor([0., 2., 4., 6., ...]) — computed remotely
```

## How it works

```
torch / any CUDA binary ─▶ Lupine shims ──RPC──▶ lupine server ─▶ GPU
```

`lupine.connect()` exports `LUPINE_SERVER` and preloads the wheel's client with
global visibility before CUDA initializes, so:

- **PyTorch builds with CUDA** keep their normal `torch.device("cuda:N")`
  dispatch; every driver call their bundled CUDA libraries make lands on the
  LUPINE driver shim.
- **Natively compiled CUDA code** (nvcc/clang binaries) resolves the driver
  shim directly.
- **CPU-only PyTorch builds** do not gain the built-in CUDA backend by linking.
  On macOS, the custom Lupine device supplies GPU operator implementations.
- **macOS** uses the native Lupine PyTorch backend described below. Operators
  run through local dylibs and GPU kernels; no torch worker or container is used.
- **Native arm64 Python on Windows** gets the driver and NVML; run an x64
  Python for a CUDA PyTorch (see below).

## ARM64 macOS CUDA runtime

PyTorch on Apple silicon needs macOS 26 or newer, the Xcode Command Line Tools,
and this one install, a 2.9 GB download:

```bash
pip install https://github.com/lupinemachines/lupine/releases/download/macos-runtime-1.1.0/lupine_macos_torch-1.1.0-py3-none-macosx_26_0_arm64.whl
```

It installs `lupine`, the PyTorch version it supports, and two
[runtime wheels](macos-runtime/README.md): `libcudart.dylib` holds NVIDIA's CUDA
13.3 libraries and `liblupine_aten.dylib` PyTorch's CUDA operators, both
converted from their Linux binaries by the vendored
[machso](https://github.com/kevmo314/machso) compiler. They are too large for
PyPI, and have their own version so that upgrading `lupine` doesn't download
them again.

The runtime runs locally and makes driver calls through Lupine. It loads with
local visibility so its embedded Linux libc cannot replace Python's native
libc. Set `LUPINE_SERVER` before starting Python, and use a Lupine 2.1 or newer
server with a CUDA 13.3-compatible GPU driver:

```python
import ctypes
import lupine

libraries = lupine.load_native(missing_ok=False)
runtime = ctypes.CDLL(libraries["libcudart.dylib"], mode=ctypes.RTLD_LOCAL)
runtime.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
runtime.cudaGetDeviceCount.restype = ctypes.c_int
count = ctypes.c_int()
assert runtime.cudaGetDeviceCount(ctypes.byref(count)) == 0
print(count.value)
```

The native-client workflow prepares pinned ARM64 Linux CUDART, NVRTC, cuBLAS,
cuDNN, cuFFT, cuRAND, cuSOLVER, cuSPARSE, and nvJitLink inputs and their dependency
closure on Ubuntu, then links and signs them in separate macOS steps.
The `third_party/machso` Git submodule pins the compiler revision. The preparation
script also accepts repeatable `--package name==version` arguments. It
resolves their wheel dependencies, records exact versions and wheel hashes in
`packages.lock`, and extracts every ELF library as an additional root. Use
`--requirements packages.lock` to replay those inputs with hash verification. It discovers
their dependency closure from ELF metadata, and builds one shared libc/TLS
image. Late-loaded helper SONAMEs resolve to this image automatically.

The GPU integration checks in `tests/test_macos_runtime.py` cover discovery,
allocation, copies, memset, and coexistence with native CPU PyTorch. Run them
on ARM64 macOS with `LUPINE_SERVER` configured and
`LUPINE_TEST_MACOS_RUNTIME=1`; `LUPINE_RUNTIME_LIBDIR` selects locally built application dylibs during
development. `LUPINE_LIBDIR` is a separate development override for drivers.

Additional CUDA packages can be prepared with the same pipeline. For example,
`--package nvidia-cufft==12.3.0.29 --package nvidia-curand==10.4.3.29
--package nvidia-nvjitlink==13.3.33` includes the FFT/RNG libraries and pins
cuFFT's declared linker dependency. `tests/test_macos_cuda_libraries.py` checks
GPU FFT/RNG results and clean process teardown when run on ARM64 macOS with
`LUPINE_TEST_MACOS_CUDA_LIBRARIES=1` and the packaged runtime (or a matching
`LUPINE_RUNTIME_LIBDIR` during development).

The same preparation command accepts `--package nvidia-cusolver==12.3.4.7
--package nvidia-cusparse==12.8.6.72`. Include exact cuBLAS and nvJitLink pins
to control the resolved dependency versions. With this bundle,
`LUPINE_TEST_MACOS_CUDA_LINALG=1` enables
`tests/test_macos_cuda_linalg.py`, which checks Cholesky factorization,
sparse matrix-vector multiplication, and clean process teardown.

## PyTorch on Apple silicon

On ARM64 macOS `lupine.connect()` gives PyTorch a `lupine` device, whose
operators are the ones in PyTorch's own CUDA build. Call it before importing
torch, and use `session.device()` or `device="lupine"` where you would use
`"cuda"`:

```python
import lupine

with lupine.connect(host="gpu-host:14833") as session:
    import torch
    device = session.device()
    model = torch.nn.Linear(4, 2).to(device)
    optimizer = torch.optim.AdamW(model.parameters())
    with torch.autocast("lupine", dtype=torch.bfloat16):
        loss = model(torch.rand(8, 4, device=device)).square().mean()
    loss.backward()
    optimizer.step()
    print(loss.item(), torch.lupine.get_device_name())
```

`liblupine_aten.dylib` is converted from a hash-verified ARM64 Linux PyTorch
wheel, plus `cmake/aten_bridge.cpp`, which runs any operator by name.
`lupine/_backend/csrc` registers each operator that library has a CUDA kernel
for with the installed PyTorch, which does autograd, autocast and views itself.
It is compiled on first use, which needs a C++ compiler (Xcode Command Line
Tools) and `ninja`.

What differs from `"cuda"`:

- One GPU, on its default stream; `torch.lupine` has `torch.cuda`'s seeding,
  memory and device queries, but no events or additional streams.
- `torch.compile` needs `backend="aot_eager"`: its default compiler generates
  code for CUDA only.
- `pin_memory` does nothing.
- Sparse, quantized and non-jagged nested tensors, and `torch.distributed`, are
  not supported.

`tests/test_native_torch.py` compares operators, training, mixed precision and
random numbers with PyTorch's CPU results. Run it on its own with
`LUPINE_TEST_NATIVE_TORCH=1`, the server configured, and the macOS runtime
installed.

## Windows on ARM

NVIDIA publishes no CUDA runtime for Windows arm64, so a CUDA PyTorch there
is the x64 `torch` wheel with its bundled NVIDIA DLLs, running in an **x64
Python** under the OS's built-in x64 emulation. pip picks the wheel by the
interpreter, not the machine: an x64 Python installs the `win_amd64` wheel,
and a native arm64 Python the `win_arm64` wheel, which carries the driver and
NVML. The shim is user mode and the GPU
work is remote, so emulated CPU speed is acceptable.

```powershell
# Windows arm64: install an x64 Python (python.org "Windows installer (64-bit)"),
# then the x64 CUDA torch wheel and lupine into it.
py -3.12-64 -m venv .venv
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv\Scripts\pip install lupine
```

A native arm64 Python can still use the driver shim directly (ctypes, or a
program built against the driver API); `session.device()` on one explains
that CUDA torch needs the x64 interpreter.

## API

- `lupine.connect(host=..., port=...)` — declare servers and load the native
  shims. `host` accepts one host or a list; `LUPINE_SERVER` (comma-separated)
  is the default. Returns a `Session`; usable with or without `with`.
- `session.devices()` / `session.device(i=0)` — Lupine devices on macOS,
  or CUDA devices for a CUDA-enabled PyTorch on Linux/Windows.
- `lupine.load_native()` / `lupine.libdir()` — load/inspect the packaged
  shims without torch.
- `LUPINE_LIBDIR` — load shims from a custom directory (e.g. a newer build).
  The driver and NVML load from it, and NCCL and nvSHMEM when present and not
  installed natively.
- `TRITON_LIBCUDA_PATH` — defaults to the shim directory so
  `torch.compile` can link Triton's launcher; an explicit value is preserved.

On macOS use `session.device()` or `device="lupine"` with the native backend.
Linux and Windows CUDA consumers use their compiled CUDA backend.

The package depends on nothing but the standard library.

## Layout

```
lupine/
  __init__.py    Session / connect() adapter
  _native.py     shim discovery + preloading
  _libs/         the platform's client, in a platform wheel
  _backend/      native PyTorch device registration, dylib bindings, and GPU kernels
```

`hatch_build.py` packages a platform's client into its wheel: the client
native-clients.yml builds (`LUPINE_CLIENT_DIR`), with that platform's tag
(`LUPINE_WHEEL_TAG`). `macos-runtime/` builds the macOS runtime wheels with it.
The loader loads the driver, NVML, and the conditional NCCL / nvSHMEM shims by
name.
