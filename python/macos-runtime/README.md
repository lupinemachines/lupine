# macOS runtime wheels

`lupine-macos-cuda` (`libcudart.dylib`, NVIDIA's CUDA libraries) and
`lupine-macos-torch` (`liblupine_aten.dylib`, PyTorch's CUDA operators) add to
`lupine/_libs` what PyTorch on Apple silicon needs. They are too large for PyPI,
and two wheels because a GitHub release asset must be under 2 GiB. Only
`lupine-macos-torch` needs installing: it depends on the other and on `lupine`.

They have their own version, so that upgrading `lupine` doesn't download them
again. A `lupine` release also publishes them, as `macos-runtime-<version>`, if
that version is new. When a dylib changes, bump the version in both
`pyproject.toml` files, the URL in `torch/pyproject.toml`, and
`MACOS_RUNTIME_URL` in `lupine/_backend/native/runtime.py`.

Lupine's license doesn't cover the dylibs.
[machso](https://github.com/kevmo314/machso) converts them from NVIDIA's and
PyTorch's ARM64 Linux wheels and Ubuntu 24.04's C and C++ libraries
([source](https://launchpad.net/ubuntu/noble)), whose licenses are in
`lupine/_libs/licenses`. `cmake/prepare_macos_runtime.py` rebuilds them.
