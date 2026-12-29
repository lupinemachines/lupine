# macOS runtime wheels

What the [`lupine`](https://pypi.org/project/lupine/) package runs PyTorch with
on Apple silicon:

| Wheel | Dylib |
|---|---|
| `lupine-macos-cuda` | `libcudart.dylib`, NVIDIA's CUDA libraries |
| `lupine-macos-torch` | `liblupine_aten.dylib`, PyTorch's CUDA operators |

They are too large for PyPI, and two wheels because a GitHub release asset must
be under 2 GiB. `lupine-macos-torch` depends on the other one and on `lupine`,
so it is the only one to install.

## Releasing

The wheels share a version of their own, so that a `lupine` upgrade doesn't
download them again. Publishing a `lupine` release also publishes them, as the
release `macos-runtime-<version>`, if that version is new. A published version
is never replaced, so when a dylib changes, bump the version in:

- `cuda/pyproject.toml`
- `torch/pyproject.toml`, including the URL of the CUDA wheel
- `MACOS_RUNTIME_VERSION` in `lupine/_native.py`
