# lupine-macos-torch

PyTorch's CUDA operators for the [`lupine`](https://pypi.org/project/lupine/)
package on Apple silicon.

This package is not covered by Lupine's own license. Its dylib is converted by
[machso](https://github.com/kevmo314/machso), which rewrites system calls,
thread-local storage and register use for macOS, from these ARM64 Linux
binaries:

- PyTorch's CUDA operators and the libraries they need, from the PyTorch CUDA wheel
- the GNU C library, libstdc++, libgcc and their dependencies, from Ubuntu 24.04
  (source: https://launchpad.net/ubuntu/noble)

Their licenses and notices are in `lupine_macos_runtime/licenses`.
`cmake/prepare_macos_runtime.py` in
[lupinemachines/lupine](https://github.com/lupinemachines/lupine) rebuilds the
dylib, including against a modified C library.
