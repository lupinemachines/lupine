# Third-party dependencies

Third-party repositories under `third_party/` are tracked as Git submodules.
Initialize them with:

```sh
git submodule update --init
```

(`test/cuda-samples` is configured with `update = none` in `.gitmodules` so it
is skipped unless explicitly requested.)

## Zstandard

[Zstandard](https://github.com/facebook/zstd) v1.5.7 is pinned as a Git
submodule at `third_party/zstd` (`f8745da6ff1ad1e7bab384bd1f9d742439278e99`).
`CMakeLists.txt` builds only `lib/common`, `lib/compress`, and
`lib/decompress` statically without compression worker threads or legacy
codecs. The client also uses the bundled xxHash for profile-cache keys. No
system Zstd dependency or user configuration is needed.

To update, check out the target release tag inside `third_party/zstd`, update
the version and commit recorded here and in `NOTICE`, and rebuild and run the
transport tests, including ASan/UBSan and GPU integration.

## machso

[machso](https://github.com/kevmo314/machso) is pinned as a Git submodule at
`third_party/machso`. It compiles pinned ARM64 Linux CUDA runtime libraries
into native macOS dylibs during the native-client CI workflow.

## puff

`third_party/puff/puff.c` and `puff.h` are zlib's small reference inflater,
copied unmodified from zlib v1.3.1's
[`contrib/puff`](https://github.com/madler/zlib/tree/v1.3.1/contrib/puff)
under the zlib license in their headers. Unlike the submodules it is vendored:
two files. The client loader (`client_loader_bundle.cpp`) uses it to unpack the
deflated entries of a client bundle.
