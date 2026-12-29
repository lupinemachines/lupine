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

## CA certificates

`ca-certificates/cacert.pem` is [curl's extract](https://curl.se/docs/caextract.html)
of Mozilla's CA certificates (`cacert-2026-12-03.pem`), which the client carries
so that TLS works in containers without any. To update, replace it with a newer
one after checking its published SHA-256.
