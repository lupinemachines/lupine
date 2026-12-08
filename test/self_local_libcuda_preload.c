// Preloaded so that the client it needs loads after libc, as a preloaded NCCL shim's does.
int cuInit(unsigned int flags);
void *lupine_test_preload_needs_libcuda = (void *)&cuInit;
