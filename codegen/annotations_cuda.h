#include <cuda.h>

/**
 * @disabled client - manual client caches error strings and handles
 * disconnected fallback
 * @param error SEND_ONLY
 * @param pStr RECV_ONLY NULL_TERMINATED
 */
CUresult cuGetErrorString(CUresult error, const char **pStr);
/**
 * @disabled client - see cuGetErrorString
 * @param error SEND_ONLY
 * @param pStr RECV_ONLY NULL_TERMINATED
 */
CUresult cuGetErrorName(CUresult error, const char **pStr);
/**
 * @disabled client - manual client initializes every configured route
 * @param Flags SEND_ONLY
 * @blocking - the handwritten client returns the server's status
 */
CUresult cuInit(unsigned int Flags);
/**
 * @param driverVersion RECV_ONLY
 */
CUresult cuDriverGetVersion(int *driverVersion) {
  if (driverVersion == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_driver_version_cache_lookup(lupine_route_remote_conn(route),
                                         driverVersion))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_driver_version_cache_insert(lupine_route_remote_conn(route),
                                       *driverVersion);
  return return_value;
}
/**
 * @disabled client - manual client maps the virtual device ordinal
 * @param device RECV_ONLY
 * @param ordinal SEND_ONLY
 */
CUresult cuDeviceGet(CUdevice *device, int ordinal);
/**
 * @disabled client - manual client reports the virtual device table size
 * @param count RECV_ONLY
 */
CUresult cuDeviceGetCount(int *count);
/**
 * @param len SEND_ONLY
 * @param name RECV_ONLY LENGTH:len
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetName(char *name, int len, CUdevice dev) {
  if (name == nullptr || len < 0)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_device_snapshot_lookup_name(lupine_route_remote_conn(route),
                                         virtual_dev, name, len))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param uuid RECV_ONLY SIZE:16
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetUuid_v2(CUuuid *uuid, CUdevice dev) {
  if (uuid == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_device_snapshot_lookup_uuid(lupine_route_remote_conn(route),
                                         virtual_dev, uuid))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param luid RECV_ONLY SIZE:8
 * @param deviceNodeMask RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetLuid(char *luid, unsigned int *deviceNodeMask,
                         CUdevice dev);
/**
 * @param bytes RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceTotalMem_v2(size_t *bytes, CUdevice dev) {
  if (bytes == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_device_snapshot_lookup_total_mem(lupine_route_remote_conn(route),
                                              virtual_dev, bytes))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param maxWidthInElements RECV_ONLY
 * @param format SEND_ONLY
 * @param numChannels SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetTexture1DLinearMaxWidth(size_t *maxWidthInElements,
                                            CUarray_format format,
                                            unsigned numChannels, CUdevice dev);
/**
 * @param pi RECV_ONLY
 * @param attrib SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetAttribute(int *pi, CUdevice_attribute attrib,
                              CUdevice dev) {
  if (pi == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_device_attribute_cache_lookup(lupine_route_remote_conn(route),
                                           virtual_dev, attrib, pi))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_device_attribute_cache_insert(lupine_route_remote_conn(route),
                                         virtual_dev, attrib, pi);
  return return_value;
}
/**
 * @param dev SEND_ONLY
 * @param pool SEND_ONLY
 */
CUresult cuDeviceSetMemPool(CUdevice dev, CUmemoryPool pool);
/**
 * @recordowner MEMORY_POOL pool
 * @param pool RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetMemPool(CUmemoryPool *pool, CUdevice dev);
/**
 * @recordowner MEMORY_POOL pool_out
 * @param pool_out RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetDefaultMemPool(CUmemoryPool *pool_out, CUdevice dev);
/**
 * @param pi RECV_ONLY
 * @param type SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetExecAffinitySupport(int *pi, CUexecAffinityType type,
                                        CUdevice dev);
/**
 * @param target SEND_ONLY
 * @param scope SEND_ONLY
 * @blocking - returns once the writes are visible
 */
CUresult cuFlushGPUDirectRDMAWrites(CUflushGPUDirectRDMAWritesTarget target,
                                    CUflushGPUDirectRDMAWritesScope scope);
/**
 * @param prop RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetProperties(CUdevprop *prop, CUdevice dev);
/**
 * @param major RECV_ONLY
 * @param minor RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDeviceComputeCapability(int *major, int *minor, CUdevice dev);
/**
 * @disabled - manual client caches primary context state; manual server
 * coordinates retained staging lifecycle
 * @recordowner CONTEXT pctx
 * @param pctx RECV_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuDevicePrimaryCtxRetain(CUcontext *pctx, CUdevice dev);
/**
 * @disabled - manual client caches primary context state; manual server
 * coordinates retained staging lifecycle
 * @param dev SEND_ONLY
 */
CUresult cuDevicePrimaryCtxRelease_v2(CUdevice dev);
/**
 * @param dev SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuDevicePrimaryCtxSetFlags_v2(CUdevice dev, unsigned int flags) {
  lupine_invalidate_primary_ctx_state(virtual_dev);
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param dev SEND_ONLY
 * @param flags RECV_ONLY
 * @param active RECV_ONLY
 */
CUresult cuDevicePrimaryCtxGetState(CUdevice dev, unsigned int *flags,
                                    int *active) {
  if (flags == nullptr || active == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_primary_ctx_state_cache_lookup(lupine_route_remote_conn(route),
                                            virtual_dev, flags, active))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_primary_ctx_state_cache_insert(lupine_route_remote_conn(route),
                                          virtual_dev, *flags, *active);
  return return_value;
}
/**
 * @disabled - manual client caches primary context state; manual server
 * coordinates retained staging lifecycle
 * @param dev SEND_ONLY
 */
CUresult cuDevicePrimaryCtxReset_v2(CUdevice dev);
/**
 * @disabled - manual client and server maintain context ownership state
 * @recordowner CONTEXT pctx
 * @param pctx RECV_ONLY
 * @param flags SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuCtxCreate_v2(CUcontext *pctx, unsigned int flags, CUdevice dev);
/**
 * @param pctx RECV_ONLY
 * @param numParams SEND_ONLY
 * @param paramsArray RECV_ONLY LENGTH:numParams
 * @param flags SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuCtxCreate_v3(CUcontext *pctx, CUexecAffinityParam *paramsArray,
                        int numParams, unsigned int flags, CUdevice dev);
/**
 * @disabled server - manual server coordinates retained staging lifecycle
 * @param ctx SEND_ONLY
 * @blocking - context teardown reports its status to the caller
 */
CUresult cuCtxDestroy_v2(CUcontext ctx) {
  CUcontext lupine_current_before_destroy = nullptr;
  if (cuCtxGetCurrent(&lupine_current_before_destroy) == CUDA_SUCCESS &&
      lupine_current_before_destroy == ctx) {
    cuCtxSetCurrent(nullptr);
  }
  lupine_invalidate_current_context_cache();
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_destroyed_context(ctx);
  lupine_invalidate_current_context_cache();
  return return_value;
}
/**
 * @disabled client - manual client maintains the virtual context stack
 * @param ctx SEND_ONLY
 */
CUresult cuCtxPushCurrent_v2(CUcontext ctx);
/**
 * @disabled client - manual client maintains the virtual context stack
 * @param pctx RECV_ONLY
 */
CUresult cuCtxPopCurrent_v2(CUcontext *pctx);
/**
 * @disabled client - manual client maintains the virtual current context
 * @param ctx SEND_ONLY
 * @blocking - the handwritten client waits for the server
 */
CUresult cuCtxSetCurrent(CUcontext ctx);
/**
 * @disabled client - manual client maintains the virtual current context
 * @param pctx RECV_ONLY
 */
CUresult cuCtxGetCurrent(CUcontext *pctx);
/**
 * @disabled client - manual client resolves the device of the virtual context
 * @param device RECV_ONLY
 */
CUresult cuCtxGetDevice(CUdevice *device);
/**
 * @guard CUDA_VERSION >= 13000
 * @routingkey CONTEXT ctx
 * @param device RECV_ONLY
 * @param ctx SEND_ONLY
 */
CUresult cuCtxGetDevice_v2(CUdevice *device, CUcontext ctx) {
  if (device == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_cuda_is_initialized())
    return CUDA_ERROR_NOT_INITIALIZED;
  if (ctx == nullptr)
    return cuCtxGetDevice(device);
  if (!lupine_route_is_local(route) &&
      lupine_current_context_device_cache_lookup(ctx, device))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (!lupine_route_is_local(route) && return_value == CUDA_SUCCESS) {
    *device = lupine_local_device_for_remote(lupine_route_remote_conn(route),
                                             *device);
    lupine_current_context_device_cache_insert(ctx, *device);
  }
  return return_value;
}
/**
 * @param flags RECV_ONLY
 */
CUresult cuCtxGetFlags(unsigned int *flags);
/**
 * @param ctx SEND_ONLY
 * @param ctxId RECV_ONLY
 */
CUresult cuCtxGetId(CUcontext ctx, unsigned long long *ctxId);
/**
 * @guard CUDA_VERSION >= 12050
 * @param hCtx SEND_ONLY
 * @param hEvent SEND_ONLY
 */
CUresult cuCtxRecordEvent(CUcontext hCtx, CUevent hEvent) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  // Re-recording re-arms the event, so its cached completion is stale.
  // Invalidate after enqueue so an overlapping query cannot retain old state.
  lupine_event_invalidate_completion(&lupine_events, hEvent);
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12050
 * @param hCtx SEND_ONLY
 * @param hEvent SEND_ONLY
 */
CUresult cuCtxWaitEvent(CUcontext hCtx, CUevent hEvent);
/**
 * @synchronize STDOUT
 * @routingkey CURRENT_CONTEXT
 */
CUresult cuCtxSynchronize();
/**
 * @guard CUDA_VERSION >= 13000
 * @synchronize STDOUT
 * @routingkey CONTEXT ctx
 * @param ctx SEND_ONLY
 */
CUresult cuCtxSynchronize_v2(CUcontext ctx);
/**
 * @param limit SEND_ONLY
 * @param value SEND_ONLY
 * @blocking - changing the stack size can wait for running work
 */
CUresult cuCtxSetLimit(CUlimit limit, size_t value);
/**
 * @param pvalue RECV_ONLY
 * @param limit SEND_ONLY
 */
CUresult cuCtxGetLimit(size_t *pvalue, CUlimit limit);
/**
 * @param pconfig RECV_ONLY
 */
CUresult cuCtxGetCacheConfig(CUfunc_cache *pconfig);
/**
 * @param config SEND_ONLY
 */
CUresult cuCtxSetCacheConfig(CUfunc_cache config) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_disable_local_occupancy();
  return return_value;
}
/**
 * @param pConfig RECV_ONLY
 */
CUresult cuCtxGetSharedMemConfig(CUsharedconfig *pConfig);
/**
 * @param config SEND_ONLY
 */
CUresult cuCtxSetSharedMemConfig(CUsharedconfig config);
/**
 * @param ctx SEND_ONLY
 * @param version RECV_ONLY
 */
CUresult cuCtxGetApiVersion(CUcontext ctx, unsigned int *version);
/**
 * @param leastPriority RECV_ONLY
 * @param greatestPriority RECV_ONLY
 */
CUresult cuCtxGetStreamPriorityRange(int *leastPriority, int *greatestPriority);
/**
 */
CUresult cuCtxResetPersistingL2Cache();
/**
 * @param pExecAffinity RECV_ONLY
 * @param type SEND_ONLY
 */
CUresult cuCtxGetExecAffinity(CUexecAffinityParam *pExecAffinity,
                              CUexecAffinityType type);
/**
 * @disabled server - manual server coordinates retained staging lifecycle
 * @param pctx RECV_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuCtxAttach(CUcontext *pctx, unsigned int flags);
/**
 * @disabled server - manual server coordinates retained staging lifecycle
 * @param ctx SEND_ONLY
 * @blocking - context teardown reports its status to the caller
 */
CUresult cuCtxDetach(CUcontext ctx) {
  lupine_invalidate_current_context_cache();
  CUresult return_value = LUPINE_GENERATED_CALL();
  lupine_invalidate_current_context_cache();
  return return_value;
}
/**
 * @disabled - manual client sends mapped file bytes to server
 * @param module RECV_ONLY
 * @param fname SEND_ONLY NULL_TERMINATED
 */
CUresult cuModuleLoad(CUmodule *module, const char *fname);
/**
 * @disabled
 * @param module RECV_ONLY
 * @param image SEND_ONLY
 */
CUresult cuModuleLoadData(CUmodule *module, const void *image);
/**
 * @disabled
 * @param module RECV_ONLY
 * @param image SEND_ONLY NULL_TERMINATED
 * @param numOptions SEND_ONLY
 * @param options SEND_ONLY LENGTH:numOptions
 * @param optionValues SEND_RECV
 */
CUresult cuModuleLoadDataEx(CUmodule *module, const void *image,
                            unsigned int numOptions, CUjit_option *options,
                            void **optionValues);
/**
 * @routingkey MODULE hmod
 * @release MODULE hmod
 * @param hmod SEND_ONLY
 * @blocking - unloading waits for running work, which a held ticket must not
 */
CUresult cuModuleUnload(CUmodule hmod);
/**
 * @param mode RECV_ONLY
 */
CUresult cuModuleGetLoadingMode(CUmoduleLoadingMode *mode) {
  if (mode == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_loading_mode_cache_lookup(lupine_route_remote_conn(route), mode))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_loading_mode_cache_insert(lupine_route_remote_conn(route), *mode);
  return return_value;
}
/**
 * @routingkey MODULE hmod
 * @param hfunc RECV_ONLY
 * @param hmod SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuModuleGetFunction(CUfunction *hfunc, CUmodule hmod,
                             const char *name) {
  if (hfunc == nullptr || name == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_route_is_local(route) &&
      lupine_try_cached_module_function(hmod, name, route, hfunc))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_finish_module_get_function(*hfunc, hmod, name, route);
  return return_value;
}
/**
 * @routingkey MODULE hmod
 * @recordowner DEVICEPTR dptr
 * @param dptr RECV_ONLY NULLABLE
 * @param bytes RECV_ONLY NULLABLE
 * @param hmod SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuModuleGetGlobal_v2(CUdeviceptr *dptr, size_t *bytes, CUmodule hmod,
                              const char *name) {
  size_t global_bytes = 0;
  if (bytes == nullptr && dptr != nullptr)
    bytes = &global_bytes;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr) {
    lupine_note_deviceptr_allocation_route(*dptr, *bytes, route);
    lupine_adopt_managed_global(route, *dptr, *bytes);
  }
  return return_value;
}
/**
 * @disabled - manual client handles JIT option values
 * @param numOptions SEND_ONLY
 * @param options SEND_RECV
 * @param optionValues SEND_RECV
 * @param stateOut SEND_RECV
 */
CUresult cuLinkCreate_v2(unsigned int numOptions, CUjit_option *options,
                         void **optionValues, CUlinkState *stateOut);
/**
 * @disabled - manual client handles JIT option values and input bytes
 * @param state SEND_ONLY
 * @param type SEND_ONLY
 * @param data SEND_ONLY
 * @param size SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 * @param numOptions SEND_ONLY
 * @param options SEND_ONLY LENGTH:numOptions
 * @param optionValues SEND_ONLY LENGTH:numOptions
 */
CUresult cuLinkAddData_v2(CUlinkState state, CUjitInputType type, void *data,
                          size_t size, const char *name,
                          unsigned int numOptions, CUjit_option *options,
                          void **optionValues);
/**
 * @disabled none - manual client sends the file's bytes as cuLinkAddData_v2
 * @param state SEND_ONLY
 * @param type SEND_ONLY
 * @param path SEND_ONLY NULL_TERMINATED
 * @param numOptions SEND_ONLY
 * @param options SEND_ONLY LENGTH:numOptions
 * @param optionValues SEND_ONLY LENGTH:numOptions
 */
CUresult cuLinkAddFile_v2(CUlinkState state, CUjitInputType type,
                          const char *path, unsigned int numOptions,
                          CUjit_option *options, void **optionValues);
/**
 * @disabled - manual client owns returned cubin storage
 * @param state SEND_ONLY
 * @param cubinOut RECV_ONLY
 * @param sizeOut RECV_ONLY
 */
CUresult cuLinkComplete(CUlinkState state, void **cubinOut, size_t *sizeOut);
/**
 * @disabled - manual client clears JIT state
 * @param state SEND_ONLY
 */
CUresult cuLinkDestroy(CUlinkState state);
/**
 * @param pTexRef RECV_ONLY
 * @param hmod SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuModuleGetTexRef(CUtexref *pTexRef, CUmodule hmod, const char *name);
/**
 * @param pSurfRef RECV_ONLY
 * @param hmod SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuModuleGetSurfRef(CUsurfref *pSurfRef, CUmodule hmod,
                            const char *name);
/**
 * @disabled
 * @param library RECV_ONLY
 * @param code SEND_ONLY
 * @param numJitOptions SEND_ONLY
 * @param jitOptions SEND_ONLY LENGTH:numJitOptions
 * @param jitOptionsValues SEND_ONLY LENGTH:numJitOptions
 * @param numLibraryOptions SEND_ONLY
 * @param libraryOptions SEND_ONLY LENGTH:numLibraryOptions
 * @param libraryOptionValues SEND_ONLY LENGTH:numLibraryOptions
 */
CUresult cuLibraryLoadData(CUlibrary *library, const void *code,
                           CUjit_option *jitOptions, void **jitOptionsValues,
                           unsigned int numJitOptions,
                           CUlibraryOption *libraryOptions,
                           void **libraryOptionValues,
                           unsigned int numLibraryOptions);
/**
 * @disabled server - manual server keeps the library loaded, see the handler
 * @routingkey LIBRARY library
 * @release LIBRARY library
 * @param library SEND_ONLY
 */
CUresult cuLibraryUnload(CUlibrary library);
/**
 * @routingkey LIBRARY library
 * @param pKernel RECV_ONLY
 * @param library SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuLibraryGetKernel(CUkernel *pKernel, CUlibrary library,
                            const char *name) {
  if (pKernel == nullptr || name == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_route_is_local(route) &&
      lupine_try_cached_library_kernel(library, name, pKernel))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    return_value =
        lupine_record_library_kernel(*pKernel, library, name, route);
  return return_value;
}
/**
 * @routingkey CURRENT_CONTEXT
 * @recordowner MODULE pMod
 * @recordparent LIBRARY pMod library
 * @param pMod RECV_ONLY
 * @param library SEND_ONLY
 */
CUresult cuLibraryGetModule(CUmodule *pMod, CUlibrary library) {
  if (pMod == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult resolved =
      lupine_load_recorded_library_on_route(library, route, &library);
  if (resolved != CUDA_SUCCESS)
    return resolved;
  if (!lupine_route_is_local(route) &&
      lupine_try_cached_library_module(library, pMod)) {
    lupine_note_module_owner_route(*pMod, route);
    lupine_record_library_module(*pMod, library);
    return CUDA_SUCCESS;
  }
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param pFunc RECV_ONLY
 * @param kernel SEND_ONLY
 */
CUresult cuKernelGetFunction(CUfunction *pFunc, CUkernel kernel) {
  CUcontext current_context = nullptr;
  CUfunction staged_func = nullptr;
  CUfunction *caller_func = pFunc;
  CUresult status = lupine_prepare_kernel_get_function(
      caller_func, &kernel, &route, &current_context);
  if (status != CUDA_ERROR_NOT_READY)
    return status;
  pFunc = &staged_func;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return_value = lupine_finish_kernel_get_function(
      return_value, route, current_context, kernel, staged_func, caller_func);
  return return_value;
}
/**
 * @routingkey FUNCTION kernel
 * @recordowner LIBRARY pLib
 * @param pLib RECV_ONLY
 * @param kernel SEND_ONLY
 */
CUresult cuKernelGetLibrary(CUlibrary *pLib, CUkernel kernel) {
  if (pLib == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_try_cached_kernel_library(kernel, pLib))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @disabled client - manual client caches the parameter layout per kernel
 * @routingkey FUNCTION kernel
 * @param kernel SEND_ONLY
 * @param paramIndex SEND_ONLY
 * @param paramOffset RECV_ONLY
 * @param paramSize RECV_ONLY
 */
CUresult cuKernelGetParamInfo(CUkernel kernel, size_t paramIndex,
                              size_t *paramOffset, size_t *paramSize);
/**
 * @disabled client - manual client caches the parameter layout per function
 * @routingkey FUNCTION func
 * @param func SEND_ONLY
 * @param paramIndex SEND_ONLY
 * @param paramOffset RECV_ONLY
 * @param paramSize RECV_ONLY
 */
CUresult cuFuncGetParamInfo(CUfunction func, size_t paramIndex,
                            size_t *paramOffset, size_t *paramSize);
/**
 * @routingkey CURRENT_CONTEXT
 * @recordowner DEVICEPTR dptr
 * @param dptr RECV_ONLY NULLABLE
 * @param bytes RECV_ONLY NULLABLE
 * @param library SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuLibraryGetGlobal(CUdeviceptr *dptr, size_t *bytes, CUlibrary library,
                            const char *name) {
  CUresult resolved =
      lupine_load_recorded_library_on_route(library, route, &library);
  if (resolved != CUDA_SUCCESS)
    return resolved;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr && bytes != nullptr)
    lupine_note_deviceptr_allocation_route(*dptr, *bytes, route);
  return return_value;
}
/**
 * @routingkey LIBRARY library
 * @recordowner DEVICEPTR dptr
 * @param dptr RECV_ONLY NULLABLE
 * @param bytes RECV_ONLY NULLABLE
 * @param library SEND_ONLY
 * @param name SEND_ONLY NULL_TERMINATED
 */
CUresult cuLibraryGetManaged(CUdeviceptr *dptr, size_t *bytes,
                             CUlibrary library, const char *name) {
  size_t global_bytes = 0;
  if (bytes == nullptr && dptr != nullptr)
    bytes = &global_bytes;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr) {
    lupine_note_deviceptr_allocation_route(*dptr, *bytes, route);
    lupine_adopt_managed_global(route, *dptr, *bytes);
  }
  return return_value;
}
/**
 * @routingkey LIBRARY library
 * @param fptr RECV_ONLY
 * @param library SEND_ONLY
 * @param symbol SEND_ONLY NULL_TERMINATED
 */
CUresult cuLibraryGetUnifiedFunction(void **fptr, CUlibrary library,
                                     const char *symbol);
/**
 * @param pi RECV_ONLY
 * @param attrib SEND_ONLY
 * @param kernel SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuKernelGetAttribute(int *pi, CUfunction_attribute attrib,
                              CUkernel kernel, CUdevice dev) {
  if (pi == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult resolved = lupine_resolve_kernel_for_route(&kernel, route);
  if (resolved != CUDA_SUCCESS)
    return resolved;
  lupine_kernel_attribute_key key{lupine_route_identity(route), kernel,
                                  (int)attrib, (int)dev};
  if (!lupine_route_is_local(route) && lupine_attribute_get(key, *pi))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_attribute_set(key, *pi);
  return return_value;
}
/**
 * @param attrib SEND_ONLY
 * @param val SEND_ONLY
 * @param kernel SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuKernelSetAttribute(CUfunction_attribute attrib, int val,
                              CUkernel kernel, CUdevice dev) {
  if (lupine_function_attribute_set_rejected(attrib, val))
    return CUDA_ERROR_INVALID_VALUE;
  CUresult resolved = lupine_resolve_kernel_for_route(&kernel, route);
  if (resolved != CUDA_SUCCESS)
    return resolved;
  lupine_kernel_attribute_key key{lupine_route_identity(route), kernel,
                                  (int)attrib, (int)dev};
  int cached = 0;
  if (lupine_attribute_get(key, cached, lupine_attribute_source::set) &&
      cached == val)
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_attribute_set(key, val, lupine_attribute_source::set);
  return return_value;
}
/**
 * @param kernel SEND_ONLY
 * @param config SEND_ONLY
 * @param dev SEND_ONLY
 */
CUresult cuKernelSetCacheConfig(CUkernel kernel, CUfunc_cache config,
                                CUdevice dev) {
  CUresult resolved = lupine_resolve_kernel_for_route(&kernel, route);
  if (resolved != CUDA_SUCCESS)
    return resolved;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_disable_local_occupancy();
  return return_value;
}
/**
 * @routingkey FUNCTION hfunc
 * @retain name hfunc
 * @param name RECV_ONLY NULL_TERMINATED
 * @param hfunc SEND_ONLY
 */
CUresult cuKernelGetName(const char **name, CUkernel hfunc);
/**
 * @routingkey CURRENT_CONTEXT
 * @param free SEND_RECV
 * @param total SEND_RECV
 */
CUresult cuMemGetInfo_v2(size_t *free, size_t *total);
/**
 * @routingkey CURRENT_CONTEXT
 * @param dptr SEND_RECV
 * @param bytesize SEND_ONLY
 */
CUresult cuMemAlloc_v2(CUdeviceptr *dptr, size_t bytesize) {
  uint64_t alloc_epoch = lupine_lane_context_cache_epoch();
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr)
    return_value = lupine_record_disjoint_allocation(
        dptr, bytesize, route, alloc_epoch,
        [&] { return cuMemAlloc_v2(dptr, bytesize); });
  return return_value;
}
/**
 * @routingkey CURRENT_CONTEXT
 * @param dptr SEND_RECV
 * @param pPitch SEND_RECV
 * @param WidthInBytes SEND_ONLY
 * @param Height SEND_ONLY
 * @param ElementSizeBytes SEND_ONLY
 */
CUresult cuMemAllocPitch_v2(CUdeviceptr *dptr, size_t *pPitch,
                            size_t WidthInBytes, size_t Height,
                            unsigned int ElementSizeBytes) {
  uint64_t alloc_epoch = lupine_lane_context_cache_epoch();
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr) {
    size_t allocation_size = 0;
    if (pPitch != nullptr)
      allocation_size = (*pPitch) * Height;
    else
      allocation_size = WidthInBytes * Height;
    return_value = lupine_record_disjoint_allocation(
        dptr, allocation_size, route, alloc_epoch, [&] {
          return cuMemAllocPitch_v2(dptr, pPitch, WidthInBytes, Height,
                                    ElementSizeBytes);
        });
  }
  return return_value;
}
/**
 * @disabled - manual client handles managed host alias; manual server releases
 * identity-mapped allocations
 * @param dptr SEND_ONLY
 */
CUresult cuMemFree_v2(CUdeviceptr dptr);
/**
 * @routingkey DEVICEPTR dptr
 * @param pbase RECV_ONLY NULLABLE
 * @param psize RECV_ONLY NULLABLE
 * @param dptr SEND_ONLY
 */
CUresult cuMemGetAddressRange_v2(CUdeviceptr *pbase, size_t *psize,
                                 CUdeviceptr dptr);
/**
 * @disabled client - manual client substitutes a local faulting address
 * @param pp SEND_RECV
 * @param bytesize SEND_ONLY
 */
CUresult cuMemAllocHost_v2(void **pp, size_t bytesize);
/**
 * @disabled - manual client frees the substituted local address; manual server
 * releases identity-mapped allocations
 * @param p SEND_ONLY
 */
CUresult cuMemFreeHost(void *p);
/**
 * @disabled - manual client substitutes a local faulting address; manual server
 * returns the mapped device alias
 * @param pp SEND_RECV
 * @param bytesize SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuMemHostAlloc(void **pp, size_t bytesize, unsigned int Flags);
/**
 * @disabled client - manual client translates local host pointers
 * @param pdptr SEND_RECV
 * @param p SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuMemHostGetDevicePointer_v2(CUdeviceptr *pdptr, void *p,
                                      unsigned int Flags);
/**
 * @disabled - client-local host allocation
 * @param pFlags SEND_RECV
 * @param p SEND_ONLY
 */
CUresult cuMemHostGetFlags(unsigned int *pFlags, void *p);
/**
 * @disabled - manual client creates managed host alias; manual server allocates
 * in the negotiated VA arena
 * @param dptr SEND_RECV
 * @param bytesize SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuMemAllocManaged(CUdeviceptr *dptr, size_t bytesize,
                           unsigned int flags);
/**
 * @routingkey ALL dev
 * @param dev RECV_ONLY NULLABLE
 * @param pciBusId SEND_ONLY NULL_TERMINATED
 */
CUresult cuDeviceGetByPCIBusId(CUdevice *dev, const char *pciBusId);
/**
 * @param len SEND_ONLY
 * @param pciBusId RECV_ONLY LENGTH:len
 * @param dev SEND_ONLY
 */
CUresult cuDeviceGetPCIBusId(char *pciBusId, int len, CUdevice dev);
/**
 * @param pHandle SEND_RECV
 * @param event SEND_ONLY
 */
CUresult cuIpcGetEventHandle(CUipcEventHandle *pHandle, CUevent event);
/**
 * @param phEvent SEND_RECV
 * @param handle SEND_ONLY
 */
CUresult cuIpcOpenEventHandle(CUevent *phEvent, CUipcEventHandle handle);
/**
 * @param pHandle SEND_RECV
 * @param dptr SEND_ONLY
 */
CUresult cuIpcGetMemHandle(CUipcMemHandle *pHandle, CUdeviceptr dptr);
/**
 * @param pdptr SEND_RECV
 * @param handle SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuIpcOpenMemHandle_v2(CUdeviceptr *pdptr, CUipcMemHandle handle,
                               unsigned int Flags);
/**
 * @param dptr SEND_ONLY
 * @blocking - tearing it down can wait for the GPU, which a held ticket must not
 */
CUresult cuIpcCloseMemHandle(CUdeviceptr dptr);
/**
 * @disabled client
 * @routingkey DEVICEPTR dst
 * @crossservercopy dst src ByteCount
 * @param dst SEND_ONLY
 * @param src SEND_ONLY
 * @param ByteCount SEND_ONLY
 */
CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t ByteCount);
/**
 * @crossservercopy dstDevice srcDevice ByteCount
 * @param dstDevice SEND_ONLY
 * @param dstContext SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param srcContext SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @blocking - the server's copy waits for the stream; a ticket must not
 */
CUresult cuMemcpyPeer(CUdeviceptr dstDevice, CUcontext dstContext,
                      CUdeviceptr srcDevice, CUcontext srcContext,
                      size_t ByteCount);
/**
 * @disabled - manual client/server pipeline large host-to-device copies
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param srcHost SEND_ONLY LENGTH:ByteCount
 */
CUresult cuMemcpyHtoD_v2(CUdeviceptr dstDevice, const void *srcHost,
                         size_t ByteCount);
/**
 * @disabled - manual client/server chunk large host-copy responses
 * @routingkey DEVICEPTR srcDevice
 * @param srcDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param dstHost RECV_ONLY LENGTH:ByteCount
 */
CUresult cuMemcpyDtoH_v2(void *dstHost, CUdeviceptr srcDevice,
                         size_t ByteCount);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @crossservercopy dstDevice srcDevice ByteCount
 * @param dstDevice SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 */
CUresult cuMemcpyDtoD_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                         size_t ByteCount);
/**
 * @routingkey DEVICEPTR srcDevice
 * @param dstArray SEND_ONLY
 * @param dstOffset SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @blocking - the server's copy waits for the stream; a ticket must not
 */
CUresult cuMemcpyDtoA_v2(CUarray dstArray, size_t dstOffset,
                         CUdeviceptr srcDevice, size_t ByteCount);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param srcArray SEND_ONLY
 * @param srcOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @blocking - the server's copy waits for the stream; a ticket must not
 */
CUresult cuMemcpyAtoD_v2(CUdeviceptr dstDevice, CUarray srcArray,
                         size_t srcOffset, size_t ByteCount);
/**
 * @disabled - manual client/server pipeline large host-to-array copies
 * @param dstArray SEND_ONLY
 * @param dstOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param srcHost SEND_ONLY LENGTH:ByteCount
 */
CUresult cuMemcpyHtoA_v2(CUarray dstArray, size_t dstOffset,
                         const void *srcHost, size_t ByteCount);
/**
 * @disabled - manual client/server chunk large host-copy responses
 * @param srcArray SEND_ONLY
 * @param srcOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param dstHost RECV_ONLY LENGTH:ByteCount
 */
CUresult cuMemcpyAtoH_v2(void *dstHost, CUarray srcArray, size_t srcOffset,
                         size_t ByteCount);
/**
 * @param dstArray SEND_ONLY
 * @param dstOffset SEND_ONLY
 * @param srcArray SEND_ONLY
 * @param srcOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @blocking - the server's copy waits for the stream; a ticket must not
 */
CUresult cuMemcpyAtoA_v2(CUarray dstArray, size_t dstOffset, CUarray srcArray,
                         size_t srcOffset, size_t ByteCount);
/**
 * @disabled
 * @param pCopy SEND_ONLY DEREF
 */
CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *pCopy);
/**
 * @disabled
 * @param pCopy SEND_ONLY DEREF
 */
CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *pCopy);
/**
 * @disabled
 * @param pCopy SEND_ONLY
 */
CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *pCopy);
/**
 * @disabled
 * @param pCopy SEND_ONLY
 */
CUresult cuMemcpy3DPeer(const CUDA_MEMCPY3D_PEER *pCopy);
/**
 * @crossservercopy dstDevice srcDevice ByteCount STREAM:hStream ASYNC
 * @param dstDevice SEND_ONLY
 * @param dstContext SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param srcContext SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpyPeerAsync(CUdeviceptr dstDevice, CUcontext dstContext,
                           CUdeviceptr srcDevice, CUcontext srcContext,
                           size_t ByteCount, CUstream hStream);
/**
 * @disabled - manual client matches manual server stream-before-payload framing
 * @routingkey DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param srcHost SEND_ONLY LENGTH:ByteCount
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpyHtoDAsync_v2(CUdeviceptr dstDevice, const void *srcHost,
                              size_t ByteCount, CUstream hStream);
/**
 * @disabled - manual client sends destination host pointer for capture
 * callbacks
 * @param srcDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param dstHost RECV_ONLY LENGTH:ByteCount
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpyDtoHAsync_v2(void *dstHost, CUdeviceptr srcDevice,
                              size_t ByteCount, CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @crossservercopy dstDevice srcDevice ByteCount STREAM:hStream ASYNC
 * @param dstDevice SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpyDtoDAsync_v2(CUdeviceptr dstDevice, CUdeviceptr srcDevice,
                              size_t ByteCount, CUstream hStream);
/**
 * @disabled - manual client/server pipeline large host-to-array copies
 * @param dstArray SEND_ONLY
 * @param dstOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param srcHost SEND_ONLY LENGTH:ByteCount
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpyHtoAAsync_v2(CUarray dstArray, size_t dstOffset,
                              const void *srcHost, size_t ByteCount,
                              CUstream hStream);
/**
 * @disabled - manual client/server chunk large host-copy responses
 * @param srcArray SEND_ONLY
 * @param srcOffset SEND_ONLY
 * @param ByteCount SEND_ONLY
 * @param hStream SEND_ONLY
 * @param dstHost RECV_ONLY LENGTH:ByteCount
 */
CUresult cuMemcpyAtoHAsync_v2(void *dstHost, CUarray srcArray, size_t srcOffset,
                              size_t ByteCount, CUstream hStream);
/**
 * @disabled
 * @param pCopy SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *pCopy, CUstream hStream);
/**
 * @disabled
 * @param pCopy SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *pCopy, CUstream hStream);
/**
 * @disabled
 * @param pCopy SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemcpy3DPeerAsync(const CUDA_MEMCPY3D_PEER *pCopy, CUstream hStream);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param uc SEND_ONLY
 * @param N SEND_ONLY
 */
CUresult cuMemsetD8_v2(CUdeviceptr dstDevice, unsigned char uc, size_t N);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param us SEND_ONLY
 * @param N SEND_ONLY
 */
CUresult cuMemsetD16_v2(CUdeviceptr dstDevice, unsigned short us, size_t N);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param ui SEND_ONLY
 * @param N SEND_ONLY
 */
CUresult cuMemsetD32_v2(CUdeviceptr dstDevice, unsigned int ui, size_t N);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param uc SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 */
CUresult cuMemsetD2D8_v2(CUdeviceptr dstDevice, size_t dstPitch,
                         unsigned char uc, size_t Width, size_t Height);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param us SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 */
CUresult cuMemsetD2D16_v2(CUdeviceptr dstDevice, size_t dstPitch,
                          unsigned short us, size_t Width, size_t Height);
/**
 * @synchronize
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param ui SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 */
CUresult cuMemsetD2D32_v2(CUdeviceptr dstDevice, size_t dstPitch,
                          unsigned int ui, size_t Width, size_t Height);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param uc SEND_ONLY
 * @param N SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD8Async(CUdeviceptr dstDevice, unsigned char uc, size_t N,
                         CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param us SEND_ONLY
 * @param N SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD16Async(CUdeviceptr dstDevice, unsigned short us, size_t N,
                          CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param ui SEND_ONLY
 * @param N SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD32Async(CUdeviceptr dstDevice, unsigned int ui, size_t N,
                          CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param uc SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD2D8Async(CUdeviceptr dstDevice, size_t dstPitch,
                           unsigned char uc, size_t Width, size_t Height,
                           CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param us SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD2D16Async(CUdeviceptr dstDevice, size_t dstPitch,
                            unsigned short us, size_t Width, size_t Height,
                            CUstream hStream);
/**
 * @routingkey DEVICEPTR dstDevice
 * @synchronize DEVICEPTR dstDevice
 * @param dstDevice SEND_ONLY
 * @param dstPitch SEND_ONLY
 * @param ui SEND_ONLY
 * @param Width SEND_ONLY
 * @param Height SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemsetD2D32Async(CUdeviceptr dstDevice, size_t dstPitch,
                            unsigned int ui, size_t Width, size_t Height,
                            CUstream hStream);
/**
 * @param pHandle SEND_RECV
 * @param pAllocateArray SEND_ONLY DEREF
 */
CUresult cuArrayCreate_v2(CUarray *pHandle,
                          const CUDA_ARRAY_DESCRIPTOR *pAllocateArray);
/**
 * @param pArrayDescriptor SEND_RECV
 * @param hArray SEND_ONLY
 */
CUresult cuArrayGetDescriptor_v2(CUDA_ARRAY_DESCRIPTOR *pArrayDescriptor,
                                 CUarray hArray);
/**
 * @param sparseProperties SEND_RECV
 * @param array SEND_ONLY
 */
CUresult
cuArrayGetSparseProperties(CUDA_ARRAY_SPARSE_PROPERTIES *sparseProperties,
                           CUarray array);
/**
 * @param sparseProperties SEND_RECV
 * @param mipmap SEND_ONLY
 */
CUresult cuMipmappedArrayGetSparseProperties(
    CUDA_ARRAY_SPARSE_PROPERTIES *sparseProperties, CUmipmappedArray mipmap);
/**
 * @param memoryRequirements SEND_RECV
 * @param array SEND_ONLY
 * @param device SEND_ONLY
 */
CUresult
cuArrayGetMemoryRequirements(CUDA_ARRAY_MEMORY_REQUIREMENTS *memoryRequirements,
                             CUarray array, CUdevice device);
/**
 * @param memoryRequirements SEND_RECV
 * @param mipmap SEND_ONLY
 * @param device SEND_ONLY
 */
CUresult cuMipmappedArrayGetMemoryRequirements(
    CUDA_ARRAY_MEMORY_REQUIREMENTS *memoryRequirements, CUmipmappedArray mipmap,
    CUdevice device);
/**
 * @param pPlaneArray SEND_RECV
 * @param hArray SEND_ONLY
 * @param planeIdx SEND_ONLY
 */
CUresult cuArrayGetPlane(CUarray *pPlaneArray, CUarray hArray,
                         unsigned int planeIdx);
/**
 * @param hArray SEND_ONLY
 * @blocking - tearing it down can wait for the GPU, which a held ticket must not
 */
CUresult cuArrayDestroy(CUarray hArray);
/**
 * @param pHandle SEND_RECV
 * @param pAllocateArray SEND_ONLY DEREF
 */
CUresult cuArray3DCreate_v2(CUarray *pHandle,
                            const CUDA_ARRAY3D_DESCRIPTOR *pAllocateArray);
/**
 * @param pArrayDescriptor SEND_RECV
 * @param hArray SEND_ONLY
 */
CUresult cuArray3DGetDescriptor_v2(CUDA_ARRAY3D_DESCRIPTOR *pArrayDescriptor,
                                   CUarray hArray);
/**
 * @param pHandle SEND_RECV
 * @param pMipmappedArrayDesc SEND_ONLY DEREF
 * @param numMipmapLevels SEND_ONLY
 */
CUresult
cuMipmappedArrayCreate(CUmipmappedArray *pHandle,
                       const CUDA_ARRAY3D_DESCRIPTOR *pMipmappedArrayDesc,
                       unsigned int numMipmapLevels);
/**
 * @param pLevelArray SEND_RECV
 * @param hMipmappedArray SEND_ONLY
 * @param level SEND_ONLY
 */
CUresult cuMipmappedArrayGetLevel(CUarray *pLevelArray,
                                  CUmipmappedArray hMipmappedArray,
                                  unsigned int level);
/**
 * @param hMipmappedArray SEND_ONLY
 * @blocking - tearing it down can wait for the GPU, which a held ticket must not
 */
CUresult cuMipmappedArrayDestroy(CUmipmappedArray hMipmappedArray);
/**
 * @param dptr SEND_ONLY
 * @param size SEND_ONLY
 * @param handleType SEND_ONLY
 * @param flags SEND_ONLY
 * @param handle RECV_ONLY SIZE:4
 */
CUresult cuMemGetHandleForAddressRange(void *handle, CUdeviceptr dptr,
                                       size_t size,
                                       CUmemRangeHandleType handleType,
                                       unsigned long long flags);
/**
 * @param ptr SEND_RECV
 * @param size SEND_ONLY
 * @param alignment SEND_ONLY
 * @param addr SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuMemAddressReserve(CUdeviceptr *ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags);
/**
 * @param ptr SEND_ONLY
 * @param size SEND_ONLY
 */
CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size);
/**
 * @param handle RECV_ONLY
 * @param size SEND_ONLY
 * @param prop SEND_ONLY DEREF
 * @param flags SEND_ONLY
 */
CUresult cuMemCreate(CUmemGenericAllocationHandle *handle, size_t size,
                     const CUmemAllocationProp *prop,
                     unsigned long long flags) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_note_host_memory_handle(*handle, prop, route);
  return return_value;
}
/**
 * @param handle SEND_ONLY
 */
CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_host_memory_handle(handle);
  return return_value;
}
/**
 * @param ptr SEND_ONLY
 * @param size SEND_ONLY
 * @param offset SEND_ONLY
 * @param handle SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  CUmemGenericAllocationHandle handle,
                  unsigned long long flags) {
  void *host_view = nullptr;
  CUresult view_result =
      lupine_vmm_map_host_view(route, ptr, size, handle, &host_view);
  if (view_result != CUDA_SUCCESS)
    return view_result;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return_value =
      lupine_vmm_finish_host_view(route, ptr, size, host_view, return_value);
  return return_value;
}
/**
 * @param count SEND_ONLY
 * @param mapInfoList SEND_ONLY LENGTH:count
 * @param hStream SEND_ONLY
 */
CUresult cuMemMapArrayAsync(CUarrayMapInfo *mapInfoList, unsigned int count,
                            CUstream hStream);
/**
 * @param ptr SEND_ONLY
 * @param size SEND_ONLY
 */
CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
  CUresult view_result = lupine_vmm_drop_host_views(route, ptr, size);
  if (view_result != CUDA_SUCCESS)
    return view_result;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param ptr SEND_ONLY
 * @param size SEND_ONLY
 * @param count SEND_ONLY
 * @param desc SEND_ONLY LENGTH:count
 */
CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size,
                        const CUmemAccessDesc *desc, size_t count);
/**
 * @param flags RECV_ONLY
 * @param location SEND_ONLY DEREF
 * @param ptr SEND_ONLY
 */
CUresult cuMemGetAccess(unsigned long long *flags,
                        const CUmemLocation *location, CUdeviceptr ptr);
/**
 * @disabled - POSIX fds cross the wire via the IPC fd broker
 */
CUresult cuMemExportToShareableHandle(void *shareableHandle,
                                      CUmemGenericAllocationHandle handle,
                                      CUmemAllocationHandleType handleType,
                                      unsigned long long flags);
/**
 * @disabled - POSIX fds cross the wire via the IPC fd broker
 */
CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *handle,
                                        void *osHandle,
                                        CUmemAllocationHandleType shHandleType);
/**
 * @param granularity RECV_ONLY
 * @param prop SEND_ONLY DEREF
 * @param option SEND_ONLY
 */
CUresult cuMemGetAllocationGranularity(size_t *granularity,
                                       const CUmemAllocationProp *prop,
                                       CUmemAllocationGranularity_flags option);
/**
 * @param prop SEND_RECV
 * @param handle SEND_ONLY
 */
CUresult
cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *prop,
                                       CUmemGenericAllocationHandle handle);
/**
 * @param handle RECV_ONLY
 * @param addr SEND_ONLY
 */
CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *handle,
                                     void *addr);
/**
 * @routingkey DEVICEPTR dptr
 * @param dptr SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream hStream) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_deviceptr_owner(dptr);
  return return_value;
}
/**
 * @routingkey STREAM hStream
 * @recordowner DEVICEPTR dptr
 * @param dptr SEND_RECV
 * @param bytesize SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemAllocAsync(CUdeviceptr *dptr, size_t bytesize, CUstream hStream) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr)
    lupine_note_deviceptr_allocation_route(*dptr, bytesize, route);
  return return_value;
}
/**
 * @param pool SEND_ONLY
 * @param minBytesToKeep SEND_ONLY
 */
CUresult cuMemPoolTrimTo(CUmemoryPool pool, size_t minBytesToKeep);
/**
 * @param pool SEND_ONLY
 * @param attr SEND_ONLY
 * @param value SEND_ONLY SIZE:8
 */
CUresult cuMemPoolSetAttribute(CUmemoryPool pool, CUmemPool_attribute attr,
                               void *value) {
  size_t value_size = 0;
  if (value == nullptr || !lupine_mem_pool_attribute_size(attr, &value_size))
    return CUDA_ERROR_INVALID_VALUE;
  cuuint64_t staged = 0;
  memcpy(&staged, value, value_size);
  value = &staged;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param pool SEND_ONLY
 * @param attr SEND_ONLY
 * @param value RECV_ONLY SIZE:8
 */
CUresult cuMemPoolGetAttribute(CUmemoryPool pool, CUmemPool_attribute attr,
                               void *value) {
  size_t value_size = 0;
  if (value == nullptr || !lupine_mem_pool_attribute_size(attr, &value_size))
    return CUDA_ERROR_INVALID_VALUE;
  void *caller_value = value;
  cuuint64_t staged = 0;
  value = &staged;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    memcpy(caller_value, &staged, value_size);
  return return_value;
}
/**
 * @param pool SEND_ONLY
 * @param map SEND_ONLY LENGTH:count
 * @param count SEND_ONLY
 */
CUresult cuMemPoolSetAccess(CUmemoryPool pool, const CUmemAccessDesc *map,
                            size_t count) {
  if (count > SIZE_MAX / sizeof(*map) || (count != 0 && map == nullptr))
    return CUDA_ERROR_INVALID_VALUE;
  std::vector<CUmemAccessDesc> route_map;
  if (count != 0)
    route_map.assign(map, map + count);
  for (auto &desc : route_map) {
    CUresult status = lupine_translate_mem_location(route, desc.location);
    if (status != CUDA_SUCCESS)
      return status;
  }
  map = route_map.data();
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param flags RECV_ONLY
 * @param memPool SEND_ONLY
 * @param location SEND_ONLY DEREF
 */
CUresult cuMemPoolGetAccess(CUmemAccess_flags *flags, CUmemoryPool memPool,
                            CUmemLocation *location) {
  if (flags == nullptr || location == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUmemLocation route_location = *location;
  CUresult status = lupine_translate_mem_location(route, route_location);
  if (status != CUDA_SUCCESS)
    return status;
  location = &route_location;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @recordowner MEMORY_POOL pool
 * @param pool SEND_RECV
 * @param poolProps SEND_ONLY DEREF
 */
CUresult cuMemPoolCreate(CUmemoryPool *pool, const CUmemPoolProps *poolProps) {
  if (pool == nullptr || poolProps == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUmemPoolProps route_props = *poolProps;
  if (route_props.location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
    CUdevice device = route_props.location.id;
    route = lupine_route_for_device(&device);
    if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
      return CUDA_ERROR_INVALID_DEVICE;
    route_props.location.id = device;
  }
  poolProps = &route_props;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param pool SEND_ONLY
 */
CUresult cuMemPoolDestroy(CUmemoryPool pool);
/**
 * @routingkey STREAM hStream
 * @recordowner DEVICEPTR dptr
 * @param dptr SEND_RECV
 * @param bytesize SEND_ONLY
 * @param pool SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemAllocFromPoolAsync(CUdeviceptr *dptr, size_t bytesize,
                                 CUmemoryPool pool, CUstream hStream) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && dptr != nullptr)
    lupine_note_deviceptr_allocation_route(*dptr, bytesize, route);
  return return_value;
}
/**
 * @disabled - POSIX fds cross the wire via the IPC fd broker
 */
CUresult cuMemPoolExportToShareableHandle(void *handle_out, CUmemoryPool pool,
                                          CUmemAllocationHandleType handleType,
                                          unsigned long long flags);
/**
 * @disabled - POSIX fds cross the wire via the IPC fd broker
 */
CUresult
cuMemPoolImportFromShareableHandle(CUmemoryPool *pool_out, void *handle,
                                   CUmemAllocationHandleType handleType,
                                   unsigned long long flags);
/**
 * @param shareData_out SEND_RECV
 * @param ptr SEND_ONLY
 */
CUresult cuMemPoolExportPointer(CUmemPoolPtrExportData *shareData_out,
                                CUdeviceptr ptr);
/**
 * @param ptr_out SEND_RECV
 * @param pool SEND_ONLY
 * @param shareData SEND_RECV
 */
CUresult cuMemPoolImportPointer(CUdeviceptr *ptr_out, CUmemoryPool pool,
                                CUmemPoolPtrExportData *shareData);
/**
 * @routingkey DEVICEPTR ptr
 * @param data SEND_RECV SIZE:16
 * @param attribute SEND_ONLY
 * @param ptr SEND_ONLY
 */
CUresult cuPointerGetAttribute(void *data, CUpointer_attribute attribute,
                               CUdeviceptr ptr) {
  size_t value_size = 0;
  if (data == nullptr || !lupine_pointer_attribute_size(attribute, &value_size))
    return CUDA_ERROR_INVALID_VALUE;
  lupine_pointer_query_context query = lupine_resolve_pointer_query(ptr);
  ptr = query.query_ptr;
  route = lupine_route_for_deviceptr(ptr);
  if (!lupine_route_is_local(route) && query.managed_alias &&
      attribute == CU_POINTER_ATTRIBUTE_HOST_POINTER) {
    void *host = reinterpret_cast<void *>(query.orig_ptr);
    memcpy(data, &host, sizeof(host));
    return CUDA_SUCCESS;
  }
  if (!lupine_route_is_local(route) && !query.tracked_host &&
      attribute == CU_POINTER_ATTRIBUTE_DEVICE_POINTER &&
      lupine_deviceptr_is_direct_in_current_context(ptr, route)) {
    memcpy(data, &ptr, sizeof(ptr));
    return CUDA_SUCCESS;
  }
  void *caller_data = data;
  unsigned char staged[16] = {};
  memcpy(staged, caller_data, value_size);
  data = staged;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_fixup_pointer_attribute_value(query, attribute, staged);
  memcpy(caller_data, staged, value_size);
  return return_value;
}
#ifdef cuMemPrefetchAsync
#undef cuMemPrefetchAsync
#endif
/**
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 * @param dstDevice SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemPrefetchAsync(CUdeviceptr devPtr, size_t count,
                            CUdevice dstDevice, CUstream hStream) {
  if (dstDevice != CU_DEVICE_CPU) {
    route = lupine_route_for_device(&dstDevice);
    if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
      return CUDA_ERROR_INVALID_DEVICE;
  } else if (hStream != nullptr) {
    route = lupine_route_for_stream(hStream);
  }
  if (hStream != nullptr &&
      !lupine_routes_share_server(route, lupine_route_for_stream(hStream)))
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_route_is_local(route) && lupine_is_managed_host_alias(devPtr))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12020
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 * @param location SEND_ONLY
 * @param flags SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuMemPrefetchAsync_v2(CUdeviceptr devPtr, size_t count,
                               CUmemLocation location, unsigned int flags,
                               CUstream hStream) {
  if (location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
    CUdevice route_device = location.id;
    route = lupine_route_for_device(&route_device);
    if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
      return CUDA_ERROR_INVALID_DEVICE;
    location.id = route_device;
  } else if (hStream != nullptr) {
    route = lupine_route_for_stream(hStream);
  }
  if (hStream != nullptr &&
      !lupine_routes_share_server(route, lupine_route_for_stream(hStream)))
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_route_is_local(route) && lupine_is_managed_host_alias(devPtr))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
#ifdef cuMemAdvise
#undef cuMemAdvise
#endif
/**
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 * @param advice SEND_ONLY
 * @param device SEND_ONLY
 */
CUresult cuMemAdvise(CUdeviceptr devPtr, size_t count, CUmem_advise advice,
                     CUdevice device) {
  CUdevice virtual_device = device;
  if (device != CU_DEVICE_CPU) {
    route = lupine_route_for_device(&device);
    if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
      return CUDA_ERROR_INVALID_DEVICE;
  }
  if (!lupine_route_is_local(route) && lupine_is_managed_host_alias(devPtr))
    return lupine_managed_mem_advise(devPtr, count, advice, virtual_device);
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12020
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 * @param advice SEND_ONLY
 * @param location SEND_ONLY
 */
CUresult cuMemAdvise_v2(CUdeviceptr devPtr, size_t count, CUmem_advise advice,
                        CUmemLocation location) {
  CUdevice virtual_device = location.id;
  if (location.type == CU_MEM_LOCATION_TYPE_DEVICE) {
    CUdevice route_device = location.id;
    route = lupine_route_for_device(&route_device);
    if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
      return CUDA_ERROR_INVALID_DEVICE;
    location.id = route_device;
  }
  if (!lupine_route_is_local(route) && lupine_is_managed_host_alias(devPtr)) {
    if (location.type == CU_MEM_LOCATION_TYPE_DEVICE)
      return lupine_managed_mem_advise(devPtr, count, advice, virtual_device);
    if (location.type == CU_MEM_LOCATION_TYPE_HOST)
      return lupine_managed_mem_advise(devPtr, count, advice, CU_DEVICE_CPU);
    return CUDA_SUCCESS;
  }
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey DEVICEPTR devPtr
 * @param dataSize SEND_ONLY
 * @param data RECV_ONLY LENGTH:dataSize
 * @param attribute SEND_ONLY
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 */
CUresult cuMemRangeGetAttribute(void *data, size_t dataSize,
                                CUmem_range_attribute attribute,
                                CUdeviceptr devPtr, size_t count) {
  if (data == nullptr || count == 0 ||
      !lupine_mem_range_attribute_size_valid(attribute, dataSize))
    return CUDA_ERROR_INVALID_VALUE;
  CUresult advice_result;
  if (lupine_managed_mem_range_attribute(data, dataSize, attribute, devPtr,
                                         count, &advice_result))
    return advice_result;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @disabled none - manual client loops over cuMemRangeGetAttribute
 * @param data SEND_RECV
 * @param dataSizes SEND_RECV
 * @param attributes SEND_RECV
 * @param numAttributes SEND_ONLY
 * @param devPtr SEND_ONLY
 * @param count SEND_ONLY
 */
CUresult cuMemRangeGetAttributes(void **data, size_t *dataSizes,
                                 CUmem_range_attribute *attributes,
                                 size_t numAttributes, CUdeviceptr devPtr,
                                 size_t count);
/**
 * @routingkey DEVICEPTR ptr
 * @param value SEND_ONLY SIZE:8
 * @param attribute SEND_ONLY
 * @param ptr SEND_ONLY
 */
CUresult cuPointerSetAttribute(const void *value, CUpointer_attribute attribute,
                               CUdeviceptr ptr) {
  size_t value_size = 0;
  if (value == nullptr ||
      !lupine_settable_pointer_attribute_size(attribute, &value_size))
    return CUDA_ERROR_INVALID_VALUE;
  cuuint64_t staged = 0;
  memcpy(&staged, value, value_size);
  value = &staged;
  ptr = lupine_resolve_pointer_attribute_target(ptr);
  route = lupine_route_for_deviceptr(ptr);
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @disabled - manual client handles managed host aliases
 * @param numAttributes SEND_ONLY
 * @param attributes SEND_RECV
 * @param data SEND_RECV
 * @param ptr SEND_ONLY
 */
CUresult cuPointerGetAttributes(unsigned int numAttributes,
                                CUpointer_attribute *attributes, void **data,
                                CUdeviceptr ptr);
/**
 * @disabled client - manual client hands out pooled streams
 * @routingkey CURRENT_CONTEXT
 * @recordowner STREAM phStream
 * @param phStream SEND_RECV
 * @param Flags SEND_ONLY
 */
CUresult cuStreamCreate(CUstream *phStream, unsigned int Flags);
/**
 * @disabled client - manual client hands out pooled streams
 * @routingkey CURRENT_CONTEXT
 * @recordowner STREAM phStream
 * @param phStream SEND_RECV
 * @param flags SEND_ONLY
 * @param priority SEND_ONLY
 */
CUresult cuStreamCreateWithPriority(CUstream *phStream, unsigned int flags,
                                    int priority);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param priority SEND_RECV
 */
CUresult cuStreamGetPriority(CUstream hStream, int *priority);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param flags SEND_RECV
 */
CUresult cuStreamGetFlags(CUstream hStream, unsigned int *flags);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param streamId SEND_RECV
 */
CUresult cuStreamGetId(CUstream hStream, unsigned long long *streamId);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param pctx SEND_RECV
 */
CUresult cuStreamGetCtx(CUstream hStream, CUcontext *pctx);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param device RECV_ONLY
 */
CUresult cuStreamGetDevice(CUstream hStream, CUdevice *device) {
  if (device == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (!lupine_cuda_is_initialized())
    return CUDA_ERROR_NOT_INITIALIZED;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (!lupine_route_is_local(route) && return_value == CUDA_SUCCESS)
    *device = lupine_local_device_for_remote(lupine_route_remote_conn(route),
                                             *device);
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 13010
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param resource RECV_ONLY
 * @param type SEND_ONLY
 */
CUresult cuStreamGetDevResource(CUstream hStream, CUdevResource *resource,
                                CUdevResourceType type);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param phCtx RECV_ONLY
 */
CUresult cuStreamGetGreenCtx(CUstream hStream, CUgreenCtx *phCtx);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param hCtx SEND_ONLY
 * @param resource RECV_ONLY
 * @param type SEND_ONLY
 */
CUresult cuGreenCtxGetDevResource(CUgreenCtx hCtx, CUdevResource *resource,
                                  CUdevResourceType type);
/**
 * @guard CUDA_VERSION >= 12040
 * @param device SEND_ONLY
 * @param resource RECV_ONLY
 * @param type SEND_ONLY
 */
CUresult cuDeviceGetDevResource(CUdevice device, CUdevResource *resource,
                                CUdevResourceType type);
/**
 * @guard CUDA_VERSION >= 12040
 * @param hCtx SEND_ONLY
 * @param resource RECV_ONLY
 * @param type SEND_ONLY
 */
CUresult cuCtxGetDevResource(CUcontext hCtx, CUdevResource *resource,
                             CUdevResourceType type);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param nbGroups SEND_RECV
 * @param result RECV_ONLY NULLABLE LENGTH:nbGroups
 * @param input SEND_ONLY DEREF
 * @param remainder RECV_ONLY NULLABLE
 * @param flags SEND_ONLY
 * @param minCount SEND_ONLY
 */
CUresult cuDevSmResourceSplitByCount(CUdevResource *result,
                                     unsigned int *nbGroups,
                                     const CUdevResource *input,
                                     CUdevResource *remainder,
                                     unsigned int flags, unsigned int minCount);
/**
 * @guard CUDA_VERSION >= 13010
 * @routingkey CURRENT_CONTEXT
 * @param nbGroups SEND_ONLY
 * @param result RECV_ONLY NULLABLE LENGTH:nbGroups
 * @param input SEND_ONLY DEREF
 * @param remainder RECV_ONLY NULLABLE
 * @param flags SEND_ONLY
 * @param groupParams SEND_RECV LENGTH:nbGroups
 */
CUresult cuDevSmResourceSplit(CUdevResource *result, unsigned int nbGroups,
                              const CUdevResource *input,
                              CUdevResource *remainder, unsigned int flags,
                              CU_DEV_SM_RESOURCE_GROUP_PARAMS *groupParams);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param nbResources SEND_ONLY
 * @param resources SEND_ONLY LENGTH:nbResources
 * @param phDesc RECV_ONLY
 */
CUresult cuDevResourceGenerateDesc(CUdevResourceDesc *phDesc,
                                   CUdevResource *resources,
                                   unsigned int nbResources);
/**
 * @guard CUDA_VERSION >= 12040
 * @param phCtx RECV_ONLY
 * @param desc SEND_ONLY
 * @param dev SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuGreenCtxCreate(CUgreenCtx *phCtx, CUdevResourceDesc desc,
                          CUdevice dev, unsigned int flags);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @recordowner CONTEXT pContext
 * @param pContext RECV_ONLY
 * @param hCtx SEND_ONLY
 */
CUresult cuCtxFromGreenCtx(CUcontext *pContext, CUgreenCtx hCtx) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && pContext != nullptr)
    lupine_mark_context_green(*pContext);
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param hCtx SEND_ONLY
 * @blocking - context teardown reports its status to the caller
 */
CUresult cuGreenCtxDestroy(CUgreenCtx hCtx) {
  lupine_invalidate_current_context_cache();
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_destroyed_context(reinterpret_cast<CUcontext>(hCtx));
  lupine_invalidate_current_context_cache();
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12050
 * @routingkey CURRENT_CONTEXT
 * @recordowner STREAM phStream
 * @param phStream RECV_ONLY
 * @param greenCtx SEND_ONLY
 * @param flags SEND_ONLY
 * @param priority SEND_ONLY
 */
CUresult cuGreenCtxStreamCreate(CUstream *phStream, CUgreenCtx greenCtx,
                                unsigned int flags, int priority);
/**
 * @guard CUDA_VERSION >= 13000
 * @routingkey CURRENT_CONTEXT
 * @param greenCtx SEND_ONLY
 * @param greenCtxId RECV_ONLY
 */
CUresult cuGreenCtxGetId(CUgreenCtx greenCtx, unsigned long long *greenCtxId);
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param hCtx SEND_ONLY
 * @param hEvent SEND_ONLY
 */
CUresult cuGreenCtxRecordEvent(CUgreenCtx hCtx, CUevent hEvent) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  // Re-recording re-arms the event, so its cached completion is stale.
  // Invalidate after enqueue so an overlapping query cannot retain old state.
  lupine_event_invalidate_completion(&lupine_events, hEvent);
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12040
 * @routingkey CURRENT_CONTEXT
 * @param hCtx SEND_ONLY
 * @param hEvent SEND_ONLY
 */
CUresult cuGreenCtxWaitEvent(CUgreenCtx hCtx, CUevent hEvent);
/**
 * @disabled server - manual server tracks capture event dependencies
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param hEvent SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuStreamWaitEvent(CUstream hStream, CUevent hEvent,
                           unsigned int Flags) {
  if (hEvent != nullptr &&
      !lupine_routes_share_server(route, lupine_route_for_event(hEvent)))
    return cuEventSynchronize(hEvent);
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @disabled server - manual stream callback forwarding
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param callback SEND_ONLY
 * @param userData SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamAddCallback(CUstream hStream, CUstreamCallback callback,
                             void *userData, unsigned int flags) {
  if (callback == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @disabled server handle_cuStreamBeginCapture - manual server coordinates
 * capture resources
 * @blocking - capture state and rejection are synchronous
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param mode SEND_ONLY
 */
CUresult cuStreamBeginCapture_v2(CUstream hStream, CUstreamCaptureMode mode) {
  lupine_materialize_host_allocations();
  lupine_capture_begin_guard capture_guard;
  CUresult return_value = LUPINE_GENERATED_CALL();
  (void)capture_guard.complete(return_value);
  return return_value;
}
/**
 * @disabled client - manual client tracks the thread's capture mode
 * @param mode SEND_ONLY DEREF
 */
CUresult cuThreadExchangeStreamCaptureMode(CUstreamCaptureMode *mode);
/**
 * @disabled server - manual server coordinates capture resources
 * @recordowner GRAPH phGraph
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param phGraph SEND_RECV NULLABLE
 */
CUresult cuStreamEndCapture(CUstream hStream, CUgraph *phGraph) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  (void)lupine_complete_stream_end_capture(return_value);
  return return_value;
}
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param captureStatus RECV_ONLY
 */
CUresult cuStreamIsCapturing(CUstream hStream,
                             CUstreamCaptureStatus *captureStatus) {
  if (captureStatus == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (lupine_try_cached_stream_is_capturing(hStream, captureStatus))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param dependencyData SEND_ONLY NULLABLE LENGTH:numDependencies
 * @param flags SEND_ONLY
 * @blocking - callers act on capture dependency validation
 */
CUresult cuStreamUpdateCaptureDependencies(
    CUstream hStream, CUgraphNode *dependencies,
    const CUgraphEdgeData *dependencyData, size_t numDependencies,
    unsigned int flags);
/**
 * @routingkey STREAM hStream
 * @routingfallback DEVICEPTR dptr
 * @param hStream SEND_ONLY
 * @param dptr SEND_ONLY
 * @param length SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamAttachMemAsync(CUstream hStream, CUdeviceptr dptr,
                                size_t length, unsigned int flags);
/**
 * @synchronize
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 */
CUresult cuStreamQuery(CUstream hStream);
/**
 * @disabled client - share the copy path's stream sync and request id
 * @synchronize STDOUT
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 */
CUresult cuStreamSynchronize(CUstream hStream);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 */
CUresult cuStreamDestroy_v2(CUstream hStream) {
  if (!lupine_route_is_local(route))
    lupine_shared_staging_before_stream_destroy(lupine_route_remote_conn(route),
                                                hStream);
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_stream_owner(hStream);
  return return_value;
}
/**
 * @routingkey STREAM dst
 * @param dst SEND_ONLY
 * @param src SEND_ONLY
 * @blocking - callers probe attributes and ignore the unsupported ones
 */
CUresult cuStreamCopyAttributes(CUstream dst, CUstream src);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param attr SEND_ONLY
 * @param value_out SEND_RECV
 */
CUresult cuStreamGetAttribute(CUstream hStream, CUstreamAttrID attr,
                              CUstreamAttrValue *value_out);
/**
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param attr SEND_ONLY
 * @param value SEND_ONLY DEREF
 * @blocking - callers probe attributes and ignore the unsupported ones
 */
CUresult cuStreamSetAttribute(CUstream hStream, CUstreamAttrID attr,
                              const CUstreamAttrValue *value);
/**
 * @routingkey CURRENT_CONTEXT
 * @recordowner EVENT phEvent
 * @disabled client - ordinary events are created in bounded batches
 * @param phEvent SEND_RECV
 * @param Flags SEND_ONLY
 */
CUresult cuEventCreate(CUevent *phEvent, unsigned int Flags);
/**
 * @disabled server - manual server tracks capture and deferred-copy events
 * @routingkey STREAM hStream
 * @param hEvent SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuEventRecord(CUevent hEvent, CUstream hStream) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (!lupine_route_is_local(route))
    lupine_event_recorded(route, hEvent, hStream);
  return return_value;
}
/**
 * @disabled server - manual server tracks capture and deferred-copy events
 * @routingkey STREAM hStream
 * @param hEvent SEND_ONLY
 * @param hStream SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuEventRecordWithFlags(CUevent hEvent, CUstream hStream,
                                unsigned int flags) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (!lupine_route_is_local(route))
    lupine_event_recorded(route, hEvent, hStream);
  return return_value;
}
/**
 * @disabled - manual client caches completions and separately prefetches events
 * @synchronize
 * @routingkey EVENT hEvent
 * @param hEvent SEND_ONLY
 */
CUresult cuEventQuery(CUevent hEvent);
/**
 * @synchronize STDOUT
 * @routingkey EVENT hEvent
 * @param hEvent SEND_ONLY
 */
CUresult cuEventSynchronize(CUevent hEvent);
/**
 * @disabled server - manual server clears deferred-copy event bookkeeping
 * @routingkey EVENT hEvent
 * @param hEvent SEND_ONLY
 */
CUresult cuEventDestroy_v2(CUevent hEvent) {
  std::unique_lock<std::shared_mutex> event_lifecycle_lock(
      lupine_event_lifecycle_mutex());
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_event_owner(hEvent);
  return return_value;
}
/**
 * @param pMilliseconds SEND_RECV
 * @param hStart SEND_ONLY
 * @param hEnd SEND_ONLY
 */
CUresult cuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd);
/**
 * @param extMem_out SEND_RECV
 * @param memHandleDesc SEND_ONLY DEREF
 */
CUresult
cuImportExternalMemory(CUexternalMemory *extMem_out,
                       const CUDA_EXTERNAL_MEMORY_HANDLE_DESC *memHandleDesc);
/**
 * @param devPtr SEND_RECV
 * @param extMem SEND_ONLY
 * @param bufferDesc SEND_ONLY DEREF
 */
CUresult cuExternalMemoryGetMappedBuffer(
    CUdeviceptr *devPtr, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_BUFFER_DESC *bufferDesc);
/**
 * @param mipmap SEND_RECV
 * @param extMem SEND_ONLY
 * @param mipmapDesc SEND_ONLY DEREF
 */
CUresult cuExternalMemoryGetMappedMipmappedArray(
    CUmipmappedArray *mipmap, CUexternalMemory extMem,
    const CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC *mipmapDesc);
/**
 * @param extMem SEND_ONLY
 * @blocking - tearing it down can wait for the GPU, which a held ticket must not
 */
CUresult cuDestroyExternalMemory(CUexternalMemory extMem);
/**
 * @param extSem_out SEND_RECV
 * @param semHandleDesc SEND_ONLY DEREF
 */
CUresult cuImportExternalSemaphore(
    CUexternalSemaphore *extSem_out,
    const CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC *semHandleDesc);
/**
 * @param extSemArray SEND_ONLY LENGTH:numExtSems
 * @param paramsArray SEND_ONLY LENGTH:numExtSems
 * @param numExtSems SEND_ONLY
 * @param stream SEND_ONLY
 */
CUresult cuSignalExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream);
/**
 * @param extSemArray SEND_ONLY LENGTH:numExtSems
 * @param paramsArray SEND_ONLY LENGTH:numExtSems
 * @param numExtSems SEND_ONLY
 * @param stream SEND_ONLY
 */
CUresult cuWaitExternalSemaphoresAsync(
    const CUexternalSemaphore *extSemArray,
    const CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS *paramsArray,
    unsigned int numExtSems, CUstream stream);
/**
 * @param extSem SEND_ONLY
 * @blocking - tearing it down can wait for the GPU, which a held ticket must not
 */
CUresult cuDestroyExternalSemaphore(CUexternalSemaphore extSem);
/**
 * @param stream SEND_ONLY
 * @param addr SEND_ONLY
 * @param value SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamWaitValue32_v2(CUstream stream, CUdeviceptr addr,
                                cuuint32_t value, unsigned int flags);
/**
 * @param stream SEND_ONLY
 * @param addr SEND_ONLY
 * @param value SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamWaitValue64_v2(CUstream stream, CUdeviceptr addr,
                                cuuint64_t value, unsigned int flags);
/**
 * @param stream SEND_ONLY
 * @param addr SEND_ONLY
 * @param value SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamWriteValue32_v2(CUstream stream, CUdeviceptr addr,
                                 cuuint32_t value, unsigned int flags);
/**
 * @param stream SEND_ONLY
 * @param addr SEND_ONLY
 * @param value SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuStreamWriteValue64_v2(CUstream stream, CUdeviceptr addr,
                                 cuuint64_t value, unsigned int flags);
/**
 * @param stream SEND_ONLY
 * @param count SEND_ONLY
 * @param paramArray SEND_ONLY LENGTH:count
 * @param flags SEND_ONLY
 */
CUresult cuStreamBatchMemOp_v2(CUstream stream, unsigned int count,
                               CUstreamBatchMemOpParams *paramArray,
                               unsigned int flags);
/**
 * @routingkey FUNCTION hfunc
 * @param pi SEND_RECV
 * @param attrib SEND_ONLY
 * @param hfunc SEND_ONLY
 */
CUresult cuFuncGetAttribute(int *pi, CUfunction_attribute attrib,
                            CUfunction hfunc) {
  if (pi == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  hfunc = lupine_translate_private_function(hfunc);
  route = lupine_route_for_function(hfunc);
  lupine_function_attribute_key key{lupine_route_identity(route), hfunc,
                                    (int)attrib};
  if (!lupine_route_is_local(route) && lupine_attribute_get(key, *pi))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_attribute_set(key, *pi);
  return return_value;
}
/**
 * @routingkey FUNCTION hfunc
 * @param hfunc SEND_ONLY
 * @param attrib SEND_ONLY
 * @param value SEND_ONLY
 */
CUresult cuFuncSetAttribute(CUfunction hfunc, CUfunction_attribute attrib,
                            int value) {
  if (lupine_function_attribute_set_rejected(attrib, value))
    return CUDA_ERROR_INVALID_VALUE;
  lupine_function_attribute_key key{lupine_route_identity(route),
                                    lupine_translate_private_function(hfunc),
                                    (int)attrib};
  int cached = 0;
  if (lupine_attribute_get(key, cached, lupine_attribute_source::set) &&
      cached == value)
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_attribute_set(key, value, lupine_attribute_source::set);
  return return_value;
}
/**
 * @routingkey FUNCTION hfunc
 * @param hfunc SEND_ONLY
 * @param config SEND_ONLY
 */
CUresult cuFuncSetCacheConfig(CUfunction hfunc, CUfunc_cache config) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_disable_local_occupancy();
  return return_value;
}
/**
 * @routingkey FUNCTION hfunc
 * @param hfunc SEND_ONLY
 * @param config SEND_ONLY
 */
CUresult cuFuncSetSharedMemConfig(CUfunction hfunc, CUsharedconfig config);
/**
 * @routingkey FUNCTION hfunc
 * @recordowner MODULE hmod
 * @param hmod SEND_RECV
 * @param hfunc SEND_ONLY
 */
CUresult cuFuncGetModule(CUmodule *hmod, CUfunction hfunc);
/**
 * @routingkey FUNCTION hfunc
 * @retain name hfunc
 * @param name RECV_ONLY NULL_TERMINATED
 * @param hfunc SEND_ONLY
 */
CUresult cuFuncGetName(const char **name, CUfunction hfunc);

/**
 * @disabled
 * @param f SEND_ONLY
 * @param gridDimX SEND_ONLY
 * @param gridDimY SEND_ONLY
 * @param gridDimZ SEND_ONLY
 * @param blockDimX SEND_ONLY
 * @param blockDimY SEND_ONLY
 * @param blockDimZ SEND_ONLY
 * @param sharedMemBytes SEND_ONLY
 * @param hStream SEND_ONLY
 * @param kernelParams SEND_ONLY
 * @param extra SEND_ONLY
 */
CUresult cuLaunchKernel(CUfunction f, unsigned int gridDimX,
                        unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY,
                        unsigned int blockDimZ, unsigned int sharedMemBytes,
                        CUstream hStream, void **kernelParams, void **extra);
/**
 * @disabled
 * @param config SEND_ONLY DEREFERENCE
 * @param f SEND_ONLY
 * @param kernelParams SEND_ONLY
 * @param extra SEND_ONLY
 */
CUresult cuLaunchKernelEx(const CUlaunchConfig *config, CUfunction f,
                          void **kernelParams, void **extra);
/**
 * @disabled - manual kernel parameter packing
 * @param f SEND_ONLY
 * @param gridDimX SEND_ONLY
 * @param gridDimY SEND_ONLY
 * @param gridDimZ SEND_ONLY
 * @param blockDimX SEND_ONLY
 * @param blockDimY SEND_ONLY
 * @param blockDimZ SEND_ONLY
 * @param sharedMemBytes SEND_ONLY
 * @param hStream SEND_ONLY
 * @param kernelParams SEND_RECV
 */
CUresult cuLaunchCooperativeKernel(CUfunction f, unsigned int gridDimX,
                                   unsigned int gridDimY, unsigned int gridDimZ,
                                   unsigned int blockDimX,
                                   unsigned int blockDimY,
                                   unsigned int blockDimZ,
                                   unsigned int sharedMemBytes,
                                   CUstream hStream, void **kernelParams);
/**
 */
CUresult
cuLaunchCooperativeKernelMultiDevice(CUDA_LAUNCH_PARAMS *launchParamsList,
                                     unsigned int numDevices,
                                     unsigned int flags);
/**
 * @disabled server - manual host callback forwarding
 * @routingkey STREAM hStream
 * @param hStream SEND_ONLY
 * @param fn SEND_ONLY
 * @param userData SEND_ONLY
 */
CUresult cuLaunchHostFunc(CUstream hStream, CUhostFn fn, void *userData) {
  if (fn == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param hfunc SEND_ONLY
 * @param x SEND_ONLY
 * @param y SEND_ONLY
 * @param z SEND_ONLY
 */
CUresult cuFuncSetBlockShape(CUfunction hfunc, int x, int y, int z);
/**
 * @param hfunc SEND_ONLY
 * @param bytes SEND_ONLY
 */
CUresult cuFuncSetSharedSize(CUfunction hfunc, unsigned int bytes);
/**
 * @param hfunc SEND_ONLY
 * @param numbytes SEND_ONLY
 */
CUresult cuParamSetSize(CUfunction hfunc, unsigned int numbytes);
/**
 * @param hfunc SEND_ONLY
 * @param offset SEND_ONLY
 * @param value SEND_ONLY
 */
CUresult cuParamSeti(CUfunction hfunc, int offset, unsigned int value);
/**
 * @param hfunc SEND_ONLY
 * @param offset SEND_ONLY
 * @param value SEND_ONLY
 */
CUresult cuParamSetf(CUfunction hfunc, int offset, float value);
/**
 * @param hfunc SEND_ONLY
 * @param offset SEND_ONLY
 * @param numbytes SEND_ONLY
 * @param ptr SEND_ONLY LENGTH:numbytes
 */
CUresult cuParamSetv(CUfunction hfunc, int offset, void *ptr,
                     unsigned int numbytes);
/**
 * @param f SEND_ONLY
 */
CUresult cuLaunch(CUfunction f);
/**
 * @param f SEND_ONLY
 * @param grid_width SEND_ONLY
 * @param grid_height SEND_ONLY
 */
CUresult cuLaunchGrid(CUfunction f, int grid_width, int grid_height);
/**
 * @param f SEND_ONLY
 * @param grid_width SEND_ONLY
 * @param grid_height SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuLaunchGridAsync(CUfunction f, int grid_width, int grid_height,
                           CUstream hStream);
/**
 * @param hfunc SEND_ONLY
 * @param texunit SEND_ONLY
 * @param hTexRef SEND_ONLY
 */
CUresult cuParamSetTexRef(CUfunction hfunc, int texunit, CUtexref hTexRef);
/**
 * @recordowner GRAPH phGraph
 * @param phGraph SEND_RECV
 * @param flags SEND_ONLY
 */
CUresult cuGraphCreate(CUgraph *phGraph, unsigned int flags);
/**
 * @disabled handle_cuGraphAddKernelNode - manual kernel parameter packing
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param dependencies SEND_RECV
 * @param numDependencies SEND_ONLY
 * @param nodeParams SEND_RECV
 */
CUresult cuGraphAddKernelNode_v2(CUgraphNode *phGraphNode, CUgraph hGraph,
                                 const CUgraphNode *dependencies,
                                 size_t numDependencies,
                                 const CUDA_KERNEL_NODE_PARAMS *nodeParams);
/**
 * @disabled handle_cuGraphKernelNodeGetParams - manual kernel parameter packing
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_RECV
 */
CUresult cuGraphKernelNodeGetParams_v2(CUgraphNode hNode,
                                       CUDA_KERNEL_NODE_PARAMS *nodeParams);
/**
 * @disabled handle_cuGraphKernelNodeSetParams - manual kernel parameter packing
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 */
CUresult
cuGraphKernelNodeSetParams_v2(CUgraphNode hNode,
                              const CUDA_KERNEL_NODE_PARAMS *nodeParams);
/**
 * @disabled - manual host pointer serialization
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param dependencies SEND_RECV
 * @param numDependencies SEND_ONLY
 * @param copyParams SEND_RECV
 * @param ctx SEND_ONLY
 */
CUresult cuGraphAddMemcpyNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                              const CUgraphNode *dependencies,
                              size_t numDependencies,
                              const CUDA_MEMCPY3D *copyParams, CUcontext ctx);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_RECV
 */
CUresult cuGraphMemcpyNodeGetParams(CUgraphNode hNode,
                                    CUDA_MEMCPY3D *nodeParams);
/**
 * @disabled server
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers act on a rejected node update
 */
CUresult cuGraphMemcpyNodeSetParams(CUgraphNode hNode,
                                    const CUDA_MEMCPY3D *nodeParams);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param memsetParams SEND_ONLY DEREF
 * @param ctx SEND_ONLY
 */
CUresult cuGraphAddMemsetNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                              const CUgraphNode *dependencies,
                              size_t numDependencies,
                              const CUDA_MEMSET_NODE_PARAMS *memsetParams,
                              CUcontext ctx);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_RECV
 */
CUresult cuGraphMemsetNodeGetParams(CUgraphNode hNode,
                                    CUDA_MEMSET_NODE_PARAMS *nodeParams);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers act on a rejected node update
 */
CUresult cuGraphMemsetNodeSetParams(CUgraphNode hNode,
                                    const CUDA_MEMSET_NODE_PARAMS *nodeParams);
/**
 * @disabled server - manual callback forwarding
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param nodeParams SEND_ONLY DEREF
 */
CUresult cuGraphAddHostNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                            const CUgraphNode *dependencies,
                            size_t numDependencies,
                            const CUDA_HOST_NODE_PARAMS *nodeParams);
/**
 * @disabled server - manual host callback trampoline (see cuGraphAddHostNode)
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_RECV
 */
CUresult cuGraphHostNodeGetParams(CUgraphNode hNode,
                                  CUDA_HOST_NODE_PARAMS *nodeParams);
/**
 * @disabled server - manual host callback trampoline (see cuGraphAddHostNode)
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers act on a rejected node update
 */
CUresult cuGraphHostNodeSetParams(CUgraphNode hNode,
                                  const CUDA_HOST_NODE_PARAMS *nodeParams);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param childGraph SEND_ONLY
 */
CUresult cuGraphAddChildGraphNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                  const CUgraphNode *dependencies,
                                  size_t numDependencies, CUgraph childGraph);
/**
 * @recordowner GRAPH phGraph
 * @param hNode SEND_ONLY
 * @param phGraph SEND_RECV
 */
CUresult cuGraphChildGraphNodeGetGraph(CUgraphNode hNode, CUgraph *phGraph);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 */
CUresult cuGraphAddEmptyNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                             const CUgraphNode *dependencies,
                             size_t numDependencies);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param event SEND_ONLY
 */
CUresult cuGraphAddEventRecordNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                   const CUgraphNode *dependencies,
                                   size_t numDependencies, CUevent event);
/**
 * @param hNode SEND_ONLY
 * @param event_out SEND_RECV
 */
CUresult cuGraphEventRecordNodeGetEvent(CUgraphNode hNode, CUevent *event_out);
/**
 * @param hNode SEND_ONLY
 * @param event SEND_ONLY
 */
CUresult cuGraphEventRecordNodeSetEvent(CUgraphNode hNode, CUevent event);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param event SEND_ONLY
 */
CUresult cuGraphAddEventWaitNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                 const CUgraphNode *dependencies,
                                 size_t numDependencies, CUevent event);
/**
 * @param hNode SEND_ONLY
 * @param event_out SEND_RECV
 */
CUresult cuGraphEventWaitNodeGetEvent(CUgraphNode hNode, CUevent *event_out);
/**
 * @param hNode SEND_ONLY
 * @param event SEND_ONLY
 */
CUresult cuGraphEventWaitNodeSetEvent(CUgraphNode hNode, CUevent event);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 */
CUresult cuGraphAddExternalSemaphoresSignalNode(
    CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies,
    size_t numDependencies, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams);
/**
 * @param hNode SEND_ONLY
 * @param params_out RECV_ONLY
 * @deeparray params_out extSemArray numExtSems
 * @deeparray params_out paramsArray numExtSems
 */
CUresult cuGraphExternalSemaphoresSignalNodeGetParams(
    CUgraphNode hNode, CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *params_out);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 */
CUresult cuGraphExternalSemaphoresSignalNodeSetParams(
    CUgraphNode hNode, const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 */
CUresult cuGraphAddExternalSemaphoresWaitNode(
    CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies,
    size_t numDependencies, const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams);
/**
 * @param hNode SEND_ONLY
 * @param params_out RECV_ONLY
 * @deeparray params_out extSemArray numExtSems
 * @deeparray params_out paramsArray numExtSems
 */
CUresult cuGraphExternalSemaphoresWaitNodeGetParams(
    CUgraphNode hNode, CUDA_EXT_SEM_WAIT_NODE_PARAMS *params_out);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 */
CUresult cuGraphExternalSemaphoresWaitNodeSetParams(
    CUgraphNode hNode, const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams paramArray count
 */
CUresult cuGraphAddBatchMemOpNode(
    CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies,
    size_t numDependencies, const CUDA_BATCH_MEM_OP_NODE_PARAMS *nodeParams);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams_out RECV_ONLY
 * @deeparray nodeParams_out paramArray count
 */
CUresult
cuGraphBatchMemOpNodeGetParams(CUgraphNode hNode,
                               CUDA_BATCH_MEM_OP_NODE_PARAMS *nodeParams_out);
/**
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams paramArray count
 */
CUresult
cuGraphBatchMemOpNodeSetParams(CUgraphNode hNode,
                               const CUDA_BATCH_MEM_OP_NODE_PARAMS *nodeParams);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams paramArray count
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecBatchMemOpNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_BATCH_MEM_OP_NODE_PARAMS *nodeParams);
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param nodeParams SEND_RECV
 * @deeparray nodeParams accessDescs accessDescCount
 */
CUresult cuGraphAddMemAllocNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                                const CUgraphNode *dependencies,
                                size_t numDependencies,
                                CUDA_MEM_ALLOC_NODE_PARAMS *nodeParams) {
  if (nodeParams == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUDA_MEM_ALLOC_NODE_PARAMS *original_params = nodeParams;
  CUDA_MEM_ALLOC_NODE_PARAMS route_params = *nodeParams;
  CUresult status =
      lupine_translate_mem_location(route, route_params.poolProps.location);
  if (status != CUDA_SUCCESS)
    return status;
  if (route_params.accessDescCount >
          SIZE_MAX / sizeof(*route_params.accessDescs) ||
      (route_params.accessDescCount != 0 &&
       route_params.accessDescs == nullptr))
    return CUDA_ERROR_INVALID_VALUE;
  std::vector<CUmemAccessDesc> route_descriptors;
  if (route_params.accessDescCount != 0)
    route_descriptors.assign(route_params.accessDescs,
                             route_params.accessDescs +
                                 route_params.accessDescCount);
  for (auto &desc : route_descriptors) {
    status = lupine_translate_mem_location(route, desc.location);
    if (status != CUDA_SUCCESS)
      return status;
  }
  route_params.accessDescs = route_descriptors.data();
  nodeParams = &route_params;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    original_params->dptr = route_params.dptr;
  return return_value;
}
/**
 * @param hNode SEND_ONLY
 * @param params_out RECV_ONLY
 * @deeparray params_out accessDescs accessDescCount
 */
CUresult cuGraphMemAllocNodeGetParams(CUgraphNode hNode,
                                      CUDA_MEM_ALLOC_NODE_PARAMS *params_out) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS) {
    lupine_restore_mem_location(route, params_out->poolProps.location);
    // Remote descriptors already live in the node cache. Copy native output
    // before translating it so the driver's immutable array is not changed.
    if (lupine_route_is_local(route) && params_out->accessDescCount != 0) {
      size_t bytes =
          params_out->accessDescCount * sizeof(*params_out->accessDescs);
      void *descriptors = lupine_deep_node_cache_get(hNode, 0, bytes);
      if (descriptors == nullptr)
        return CUDA_ERROR_OUT_OF_MEMORY;
      std::memcpy(descriptors, params_out->accessDescs, bytes);
      params_out->accessDescs = static_cast<CUmemAccessDesc *>(descriptors);
    }
    for (size_t i = 0; i < params_out->accessDescCount; ++i)
      lupine_restore_mem_location(
          route,
          const_cast<CUmemAccessDesc &>(params_out->accessDescs[i]).location);
  }
  return return_value;
}
/**
 * @recordowner GRAPH_NODE phGraphNode
 * @param phGraphNode SEND_RECV
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param dependencies SEND_ONLY LENGTH:numDependencies
 * @param dptr SEND_ONLY
 */
CUresult cuGraphAddMemFreeNode(CUgraphNode *phGraphNode, CUgraph hGraph,
                               const CUgraphNode *dependencies,
                               size_t numDependencies, CUdeviceptr dptr);
/**
 * @param hNode SEND_ONLY
 * @param dptr_out SEND_RECV
 */
CUresult cuGraphMemFreeNodeGetParams(CUgraphNode hNode, CUdeviceptr *dptr_out);
/**
 * @param device SEND_ONLY
 */
CUresult cuDeviceGraphMemTrim(CUdevice device);
/**
 * @param device SEND_ONLY
 * @param attr SEND_ONLY
 * @param value RECV_ONLY SIZE:8
 */
CUresult cuDeviceGetGraphMemAttribute(CUdevice device,
                                      CUgraphMem_attribute attr, void *value);
/**
 * @param device SEND_ONLY
 * @param attr SEND_ONLY
 * @param value SEND_ONLY SIZE:8
 * @blocking - callers check attribute support synchronously
 */
CUresult cuDeviceSetGraphMemAttribute(CUdevice device,
                                      CUgraphMem_attribute attr, void *value);
/**
 * @recordowner GRAPH phGraphClone
 * @param phGraphClone SEND_RECV
 * @param originalGraph SEND_ONLY
 * @disabled server
 */
CUresult cuGraphClone(CUgraph *phGraphClone, CUgraph originalGraph);
/**
 * @recordowner GRAPH_NODE phNode
 * @param phNode SEND_RECV
 * @param hOriginalNode SEND_ONLY
 * @param hClonedGraph SEND_ONLY
 */
CUresult cuGraphNodeFindInClone(CUgraphNode *phNode, CUgraphNode hOriginalNode,
                                CUgraph hClonedGraph);
/**
 * @param hNode SEND_ONLY
 * @param type SEND_RECV
 */
CUresult cuGraphNodeGetType(CUgraphNode hNode, CUgraphNodeType *type);
/**
 * @guard CUDA_VERSION >= 13010
 * @recordowner GRAPH phGraph
 * @param hNode SEND_ONLY
 * @param phGraph RECV_ONLY
 */
CUresult cuGraphNodeGetContainingGraph(CUgraphNode hNode, CUgraph *phGraph);
/**
 * @guard CUDA_VERSION >= 13010
 * @param hNode SEND_ONLY
 * @param nodeId RECV_ONLY
 */
CUresult cuGraphNodeGetLocalId(CUgraphNode hNode, unsigned int *nodeId);
/**
 * @guard CUDA_VERSION >= 13010
 * @param hNode SEND_ONLY
 * @param toolsNodeId RECV_ONLY
 */
CUresult cuGraphNodeGetToolsId(CUgraphNode hNode,
                               unsigned long long *toolsNodeId);
/**
 * @guard CUDA_VERSION >= 13010
 * @param hGraph SEND_ONLY
 * @param graphId RECV_ONLY
 */
CUresult cuGraphGetId(CUgraph hGraph, unsigned int *graphId);
/**
 * @guard CUDA_VERSION >= 13010
 * @param hGraphExec SEND_ONLY
 * @param graphId RECV_ONLY
 */
CUresult cuGraphExecGetId(CUgraphExec hGraphExec, unsigned int *graphId);
/**
 * @param hGraph SEND_ONLY
 * @param numNodes SEND_RECV
 * @param nodes RECV_ONLY NULLABLE LENGTH:numNodes
 */
CUresult cuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes);
/**
 * @param hGraph SEND_ONLY
 * @param numRootNodes SEND_RECV
 * @param rootNodes RECV_ONLY NULLABLE LENGTH:numRootNodes
 */
CUresult cuGraphGetRootNodes(CUgraph hGraph, CUgraphNode *rootNodes,
                             size_t *numRootNodes);
/**
 * @param hGraph SEND_ONLY
 * @param numEdges SEND_RECV
 * @param from RECV_ONLY NULLABLE LENGTH:numEdges
 * @param to RECV_ONLY NULLABLE LENGTH:numEdges
 * @param edgeData RECV_ONLY NULLABLE LENGTH:numEdges
 */
CUresult cuGraphGetEdges(CUgraph hGraph, CUgraphNode *from, CUgraphNode *to,
                         CUgraphEdgeData *edgeData, size_t *numEdges);
/**
 * @param hNode SEND_ONLY
 * @param numDependencies SEND_RECV
 * @param dependencies RECV_ONLY NULLABLE LENGTH:numDependencies
 * @param edgeData RECV_ONLY NULLABLE LENGTH:numDependencies
 */
CUresult cuGraphNodeGetDependencies(CUgraphNode hNode,
                                    CUgraphNode *dependencies,
                                    CUgraphEdgeData *edgeData,
                                    size_t *numDependencies);
/**
 * @param hNode SEND_ONLY
 * @param numDependentNodes SEND_RECV
 * @param dependentNodes RECV_ONLY NULLABLE LENGTH:numDependentNodes
 * @param edgeData RECV_ONLY NULLABLE LENGTH:numDependentNodes
 */
CUresult cuGraphNodeGetDependentNodes(CUgraphNode hNode,
                                      CUgraphNode *dependentNodes,
                                      CUgraphEdgeData *edgeData,
                                      size_t *numDependentNodes);
/**
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param from SEND_ONLY LENGTH:numDependencies
 * @param to SEND_ONLY LENGTH:numDependencies
 * @param edgeData SEND_ONLY NULLABLE LENGTH:numDependencies
 * @blocking - callers check graph edge validation synchronously
 */
CUresult cuGraphAddDependencies(CUgraph hGraph, const CUgraphNode *from,
                                const CUgraphNode *to,
                                const CUgraphEdgeData *edgeData,
                                size_t numDependencies);
/**
 * @param hGraph SEND_ONLY
 * @param numDependencies SEND_ONLY
 * @param from SEND_ONLY LENGTH:numDependencies
 * @param to SEND_ONLY LENGTH:numDependencies
 * @param edgeData SEND_ONLY NULLABLE LENGTH:numDependencies
 * @blocking - callers check graph edge validation synchronously
 */
CUresult cuGraphRemoveDependencies(CUgraph hGraph, const CUgraphNode *from,
                                   const CUgraphNode *to,
                                   const CUgraphEdgeData *edgeData,
                                   size_t numDependencies);
/**
 * @routingkey GRAPH hGraph
 * @routingfallback CONTEXT ctx
 * @param pHandle_out RECV_ONLY
 * @param hGraph SEND_ONLY
 * @param ctx SEND_ONLY
 * @param defaultLaunchValue SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuGraphConditionalHandleCreate(CUgraphConditionalHandle *pHandle_out,
                                        CUgraph hGraph, CUcontext ctx,
                                        unsigned int defaultLaunchValue,
                                        unsigned int flags);
/**
 * @param hNode SEND_ONLY
 */
CUresult cuGraphDestroyNode(CUgraphNode hNode) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_deep_node_cache_reset(hNode);
  return return_value;
}
/**
 * @disabled server - manual server retains graph staging resources
 * @recordowner GRAPH_EXEC phGraphExec
 * @param phGraphExec RECV_ONLY
 * @param hGraph SEND_ONLY
 * @param phErrorNode RECV_ONLY NULLABLE
 * @param bufferSize SEND_ONLY
 * @param logBuffer RECV_ONLY NULLABLE LENGTH:bufferSize ON_ERROR
 */
CUresult cuGraphInstantiate_v2(CUgraphExec *phGraphExec, CUgraph hGraph,
                               CUgraphNode *phErrorNode, char *logBuffer,
                               size_t bufferSize);
/**
 * @recordowner GRAPH_EXEC phGraphExec
 * @param phGraphExec SEND_RECV
 * @param hGraph SEND_ONLY
 * @param flags SEND_ONLY
 * @disabled server
 */
CUresult cuGraphInstantiateWithFlags(CUgraphExec *phGraphExec, CUgraph hGraph,
                                     unsigned long long flags);
/**
 * @recordowner GRAPH_EXEC phGraphExec
 * @param phGraphExec SEND_RECV
 * @param hGraph SEND_ONLY
 * @param instantiateParams SEND_RECV
 * @disabled server
 */
CUresult
cuGraphInstantiateWithParams(CUgraphExec *phGraphExec, CUgraph hGraph,
                             CUDA_GRAPH_INSTANTIATE_PARAMS *instantiateParams);
/**
 * @param hGraphExec SEND_ONLY
 * @param flags SEND_RECV
 */
CUresult cuGraphExecGetFlags(CUgraphExec hGraphExec, cuuint64_t *flags);
/**
 * @guard CUDA_VERSION >= 12020
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers act on a rejected node update
 */
CUresult cuGraphNodeSetParams(CUgraphNode hNode, CUgraphNodeParams *nodeParams);
/**
 * @guard CUDA_VERSION >= 12020
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                  CUgraphNodeParams *nodeParams);
/**
 * @disabled handle_cuGraphExecKernelNodeSetParams - manual kernel parameter
 * packing
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 */
CUresult
cuGraphExecKernelNodeSetParams_v2(CUgraphExec hGraphExec, CUgraphNode hNode,
                                  const CUDA_KERNEL_NODE_PARAMS *nodeParams);
/**
 * @disabled server
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param copyParams SEND_ONLY DEREF
 * @param ctx SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecMemcpyNodeSetParams(CUgraphExec hGraphExec,
                                        CUgraphNode hNode,
                                        const CUDA_MEMCPY3D *copyParams,
                                        CUcontext ctx);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param memsetParams SEND_ONLY DEREF
 * @param ctx SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult
cuGraphExecMemsetNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                               const CUDA_MEMSET_NODE_PARAMS *memsetParams,
                               CUcontext ctx);
/**
 * @disabled server - manual host callback trampoline (see cuGraphAddHostNode)
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY DEREF
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecHostNodeSetParams(CUgraphExec hGraphExec, CUgraphNode hNode,
                                      const CUDA_HOST_NODE_PARAMS *nodeParams);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param childGraph SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecChildGraphNodeSetParams(CUgraphExec hGraphExec,
                                            CUgraphNode hNode,
                                            CUgraph childGraph);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param event SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecEventRecordNodeSetEvent(CUgraphExec hGraphExec,
                                            CUgraphNode hNode, CUevent event);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param event SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecEventWaitNodeSetEvent(CUgraphExec hGraphExec,
                                          CUgraphNode hNode, CUevent event);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecExternalSemaphoresSignalNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_EXT_SEM_SIGNAL_NODE_PARAMS *nodeParams);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param nodeParams SEND_ONLY
 * @deeparray nodeParams extSemArray numExtSems
 * @deeparray nodeParams paramsArray numExtSems
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphExecExternalSemaphoresWaitNodeSetParams(
    CUgraphExec hGraphExec, CUgraphNode hNode,
    const CUDA_EXT_SEM_WAIT_NODE_PARAMS *nodeParams);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param isEnabled SEND_ONLY
 * @graphexecnode hGraphExec hNode
 * @blocking - callers fall back to re-instantiating when an in-place update is rejected
 */
CUresult cuGraphNodeSetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode,
                               unsigned int isEnabled);
/**
 * @param hGraphExec SEND_ONLY
 * @param hNode SEND_ONLY
 * @param isEnabled SEND_RECV
 * @graphexecnode hGraphExec hNode
 */
CUresult cuGraphNodeGetEnabled(CUgraphExec hGraphExec, CUgraphNode hNode,
                               unsigned int *isEnabled);
/**
 * @param hGraphExec SEND_ONLY
 * @param hStream SEND_ONLY
 */
CUresult cuGraphUpload(CUgraphExec hGraphExec, CUstream hStream);
/**
 * @param hGraphExec SEND_ONLY
 * @param hStream SEND_ONLY
 * @disabled server
 */
CUresult cuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  // The graph may re-record events it does not name here, so no cached
  // completion can be trusted past the launch.
  lupine_event_invalidate_all_completions(&lupine_events);
  return return_value;
}
/**
 * @param hGraphExec SEND_ONLY
 * @disabled server
 * @blocking - tearing down staging can wait for running work, which a held ticket must not
 */
CUresult cuGraphExecDestroy(CUgraphExec hGraphExec) {
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS)
    lupine_forget_graph_exec_owner(hGraphExec);
  return return_value;
}
/**
 * @param hGraph SEND_ONLY
 * @disabled server
 */
CUresult cuGraphDestroy(CUgraph hGraph) {
  auto cached_nodes = lupine_deep_cache_graph_nodes(hGraph);
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS) {
    for (CUgraphNode node : cached_nodes)
      lupine_deep_node_cache_reset(node);
  }
  return return_value;
}
#ifdef cuGraphExecUpdate
#undef cuGraphExecUpdate
#endif
/**
 * @graphexecupdate hGraphExec hGraph hErrorNode_out
 * @param hGraphExec SEND_ONLY
 * @param hGraph SEND_ONLY
 * @param hErrorNode_out RECV_ONLY NULLABLE
 * @param updateResult_out RECV_ONLY NULLABLE
 */
CUresult cuGraphExecUpdate(CUgraphExec hGraphExec, CUgraph hGraph,
                           CUgraphNode *hErrorNode_out,
                           CUgraphExecUpdateResult *updateResult_out);
/**
 * @graphexecupdate hGraphExec hGraph resultInfo
 * @param hGraphExec SEND_ONLY
 * @param hGraph SEND_ONLY
 * @param resultInfo SEND_RECV
 */
CUresult cuGraphExecUpdate_v2(CUgraphExec hGraphExec, CUgraph hGraph,
                              CUgraphExecUpdateResultInfo *resultInfo);
/**
 * @param dst SEND_ONLY
 * @param src SEND_ONLY
 */
CUresult cuGraphKernelNodeCopyAttributes(CUgraphNode dst, CUgraphNode src);
/**
 * @param hNode SEND_ONLY
 * @param attr SEND_ONLY
 * @param value_out SEND_RECV
 */
CUresult cuGraphKernelNodeGetAttribute(CUgraphNode hNode,
                                       CUkernelNodeAttrID attr,
                                       CUkernelNodeAttrValue *value_out);
/**
 * @param hNode SEND_ONLY
 * @param attr SEND_ONLY
 * @param value SEND_ONLY DEREF
 */
CUresult cuGraphKernelNodeSetAttribute(CUgraphNode hNode,
                                       CUkernelNodeAttrID attr,
                                       const CUkernelNodeAttrValue *value);
/**
 * @param hGraph SEND_ONLY
 * @param path SEND_ONLY NULL_TERMINATED
 * @param flags SEND_ONLY
 * @blocking - the file is written before the call returns
 */
CUresult cuGraphDebugDotPrint(CUgraph hGraph, const char *path,
                              unsigned int flags);
/**
 * @param object SEND_ONLY
 * @param count SEND_ONLY
 */
CUresult cuUserObjectRetain(CUuserObject object, unsigned int count);
/**
 * @param object SEND_ONLY
 * @param count SEND_ONLY
 */
CUresult cuUserObjectRelease(CUuserObject object, unsigned int count);
/**
 * @param graph SEND_ONLY
 * @param object SEND_ONLY
 * @param count SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuGraphRetainUserObject(CUgraph graph, CUuserObject object,
                                 unsigned int count, unsigned int flags);
/**
 * @param graph SEND_ONLY
 * @param object SEND_ONLY
 * @param count SEND_ONLY
 */
CUresult cuGraphReleaseUserObject(CUgraph graph, CUuserObject object,
                                  unsigned int count);
/**
 * @param numBlocks RECV_ONLY
 * @param func SEND_ONLY
 * @param blockSize SEND_ONLY
 * @param dynamicSMemSize SEND_ONLY
 */
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks,
                                                     CUfunction func,
                                                     int blockSize,
                                                     size_t dynamicSMemSize) {
  if (numBlocks == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  func = lupine_translate_private_function(func);
  route = lupine_route_for_function(func);
  if (!lupine_route_is_local(route) &&
      lupine_try_cached_occupancy(route, func, blockSize, dynamicSMemSize, 0,
                                  false, numBlocks))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_store_cached_occupancy(route, func, blockSize, dynamicSMemSize, 0,
                                  false, *numBlocks);
  return return_value;
}
/**
 * @param numBlocks RECV_ONLY
 * @param func SEND_ONLY
 * @param blockSize SEND_ONLY
 * @param dynamicSMemSize SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int *numBlocks, CUfunction func, int blockSize, size_t dynamicSMemSize,
    unsigned int flags) {
  if (numBlocks == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  func = lupine_translate_private_function(func);
  route = lupine_route_for_function(func);
  if (!lupine_route_is_local(route) &&
      lupine_try_cached_occupancy(route, func, blockSize, dynamicSMemSize,
                                  flags, true, numBlocks))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_store_cached_occupancy(route, func, blockSize, dynamicSMemSize,
                                  flags, true, *numBlocks);
  return return_value;
}
/**
 * @param minGridSize SEND_RECV
 * @param blockSize SEND_RECV
 * @param func SEND_ONLY
 * @param blockSizeToDynamicSMemSize NONE
 * @param dynamicSMemSize SEND_ONLY
 * @param blockSizeLimit SEND_ONLY
 */
CUresult
cuOccupancyMaxPotentialBlockSize(int *minGridSize, int *blockSize,
                                 CUfunction func,
                                 CUoccupancyB2DSize blockSizeToDynamicSMemSize,
                                 size_t dynamicSMemSize, int blockSizeLimit) {
  if (minGridSize == nullptr || blockSize == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (blockSizeToDynamicSMemSize != nullptr)
    return CUDA_ERROR_NOT_SUPPORTED;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param minGridSize SEND_RECV
 * @param blockSize SEND_RECV
 * @param func SEND_ONLY
 * @param blockSizeToDynamicSMemSize NONE
 * @param dynamicSMemSize SEND_ONLY
 * @param blockSizeLimit SEND_ONLY
 * @param flags SEND_ONLY
 */
CUresult cuOccupancyMaxPotentialBlockSizeWithFlags(
    int *minGridSize, int *blockSize, CUfunction func,
    CUoccupancyB2DSize blockSizeToDynamicSMemSize, size_t dynamicSMemSize,
    int blockSizeLimit, unsigned int flags) {
  if (minGridSize == nullptr || blockSize == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (blockSizeToDynamicSMemSize != nullptr)
    return CUDA_ERROR_NOT_SUPPORTED;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @param dynamicSmemSize SEND_RECV
 * @param func SEND_ONLY
 * @param numBlocks SEND_ONLY
 * @param blockSize SEND_ONLY
 */
CUresult cuOccupancyAvailableDynamicSMemPerBlock(size_t *dynamicSmemSize,
                                                 CUfunction func, int numBlocks,
                                                 int blockSize);
/**
 * @param clusterSize SEND_RECV
 * @param func SEND_ONLY
 * @param config SEND_ONLY
 * @deeparray config attrs numAttrs
 */
CUresult cuOccupancyMaxPotentialClusterSize(int *clusterSize, CUfunction func,
                                            const CUlaunchConfig *config);
/**
 * @param numClusters SEND_RECV
 * @param func SEND_ONLY
 * @param config SEND_ONLY
 * @deeparray config attrs numAttrs
 */
CUresult cuOccupancyMaxActiveClusters(int *numClusters, CUfunction func,
                                      const CUlaunchConfig *config);
/**
 * @param hTexRef SEND_ONLY
 * @param hArray SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuTexRefSetArray(CUtexref hTexRef, CUarray hArray, unsigned int Flags);
/**
 * @param hTexRef SEND_ONLY
 * @param hMipmappedArray SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuTexRefSetMipmappedArray(CUtexref hTexRef,
                                   CUmipmappedArray hMipmappedArray,
                                   unsigned int Flags);
/**
 * @param ByteOffset SEND_RECV
 * @param hTexRef SEND_ONLY
 * @param dptr SEND_ONLY
 * @param bytes SEND_ONLY
 */
CUresult cuTexRefSetAddress_v2(size_t *ByteOffset, CUtexref hTexRef,
                               CUdeviceptr dptr, size_t bytes);
/**
 * @param hTexRef SEND_ONLY
 * @param desc SEND_ONLY DEREF
 * @param dptr SEND_ONLY
 * @param Pitch SEND_ONLY
 */
CUresult cuTexRefSetAddress2D_v3(CUtexref hTexRef,
                                 const CUDA_ARRAY_DESCRIPTOR *desc,
                                 CUdeviceptr dptr, size_t Pitch);
/**
 * @param hTexRef SEND_ONLY
 * @param fmt SEND_ONLY
 * @param NumPackedComponents SEND_ONLY
 */
CUresult cuTexRefSetFormat(CUtexref hTexRef, CUarray_format fmt,
                           int NumPackedComponents);
/**
 * @param hTexRef SEND_ONLY
 * @param dim SEND_ONLY
 * @param am SEND_ONLY
 */
CUresult cuTexRefSetAddressMode(CUtexref hTexRef, int dim, CUaddress_mode am);
/**
 * @param hTexRef SEND_ONLY
 * @param fm SEND_ONLY
 */
CUresult cuTexRefSetFilterMode(CUtexref hTexRef, CUfilter_mode fm);
/**
 * @param hTexRef SEND_ONLY
 * @param fm SEND_ONLY
 */
CUresult cuTexRefSetMipmapFilterMode(CUtexref hTexRef, CUfilter_mode fm);
/**
 * @param hTexRef SEND_ONLY
 * @param bias SEND_ONLY
 */
CUresult cuTexRefSetMipmapLevelBias(CUtexref hTexRef, float bias);
/**
 * @param hTexRef SEND_ONLY
 * @param minMipmapLevelClamp SEND_ONLY
 * @param maxMipmapLevelClamp SEND_ONLY
 */
CUresult cuTexRefSetMipmapLevelClamp(CUtexref hTexRef,
                                     float minMipmapLevelClamp,
                                     float maxMipmapLevelClamp);
/**
 * @param hTexRef SEND_ONLY
 * @param maxAniso SEND_ONLY
 */
CUresult cuTexRefSetMaxAnisotropy(CUtexref hTexRef, unsigned int maxAniso);
/**
 * @param hTexRef SEND_ONLY
 * @param pBorderColor SEND_ONLY SIZE:16
 */
CUresult cuTexRefSetBorderColor(CUtexref hTexRef, float *pBorderColor);
/**
 * @param hTexRef SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuTexRefSetFlags(CUtexref hTexRef, unsigned int Flags);
/**
 * @param pdptr SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetAddress_v2(CUdeviceptr *pdptr, CUtexref hTexRef);
/**
 * @param phArray SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetArray(CUarray *phArray, CUtexref hTexRef);
/**
 * @param phMipmappedArray SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetMipmappedArray(CUmipmappedArray *phMipmappedArray,
                                   CUtexref hTexRef);
/**
 * @param pam SEND_RECV
 * @param hTexRef SEND_ONLY
 * @param dim SEND_ONLY
 */
CUresult cuTexRefGetAddressMode(CUaddress_mode *pam, CUtexref hTexRef, int dim);
/**
 * @param pfm SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetFilterMode(CUfilter_mode *pfm, CUtexref hTexRef);
/**
 * @param pFormat SEND_RECV
 * @param pNumChannels SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetFormat(CUarray_format *pFormat, int *pNumChannels,
                           CUtexref hTexRef);
/**
 * @param pfm SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetMipmapFilterMode(CUfilter_mode *pfm, CUtexref hTexRef);
/**
 * @param pbias SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetMipmapLevelBias(float *pbias, CUtexref hTexRef);
/**
 * @param pminMipmapLevelClamp SEND_RECV
 * @param pmaxMipmapLevelClamp SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetMipmapLevelClamp(float *pminMipmapLevelClamp,
                                     float *pmaxMipmapLevelClamp,
                                     CUtexref hTexRef);
/**
 * @param pmaxAniso SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetMaxAnisotropy(int *pmaxAniso, CUtexref hTexRef);
/**
 * @param pBorderColor RECV_ONLY SIZE:16
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetBorderColor(float *pBorderColor, CUtexref hTexRef);
/**
 * @param pFlags SEND_RECV
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefGetFlags(unsigned int *pFlags, CUtexref hTexRef);
/**
 * @param pTexRef SEND_RECV
 */
CUresult cuTexRefCreate(CUtexref *pTexRef);
/**
 * @param hTexRef SEND_ONLY
 */
CUresult cuTexRefDestroy(CUtexref hTexRef);
/**
 * @param hSurfRef SEND_ONLY
 * @param hArray SEND_ONLY
 * @param Flags SEND_ONLY
 */
CUresult cuSurfRefSetArray(CUsurfref hSurfRef, CUarray hArray,
                           unsigned int Flags);
/**
 * @param phArray SEND_RECV
 * @param hSurfRef SEND_ONLY
 */
CUresult cuSurfRefGetArray(CUarray *phArray, CUsurfref hSurfRef);
/**
 * @param pTexObject SEND_RECV
 * @param pResDesc SEND_ONLY DEREF
 * @param pTexDesc SEND_ONLY NULLABLE
 * @param pResViewDesc SEND_ONLY NULLABLE
 */
CUresult cuTexObjectCreate(CUtexObject *pTexObject,
                           const CUDA_RESOURCE_DESC *pResDesc,
                           const CUDA_TEXTURE_DESC *pTexDesc,
                           const CUDA_RESOURCE_VIEW_DESC *pResViewDesc);
/**
 * @param texObject SEND_ONLY
 */
CUresult cuTexObjectDestroy(CUtexObject texObject);
/**
 * @param pResDesc SEND_RECV
 * @param texObject SEND_ONLY
 */
CUresult cuTexObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                    CUtexObject texObject);
/**
 * @param pTexDesc SEND_RECV
 * @param texObject SEND_ONLY
 */
CUresult cuTexObjectGetTextureDesc(CUDA_TEXTURE_DESC *pTexDesc,
                                   CUtexObject texObject);
/**
 * @param pResViewDesc SEND_RECV
 * @param texObject SEND_ONLY
 */
CUresult cuTexObjectGetResourceViewDesc(CUDA_RESOURCE_VIEW_DESC *pResViewDesc,
                                        CUtexObject texObject);
/**
 * @param pSurfObject SEND_RECV
 * @param pResDesc SEND_ONLY DEREF
 */
CUresult cuSurfObjectCreate(CUsurfObject *pSurfObject,
                            const CUDA_RESOURCE_DESC *pResDesc);
/**
 * @param surfObject SEND_ONLY
 */
CUresult cuSurfObjectDestroy(CUsurfObject surfObject);
/**
 * @param pResDesc SEND_RECV
 * @param surfObject SEND_ONLY
 */
CUresult cuSurfObjectGetResourceDesc(CUDA_RESOURCE_DESC *pResDesc,
                                     CUsurfObject surfObject);
/**
 * @routingkey DEVICEPTR globalAddress
 * @param tensorMap RECV_ONLY
 * @param tensorDataType SEND_ONLY
 * @param tensorRank SEND_ONLY
 * @param globalAddress SEND_ONLY
 * @param globalDim SEND_ONLY LENGTH:tensorRank
 * @param globalStrides SEND_ONLY LENGTH:tensorRank-1
 * @param boxDim SEND_ONLY LENGTH:tensorRank
 * @param elementStrides SEND_ONLY LENGTH:tensorRank
 * @param interleave SEND_ONLY
 * @param swizzle SEND_ONLY
 * @param l2Promotion SEND_ONLY
 * @param oobFill SEND_ONLY
 * @guard CUDA_VERSION >= 12000
 */
CUresult cuTensorMapEncodeTiled(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress, const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides, const cuuint32_t *boxDim,
    const cuuint32_t *elementStrides, CUtensorMapInterleave interleave,
    CUtensorMapSwizzle swizzle, CUtensorMapL2promotion l2Promotion,
    CUtensorMapFloatOOBfill oobFill) {
  if (tensorMap == nullptr || tensorRank == 0 || tensorRank > 5 ||
      globalAddress == nullptr || globalDim == nullptr ||
      globalStrides == nullptr || boxDim == nullptr ||
      elementStrides == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  std::string key;
  uint64_t generation = 0;
  if (!lupine_route_is_local(route) &&
      lupine_tensor_map_cache_lookup(
          route, tensorDataType, tensorRank, globalAddress, globalDim,
          globalStrides, boxDim, elementStrides, interleave, swizzle,
          l2Promotion, oobFill, &key, &generation, tensorMap))
    return CUDA_SUCCESS;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && !lupine_route_is_local(route))
    lupine_tensor_map_cache_insert(std::move(key), generation, *tensorMap);
  return return_value;
}
/**
 * @routingkey DEVICEPTR globalAddress
 * @param tensorMap RECV_ONLY
 * @param tensorDataType SEND_ONLY
 * @param tensorRank SEND_ONLY
 * @param globalAddress SEND_ONLY
 * @param globalDim SEND_ONLY LENGTH:tensorRank
 * @param globalStrides SEND_ONLY LENGTH:tensorRank-1
 * @param pixelBoxLowerCorner SEND_ONLY LENGTH:tensorRank-2
 * @param pixelBoxUpperCorner SEND_ONLY LENGTH:tensorRank-2
 * @param channelsPerPixel SEND_ONLY
 * @param pixelsPerColumn SEND_ONLY
 * @param elementStrides SEND_ONLY LENGTH:tensorRank
 * @param interleave SEND_ONLY
 * @param swizzle SEND_ONLY
 * @param l2Promotion SEND_ONLY
 * @param oobFill SEND_ONLY
 * @guard CUDA_VERSION >= 12000
 */
CUresult cuTensorMapEncodeIm2col(
    CUtensorMap *tensorMap, CUtensorMapDataType tensorDataType,
    cuuint32_t tensorRank, void *globalAddress, const cuuint64_t *globalDim,
    const cuuint64_t *globalStrides, const int *pixelBoxLowerCorner,
    const int *pixelBoxUpperCorner, cuuint32_t channelsPerPixel,
    cuuint32_t pixelsPerColumn, const cuuint32_t *elementStrides,
    CUtensorMapInterleave interleave, CUtensorMapSwizzle swizzle,
    CUtensorMapL2promotion l2Promotion, CUtensorMapFloatOOBfill oobFill) {
  if (tensorMap == nullptr || tensorRank < 3 || tensorRank > 5 ||
      globalAddress == nullptr || globalDim == nullptr ||
      globalStrides == nullptr || pixelBoxLowerCorner == nullptr ||
      pixelBoxUpperCorner == nullptr || elementStrides == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey DEVICEPTR globalAddress
 * @param tensorMap SEND_RECV
 * @param globalAddress SEND_ONLY
 * @guard CUDA_VERSION >= 12000
 */
CUresult cuTensorMapReplaceAddress(CUtensorMap *tensorMap, void *globalAddress);
/**
 * @routingkey DEFAULT
 * @param canAccessPeer SEND_RECV
 * @param dev SEND_ONLY
 * @param peerDev SEND_ONLY
 */
CUresult cuDeviceCanAccessPeer(int *canAccessPeer, CUdevice dev,
                               CUdevice peerDev) {
  if (canAccessPeer == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  lupine_route peer_route = lupine_route_for_device(&peerDev);
  route = lupine_route_for_device(&dev);
  if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE ||
      peer_route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
    return CUDA_ERROR_INVALID_DEVICE;
  if (!lupine_routes_share_server(route, peer_route)) {
    *canAccessPeer = 0;
    return CUDA_SUCCESS;
  }
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey CURRENT_CONTEXT
 * @param peerContext SEND_ONLY
 * @param Flags SEND_ONLY
 * @blocking - the handwritten client returns the server's status
 */
CUresult cuCtxEnablePeerAccess(CUcontext peerContext, unsigned int Flags) {
  if (lupine_route_identity(route) !=
      lupine_route_identity(lupine_route_for_context(peerContext)))
    return CUDA_ERROR_PEER_ACCESS_UNSUPPORTED;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey CURRENT_CONTEXT
 * @param peerContext SEND_ONLY
 * @blocking - the handwritten client returns the server's status
 */
CUresult cuCtxDisablePeerAccess(CUcontext peerContext) {
  if (lupine_route_identity(route) !=
      lupine_route_identity(lupine_route_for_context(peerContext)))
    return CUDA_ERROR_PEER_ACCESS_NOT_ENABLED;
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
/**
 * @routingkey DEFAULT
 * @param value SEND_RECV
 * @param attrib SEND_ONLY
 * @param srcDevice SEND_ONLY
 * @param dstDevice SEND_ONLY
 */
CUresult cuDeviceGetP2PAttribute(int *value, CUdevice_P2PAttribute attrib,
                                 CUdevice srcDevice, CUdevice dstDevice) {
  if (value == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  if (srcDevice == dstDevice)
    return CUDA_ERROR_INVALID_DEVICE;
  lupine_route dst_route = lupine_route_for_device(&dstDevice);
  route = lupine_route_for_device(&srcDevice);
  if (route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE ||
      dst_route.kind == LUPINE_ROUTE_UNKNOWN_DEVICE)
    return CUDA_ERROR_INVALID_DEVICE;
  if (route.kind == LUPINE_ROUTE_INVALID ||
      dst_route.kind == LUPINE_ROUTE_INVALID)
    return CUDA_ERROR_DEVICE_UNAVAILABLE;
  if (!lupine_routes_share_server(route, dst_route)) {
    *value = 0;
    return CUDA_SUCCESS;
  }
  CUresult return_value = LUPINE_GENERATED_CALL();
  return return_value;
}
// GL objects belong to the client's context. Remote routes stage their data.
CUresult cuGraphicsUnregisterResource(CUgraphicsResource resource) {
  return graphics::UnregisterResource(resource);
}
CUresult cuGraphicsSubResourceGetMappedArray(CUarray *pArray,
                                             CUgraphicsResource resource,
                                             unsigned int arrayIndex,
                                             unsigned int mipLevel) {
  if (pArray == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  graphics::locked_mapping staged(resource);
  if (auto status = staged.status(); status != CUDA_SUCCESS)
    return status;
  if (staged->layers.empty())
    return CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
  if (arrayIndex >= staged->layers.size() || mipLevel >= staged->mip_levels)
    return CUDA_ERROR_INVALID_VALUE;
  return cuMipmappedArrayGetLevel(pArray, staged->layers[arrayIndex], mipLevel);
}
CUresult
cuGraphicsResourceGetMappedMipmappedArray(CUmipmappedArray *pMipmappedArray,
                                          CUgraphicsResource resource) {
  if (pMipmappedArray == nullptr)
    return CUDA_ERROR_INVALID_VALUE;
  graphics::locked_mapping staged(resource);
  if (auto status = staged.status(); status != CUDA_SUCCESS)
    return status;
  if (staged->layers.empty())
    return CUDA_ERROR_NOT_MAPPED_AS_ARRAY;
  // Cube maps and array textures are staged a face or layer at a time, which
  // no single mipmapped array describes.
  if (staged->layered)
    return CUDA_ERROR_NOT_SUPPORTED;
  *pMipmappedArray = staged->layers[0];
  return CUDA_SUCCESS;
}
CUresult cuGraphicsResourceGetMappedPointer_v2(CUdeviceptr *pDevPtr,
                                               size_t *pSize,
                                               CUgraphicsResource resource) {
  graphics::locked_mapping staged(resource);
  if (auto status = staged.status(); status != CUDA_SUCCESS)
    return status;
  if (!staged->layers.empty())
    return CUDA_ERROR_NOT_MAPPED_AS_POINTER;
  if (pDevPtr != nullptr)
    *pDevPtr = staged->device;
  if (pSize != nullptr)
    *pSize = staged->size;
  return CUDA_SUCCESS;
}
CUresult cuGraphicsResourceSetMapFlags_v2(CUgraphicsResource resource,
                                          unsigned int flags) {
  graphics::locked_mapping staged(resource);
  if (!staged)
    return CUDA_ERROR_INVALID_HANDLE;
  if (flags > CU_GRAPHICS_MAP_RESOURCE_FLAGS_WRITE_DISCARD)
    return CUDA_ERROR_INVALID_VALUE;
  if (staged->mapped)
    return CUDA_ERROR_ALREADY_MAPPED;
  staged->map_flags = flags;
  return CUDA_SUCCESS;
}
CUresult cuGraphicsMapResources(unsigned int count,
                                CUgraphicsResource *resources,
                                CUstream hStream) {
  return graphics::TransferResources(count, resources, hStream, true);
}
CUresult cuGraphicsUnmapResources(unsigned int count,
                                  CUgraphicsResource *resources,
                                  CUstream hStream) {
  return graphics::TransferResources(count, resources, hStream, false);
}
CUresult cuGraphicsGLRegisterBuffer(CUgraphicsResource *pCudaResource,
                                    GLuint buffer, unsigned int Flags) {
  return graphics::Register(pCudaResource, buffer, std::nullopt, Flags);
}
CUresult cuGraphicsGLRegisterImage(CUgraphicsResource *pCudaResource,
                                   GLuint image, GLenum target,
                                   unsigned int Flags) {
  return graphics::Register(pCudaResource, image, target, Flags);
}
CUresult cuGLGetDevices_v2(unsigned int *pCudaDeviceCount,
                           CUdevice *pCudaDevices, unsigned int cudaDeviceCount,
                           CUGLDeviceList deviceList) {
  if (deviceList < CU_GL_DEVICE_LIST_ALL ||
      deviceList > CU_GL_DEVICE_LIST_NEXT_FRAME)
    return CUDA_ERROR_INVALID_VALUE;
  if (!graphics::has_context())
    return CUDA_ERROR_INVALID_GRAPHICS_CONTEXT;
  // Staging serves any device, so every device can share the GL context.
  int count = 0;
  CUresult result = cuDeviceGetCount(&count);
  if (result != CUDA_SUCCESS)
    return result;
  if (pCudaDeviceCount != nullptr)
    *pCudaDeviceCount = static_cast<unsigned int>(count);
  for (unsigned int i = 0; pCudaDevices != nullptr && i < cudaDeviceCount &&
                           i < static_cast<unsigned int>(count);
       ++i) {
    result = cuDeviceGet(&pCudaDevices[i], static_cast<int>(i));
    if (result != CUDA_SUCCESS)
      return result;
  }
  return CUDA_SUCCESS;
}
/**
 * @guard CUDA_VERSION >= 12090
 * @disabled - manual persistent callback forwarding and handle routing
 */
CUresult cuLogsRegisterCallback(CUlogsCallback callbackFunc, void *userData,
                                CUlogsCallbackHandle *callback_out);
/**
 * @guard CUDA_VERSION >= 12090
 * @disabled - manual callback handle routing and lifecycle management
 */
CUresult cuLogsUnregisterCallback(CUlogsCallbackHandle callback);
/**
 * @guard CUDA_VERSION >= 12090
 * @param iterator_out RECV_ONLY NULLABLE
 * @param flags SEND_ONLY
 */
CUresult cuLogsCurrent(CUlogIterator *iterator_out, unsigned int flags);
/**
 * @guard CUDA_VERSION >= 12090
 * @param iterator SEND_RECV NULLABLE
 * @param pathToFile SEND_ONLY NULL_TERMINATED
 * @param flags SEND_ONLY
 */
CUresult cuLogsDumpToFile(CUlogIterator *iterator, const char *pathToFile,
                          unsigned int flags);
/**
 * @guard CUDA_VERSION >= 12090
 * @param iterator SEND_RECV NULLABLE
 * @param size SEND_RECV
 * @param buffer RECV_ONLY NULLABLE LENGTH:size
 * @param flags SEND_ONLY
 */
CUresult cuLogsDumpToMemory(CUlogIterator *iterator, char *buffer, size_t *size,
                            unsigned int flags) {
  size_t buffer_capacity = size != nullptr ? *size : 0;
  CUresult return_value = LUPINE_GENERATED_CALL();
  if (return_value == CUDA_SUCCESS && buffer != nullptr && size != nullptr &&
      buffer_capacity > *size)
    buffer[*size] = '\0';
  return return_value;
}
/**
 * @guard CUDA_VERSION >= 12010
 * @param attrib SEND_ONLY
 * @param size SEND_RECV
 * @param value RECV_ONLY LENGTH:size
 */
CUresult cuCoredumpGetAttributeGlobal(CUcoredumpSettings attrib, void *value,
                                      size_t *size);
/**
 * @guard CUDA_VERSION >= 12010
 * @param attrib SEND_ONLY
 * @param size SEND_RECV
 * @param value SEND_ONLY LENGTH:size
 */
CUresult cuCoredumpSetAttributeGlobal(CUcoredumpSettings attrib, void *value,
                                      size_t *size);

// Registry-only operations without API declarations above. The code generator
// reads these annotations directly; the C++ parser intentionally ignores them.
#if 0
/** @disabled */
void cuGetExportTableMetadata();
/** @disabled */
void cuPrivateGetModuleNode();
/** @disabled */
void lupineFunctionParamLayoutSnapshot();
/** @disabled */
void lupineFunctionAttributeSnapshot();
/** @disabled handle_cuGraphAddNode */
void cuGraphAddNode_v2();
/** @disabled */
void lupineStreamPoolInit();
/** @disabled */
void lupineEventCreateBatch();
/** @disabled */
void lupineEventNotify();
/** @disabled */
void lupineLibraryLoadBatch();
/** @disabled */
void cuStreamBeginCaptureToGraph();
/** @disabled handle_cuStreamGetCaptureInfo */
void cuStreamGetCaptureInfo_v3();
/** @disabled */
void lupineManagedHostFlush();
/** @disabled */
void lupineDeviceSnapshot();
/** @disabled */
void lupineBulkChunk();
/** @disabled */
void lupineMemcpyHtoDBulk();
/** @disabled */
void lupineBulkRead();
/** @disabled */
void lupineMemcpyDtoHBulk();
/** @disabled */
void lupineDtohPush();
#endif
