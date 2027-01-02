#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda.h>
#include <errno.h>
#if defined(__linux__)
#include <sys/mman.h> // memfd_create
#include <sys/syscall.h>
#endif
#include <future>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <stdio.h>
#include <string>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <vector>

#include <list>

#include "cuda_compat.h"

#include "cache.h"
#include "codegen/gen_rpc_ids.h"
#include "cuda_server.h"
#include "cuda_server_memcpy.h"
#include "events.h"
#include "ipc.h"
#include "lupine_attr_sizes.h"
#include "lupine_fatbin.h"
#include "lupine_log.h"
#include "monitoring.h"
#include "rpc.h"
#include "server_checkpoint.h"
#include "shared_host.h"
#include "va_arena.h"

#ifdef _WIN32
#include <io.h>
#define lupine_ipc_close_fd _close
#else
#include <unistd.h>
#define lupine_ipc_close_fd close
#endif

#if defined(__linux__)
static thread_local conn_t *lupine_server_va_connection = nullptr;
#endif

// The mmap interposer places the driver's managed VA reservations made inside
// `allocate` in the connection's identity arena: cuMemAllocManaged and the
// __managed__ globals a module load creates.
template <typename F>
static CUresult lupine_in_va_arena(conn_t *conn, F &&allocate) {
#if defined(__linux__)
  if (conn->va_size != 0) {
    conn_t *previous = lupine_server_va_connection;
    lupine_server_va_connection = conn;
    CUresult result = allocate();
    lupine_server_va_connection = previous;
    return result;
  }
#endif
  return allocate();
}

namespace {

// Metadata warming uses expected failing CUDA queries to find parameter-list
// boundaries and unsupported attributes. These are Lupine's queries, rather
// than application calls, and must not be surfaced to application log hooks.
thread_local unsigned lupine_internal_cuda_query_depth = 0;

class lupine_internal_cuda_query {
public:
  lupine_internal_cuda_query() { ++lupine_internal_cuda_query_depth; }
  ~lupine_internal_cuda_query() { --lupine_internal_cuda_query_depth; }
  lupine_internal_cuda_query(const lupine_internal_cuda_query &) = delete;
  lupine_internal_cuda_query &
  operator=(const lupine_internal_cuda_query &) = delete;
};

bool lupine_is_internal_cuda_query() {
  return lupine_internal_cuda_query_depth != 0;
}

} // namespace

#ifdef cuGraphInstantiate_v2
#undef cuGraphInstantiate_v2
#endif
extern "C" CUresult CUDAAPI cuGraphInstantiate_v2(CUgraphExec *phGraphExec,
                                                  CUgraph hGraph,
                                                  CUgraphNode *phErrorNode,
                                                  char *logBuffer,
                                                  size_t bufferSize);

static constexpr uint32_t LUPINE_MODULE_IMAGE_FATBINC_V1 = 1;
static constexpr uint32_t LUPINE_MODULE_IMAGE_FATBIN_RAW = 2;
static constexpr uint32_t LUPINE_MODULE_IMAGE_FATBINC_V2 = 3;
static constexpr uint32_t LUPINE_PRIVATE_EXPORT_MAX_SLOTS = 256;

template <typename T, size_t N> struct lupine_inline_vec {
  T stack[N];
  std::vector<T> overflow;
  size_t count = 0;

  void push(const T &val) {
    if (overflow.empty() && count < N) {
      stack[count++] = val;
      return;
    }
    if (overflow.empty()) {
      overflow.reserve(N * 2);
      overflow.assign(stack, stack + count);
    }
    overflow.push_back(val);
    ++count;
  }

  const T *data() const { return overflow.empty() ? stack : overflow.data(); }
};

struct lupine_attribute_record {
  CUresult result = CUDA_ERROR_UNKNOWN;
  int attribute = 0;
  int value = 0;
};
static_assert(sizeof(lupine_attribute_record) == 12);

static int
lupine_write_attribute_records(conn_t *conn,
                               const lupine_attribute_record *attributes,
                               const uint32_t &attribute_count) {
  return rpc_write(conn, &attribute_count, sizeof(attribute_count)) < 0 ||
                 rpc_write(conn, attributes,
                           attribute_count * sizeof(*attributes)) < 0
             ? -1
             : 0;
}

struct lupine_jit_state {
  static constexpr unsigned int kInlineCap = 16;
  unsigned int num_options = 0;
  lupine_inline_buf<CUjit_option, kInlineCap> opt_buf;
  lupine_inline_buf<void *, kInlineCap> val_buf;
  lupine_inline_buf<size_t, kInlineCap> len_buf;
  CUjit_option *options = nullptr;
  void **option_values = nullptr;
  size_t *output_lengths = nullptr;
  size_t info_log_size = 0;
  char *info_log = nullptr;
  size_t error_log_size = 0;
  char *error_log = nullptr;

  lupine_jit_state() = default;
  lupine_jit_state(const lupine_jit_state &) = delete;
  lupine_jit_state &operator=(const lupine_jit_state &) = delete;
  ~lupine_jit_state() { clear(); }

  void clear() {
    opt_buf.reset();
    val_buf.reset();
    len_buf.reset();
    std::free(info_log);
    std::free(error_log);
    num_options = 0;
    options = nullptr;
    option_values = nullptr;
    output_lengths = nullptr;
    info_log_size = 0;
    info_log = nullptr;
    error_log_size = 0;
    error_log = nullptr;
  }
};

static int lupine_alloc_jit_log(char **log_buf, size_t size, void **slot) {
  if (slot == nullptr) {
    return 0;
  }
  *log_buf = static_cast<char *>(std::malloc(size));
  if (size != 0) {
    if (*log_buf == nullptr) {
      return -1;
    }
    std::memset(*log_buf, 0, size);
  }
  *slot = *log_buf;
  return 0;
}

static int lupine_read_jit_options(conn_t *conn, lupine_jit_state *jit) {
  if (rpc_read(conn, &jit->num_options, sizeof(jit->num_options)) < 0) {
    return -1;
  }
  if (jit->num_options == 0) {
    jit->options = nullptr;
    jit->option_values = nullptr;
    jit->output_lengths = nullptr;
    return 0;
  }
  jit->options = jit->opt_buf.alloc(jit->num_options);
  jit->option_values = jit->val_buf.alloc(jit->num_options);
  jit->output_lengths = jit->len_buf.alloc(jit->num_options);
  if (rpc_read(conn, jit->options, jit->num_options * sizeof(*jit->options)) <
          0 ||
      rpc_read(conn, jit->option_values,
               jit->num_options * sizeof(*jit->option_values)) < 0) {
    return -1;
  }
  void **info_slot = nullptr;
  void **error_slot = nullptr;
  for (unsigned int i = 0; i < jit->num_options; ++i) {
    if (jit->options[i] == CU_JIT_INFO_LOG_BUFFER && jit->option_values[i]) {
      info_slot = &jit->option_values[i];
    } else if (jit->options[i] == CU_JIT_ERROR_LOG_BUFFER &&
               jit->option_values[i]) {
      error_slot = &jit->option_values[i];
    } else if (jit->options[i] == CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES) {
      jit->info_log_size = reinterpret_cast<uintptr_t>(jit->option_values[i]);
    } else if (jit->options[i] == CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES) {
      jit->error_log_size = reinterpret_cast<uintptr_t>(jit->option_values[i]);
    }
  }
  return lupine_alloc_jit_log(&jit->info_log, jit->info_log_size, info_slot) <
                     0 ||
                 lupine_alloc_jit_log(&jit->error_log, jit->error_log_size,
                                      error_slot) < 0
             ? -1
             : 0;
}

// Every JIT option value the driver may rewrite is echoed back: the log
// buffers as the bytes written into them, everything else as the option value
// word the driver left in the server's array (CU_JIT_WALL_TIME and the log
// sizes are rewritten there by value, not through the caller's pointer).
static int lupine_write_jit_outputs(conn_t *conn, lupine_jit_state *jit) {
  for (unsigned int i = 0; i < jit->num_options; ++i) {
    const bool is_log = jit->options[i] == CU_JIT_INFO_LOG_BUFFER ||
                        jit->options[i] == CU_JIT_ERROR_LOG_BUFFER;
    const void *output = &jit->option_values[i];
    size_t output_length = sizeof(jit->option_values[i]);
    if (jit->options[i] == CU_JIT_INFO_LOG_BUFFER) {
      output = jit->info_log;
      output_length = output == nullptr ? 0 : jit->info_log_size;
    } else if (jit->options[i] == CU_JIT_ERROR_LOG_BUFFER) {
      output = jit->error_log;
      output_length = output == nullptr ? 0 : jit->error_log_size;
    }
    if (is_log && output != nullptr && output_length != 0) {
      const auto *end =
          static_cast<const char *>(std::memchr(output, '\0', output_length));
      if (end != nullptr) {
        output_length = end - static_cast<const char *>(output);
      }
    }
    jit->output_lengths[i] = output_length;
    if (rpc_write(conn, &jit->output_lengths[i],
                  sizeof(jit->output_lengths[i])) < 0 ||
        rpc_write(conn, output, output_length) < 0) {
      return -1;
    }
  }
  return 0;
}

// The CUDA linker requires output option buffers to remain valid for the
// lifetime of CUlinkState. The mutex serializes cuLinkDestroy against a
// concurrent cuLinkComplete on another RPC lane: the cubin buffer returned by
// cuLinkComplete is driver-owned and freed by cuLinkDestroy, so it must stay
// locked out until the response holding that buffer has been flushed.
struct lupine_link_state {
  CUlinkState cuda_state = nullptr;
  lupine_jit_state jit;
  std::mutex mutex;
};

template <size_t N>
static bool lupine_image_contains(const unsigned char *image, size_t image_size,
                                  const char (&needle)[N]) {
  return std::search(image, image + image_size, needle, needle + N - 1) !=
         image + image_size;
}

// PTX names vprintf directly and cubins retain it in their symbol data. A
// fatbin whose members are all compressed exposes neither representation, so
// keep capture enabled for that unknown case rather than dropping output.
static void lupine_note_device_stdout_image(const unsigned char *image,
                                            size_t image_size) {
  uint32_t magic = 0;
  if (image_size >= sizeof(magic)) {
    memcpy(&magic, image, sizeof(magic));
  }
  if (lupine_image_contains(image, image_size, "vprintf") ||
      (magic == LUPINE_FATBIN_MAGIC &&
       !lupine_image_contains(image, image_size, "\177ELF") &&
       !lupine_image_contains(image, image_size, ".version"))) {
    lupine_require_stdout_capture();
  }
}

struct lupine_private_module_node_capture {
  void *node = nullptr;
  uint64_t owner = 0;
  uint64_t count = 0;
};

#if CUDA_VERSION >= 12090
struct lupine_logs_callback_data {
  std::atomic<conn_t *> conn;
  CUlogsCallback callback = nullptr;
  void *user_data = nullptr;
};

static std::mutex &lupine_logs_callback_mutex() {
  return lupine_leaked<std::mutex>([] {});
}

static std::unordered_map<CUlogsCallbackHandle, lupine_logs_callback_data *> &
lupine_logs_callbacks() {
  return lupine_leaked<
      std::unordered_map<CUlogsCallbackHandle, lupine_logs_callback_data *>>(
      [] {});
}
#endif

// A fire-and-forget failure is reported by the next synchronizing response.
bool lupine_stream_query_unsettled(conn_t *conn, CUstream stream) {
  CUstreamCaptureStatus capture = CU_STREAM_CAPTURE_STATUS_NONE;
  return rpc_request_unsettled(conn) &&
         cuStreamIsCapturing(stream, &capture) == CUDA_SUCCESS &&
         capture == CU_STREAM_CAPTURE_STATUS_NONE;
}

void lupine_keep_async_error(conn_t *conn, CUresult result) {
  int none = CUDA_SUCCESS;
  if (result != CUDA_SUCCESS) {
    __atomic_compare_exchange_n(&conn->first_async_error, &none,
                                static_cast<int>(result), false,
                                __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  }
}

bool lupine_unanswered(conn_t *conn, CUresult result) {
  if (rpc_request_awaited(conn)) {
    return false;
  }
  lupine_keep_async_error(conn, result);
  return true;
}

CUresult lupine_take_async_error(conn_t *conn, CUresult result) {
  if (__atomic_load_n(&conn->first_async_error, __ATOMIC_RELAXED) == 0) {
    return result;
  }
  int error =
      __atomic_exchange_n(&conn->first_async_error, 0, __ATOMIC_RELAXED);
  return error == CUDA_SUCCESS ? result : static_cast<CUresult>(error);
}

static uint64_t lupine_fnv1a64(const void *data, size_t size) {
  static constexpr uint64_t kOffset = 14695981039346656037ull;
  static constexpr uint64_t kPrime = 1099511628211ull;
  const auto *bytes = static_cast<const unsigned char *>(data);
  uint64_t hash = kOffset;
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= kPrime;
  }
  return hash;
}

static uint64_t lupine_export_slot_hash(const void *fn) {
  if (fn == nullptr) {
    return 0;
  }
#ifdef _WIN32
  MEMORY_BASIC_INFORMATION info = {};
  if (VirtualQuery(fn, &info, sizeof(info)) == 0 ||
      info.AllocationBase == nullptr) {
    return 0;
  }
#else
  Dl_info info = {};
  if (dladdr(fn, &info) == 0 || info.dli_fname == nullptr) {
    return 0;
  }
#endif
  return lupine_fnv1a64(fn, 32);
}

int handle_cuGetExportTableMetadata(conn_t *conn) {
  CUuuid uuid = {};
  int request_id;
  CUresult result = CUDA_ERROR_INVALID_VALUE;
  uint64_t byte_size = 0;
  uint32_t slot_count = 0;
  uint32_t trusted = 0;
  uint64_t hashes[LUPINE_PRIVATE_EXPORT_MAX_SLOTS] = {};

  if (rpc_read(conn, uuid.bytes, sizeof(uuid.bytes)) < 0) {
    return -1;
  }

  request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  const void *export_table = nullptr;
  cuInit(0);
  result = cuGetExportTable(&export_table, &uuid);
  if (result == CUDA_SUCCESS && export_table != nullptr) {
    const auto *slots = static_cast<const void *const *>(export_table);
    byte_size = reinterpret_cast<uintptr_t>(slots[0]);
    if (byte_size >= sizeof(void *) && byte_size % sizeof(void *) == 0 &&
        byte_size / sizeof(void *) <= LUPINE_PRIVATE_EXPORT_MAX_SLOTS) {
      trusted = 1;
      slot_count = static_cast<uint32_t>(byte_size / sizeof(void *));
      for (uint32_t i = 1; i < slot_count; ++i) {
        hashes[i] = lupine_export_slot_hash(slots[i]);
      }
    }
  }

  LUPINE_TRACE_LOG("LUPINE server cuGetExportTable metadata result="
                   << result << " bytes=" << byte_size
                   << " slots=" << slot_count << " trusted=" << trusted);

  size_t hash_bytes = static_cast<size_t>(slot_count) * sizeof(uint64_t);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write(conn, &byte_size, sizeof(byte_size)) < 0 ||
                 rpc_write(conn, &slot_count, sizeof(slot_count)) < 0 ||
                 rpc_write(conn, &trusted, sizeof(trusted)) < 0 ||
                 rpc_write(conn, hashes, hash_bytes) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

static void lupine_private_module_node_callback(void *opaque, void *node,
                                                uint64_t owner) {
  auto *capture = static_cast<lupine_private_module_node_capture *>(opaque);
  if (capture->node != nullptr) {
    return;
  }
  capture->node = node;
  capture->owner = owner;
  capture->count = 1;
}

int handle_cuPrivateGetModuleNode(conn_t *conn) {
  static constexpr unsigned char PRIVATE_MODULE_ITERATOR_UUID[16] = {
      0x6e, 0x16, 0x3f, 0xbe, 0xb9, 0x58, 0x44, 0x4d,
      0x83, 0x5c, 0xe1, 0x82, 0xaf, 0xf1, 0x99, 0x1e};

  CUcontext context = nullptr;
  CUmodule module = nullptr;
  int request_id;
  CUfunction node = nullptr;
  uint64_t owner = 0;
  CUresult result = CUDA_ERROR_INVALID_VALUE;

  if (rpc_read(conn, &context, sizeof(context)) < 0 ||
      rpc_read(conn, &module, sizeof(module)) < 0) {
    return -1;
  }
  request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUuuid uuid = {};
  memcpy(uuid.bytes, PRIVATE_MODULE_ITERATOR_UUID, sizeof(uuid.bytes));
  const void *export_table = nullptr;
  result = cuGetExportTable(&export_table, &uuid);
  if (result == CUDA_SUCCESS && export_table != nullptr) {
    const auto *slots = static_cast<const void *const *>(export_table);
    size_t byte_size = reinterpret_cast<uintptr_t>(slots[0]);
    if (byte_size <= 7 * sizeof(void *) || slots[7] == nullptr) {
      result = CUDA_ERROR_NOT_FOUND;
    } else {
      using private_module_iterator = uint64_t (*)(
          uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
      auto iterator = reinterpret_cast<private_module_iterator>(
          const_cast<void *>(slots[7]));
      lupine_private_module_node_capture capture;
      CUcontext previous = nullptr;
      cuCtxGetCurrent(&previous);
      if (context != nullptr) {
        cuCtxSetCurrent(context);
      }
      uint64_t count = iterator(
          reinterpret_cast<uint64_t>(context),
          reinterpret_cast<uint64_t>(module),
          reinterpret_cast<uint64_t>(&lupine_private_module_node_callback),
          reinterpret_cast<uint64_t>(&capture),
          reinterpret_cast<uint64_t>(module), 0);
      if (previous != context) {
        cuCtxSetCurrent(previous);
      }
      if (capture.node != nullptr) {
        node = reinterpret_cast<CUfunction>(capture.node);
        owner = capture.owner;
        result = CUDA_SUCCESS;
      } else {
        result = count == 0 ? CUDA_ERROR_NOT_FOUND : CUDA_ERROR_UNKNOWN;
      }
      LUPINE_TRACE_LOG("LUPINE server private module node module="
                       << module << " context=" << context << " count=" << count
                       << " node=" << node
                       << " owner=" << reinterpret_cast<void *>(owner)
                       << " result=" << static_cast<int>(result));
    }
  }

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &node, sizeof(node)) < 0 ||
                 rpc_write(conn, &owner, sizeof(owner)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

struct lupine_server_graph_deps {
  lupine_inline_buf<CUgraphNode, 16> buf;
  size_t count = 0;

  int read(conn_t *conn) {
    if (rpc_read(conn, &count, sizeof(count)) < 0) {
      return -1;
    }
    CUgraphNode *nodes = buf.alloc(count);
    if (count != 0 && rpc_read(conn, nodes, count * sizeof(CUgraphNode)) < 0) {
      return -1;
    }
    lupine_graph_push_dependencies(nodes, count);
    return 0;
  }

  const CUgraphNode *data() const { return count != 0 ? buf.ptr : nullptr; }
  size_t size() const { return count; }
};

static void *lupine_alloc_process_host_buffer(size_t bytes) {
  void *ptr = nullptr;
  if (bytes == 0) {
    return nullptr;
  }
  if (cuMemAllocHost(&ptr, bytes) != CUDA_SUCCESS) {
    return malloc(bytes);
  }
  return ptr;
}

#if CUDA_VERSION >= 12040
using lupine_attribute_records =
    std::array<lupine_attribute_record, CU_FUNC_ATTRIBUTE_MAX>;
struct lupine_param_record {
  size_t offset = 0;
  size_t size = 0;
};
static_assert(sizeof(lupine_param_record) == 16);
struct lupine_kernel_record {
  const char *name = nullptr;
  uint32_t name_length = 0;
  CUkernel kernel = nullptr;
  CUfunction function = nullptr;
  uint32_t param_count = 0;
  uint32_t function_attribute_count = 0;
  uint32_t kernel_attribute_count = 0;
  std::vector<lupine_param_record> params;
  lupine_attribute_records function_attributes;
  lupine_attribute_records kernel_attributes;
};

static constexpr uint32_t LUPINE_PARAM_COUNT_UNKNOWN = UINT32_MAX;

template <typename Query>
static void lupine_collect_params(lupine_kernel_record &record, Query query) {
  lupine_internal_cuda_query probe;
  for (lupine_param_record param;; ++record.param_count) {
    CUresult result = query(record.param_count, &param.offset, &param.size);
    if (result == CUDA_SUCCESS) {
      record.params.push_back(param);
      continue;
    }
    if (result != CUDA_ERROR_INVALID_VALUE) {
      record.params.clear();
      record.param_count = LUPINE_PARAM_COUNT_UNKNOWN;
    }
    return;
  }
}

template <typename Query>
static void lupine_collect_attributes(lupine_attribute_records &attributes,
                                      uint32_t attribute_count, Query query) {
  lupine_internal_cuda_query probe;
  for (uint32_t i = 0; i < attribute_count; ++i) {
    attributes[i].attribute = static_cast<int>(i);
    attributes[i].result =
        query(&attributes[i].value, static_cast<CUfunction_attribute>(i));
  }
}

static int lupine_write_kernel_record(conn_t *conn,
                                      const lupine_kernel_record &record,
                                      bool is_library) {
  return rpc_write(conn, &record.name_length, sizeof(record.name_length)) < 0 ||
                 rpc_write(conn, record.name, record.name_length) < 0 ||
                 (is_library &&
                  rpc_write(conn, &record.kernel, sizeof(record.kernel)) < 0) ||
                 rpc_write(conn, &record.function, sizeof(record.function)) <
                     0 ||
                 rpc_write(conn, &record.param_count,
                           sizeof(record.param_count)) < 0 ||
                 rpc_write(conn, record.params.data(),
                           record.params.size() * sizeof(lupine_param_record)) <
                     0 ||
                 lupine_write_attribute_records(
                     conn, record.function_attributes.data(),
                     record.function_attribute_count) < 0 ||
                 (is_library && lupine_write_attribute_records(
                                    conn, record.kernel_attributes.data(),
                                    record.kernel_attribute_count) < 0)
             ? -1
             : 0;
}
#endif

struct lupine_module_snapshot {
  uint32_t count = 0;
#if CUDA_VERSION >= 12040
  std::vector<lupine_kernel_record> records;
#endif
};

// A module is immutable once loaded, so its function set, each function's
// parameter layout, and its attributes cannot change before the module
// unloads. Driver versions without the enumeration entry points report no
// functions at all and the client falls back to asking per name.
//
// cuFuncLoad reproduces the side effect the client's cuModuleGetFunction would
// have had: under the default lazy module loading a function's code is not
// resident until it is looked up by name, and an unloaded function answers
// CUDA_ERROR_FUNCTION_NOT_LOADED to every attribute query. A function that
// will not load is left out of the snapshot entirely rather than reported with
// answers that came from an unloaded function.
//
// Like a library's, this runs before the response takes the RPC write lock.
static lupine_module_snapshot lupine_collect_module(CUmodule module) {
  lupine_internal_cuda_query probe;
  lupine_module_snapshot snapshot;
#if CUDA_VERSION >= 12040
  unsigned int function_count = 0;
  if (module == nullptr ||
      cuModuleGetFunctionCount(&function_count, module) != CUDA_SUCCESS ||
      function_count == 0) {
    return snapshot;
  }
  lupine_inline_buf<CUfunction, 64> fn_buf;
  CUfunction *functions = fn_buf.alloc(function_count);
  if (cuModuleEnumerateFunctions(functions, function_count, module) !=
      CUDA_SUCCESS) {
    return snapshot;
  }
  for (unsigned int i = 0; i < function_count; ++i) {
    CUfunction function = functions[i];
    const char *name = nullptr;
    if (function == nullptr || cuFuncGetName(&name, function) != CUDA_SUCCESS ||
        name == nullptr || cuFuncLoad(function) != CUDA_SUCCESS) {
      continue;
    }
    auto &record = snapshot.records.emplace_back();
    record.name = name;
    record.name_length = static_cast<uint32_t>(std::strlen(name) + 1);
    record.function = function;
    record.function_attribute_count = CU_FUNC_ATTRIBUTE_MAX;
    lupine_collect_params(
        record, [function](size_t index, size_t *offset, size_t *size) {
          return cuFuncGetParamInfo(function, index, offset, size);
        });
    lupine_collect_attributes(
        record.function_attributes, record.function_attribute_count,
        [function](int *value, CUfunction_attribute attribute) {
          return cuFuncGetAttribute(value, attribute, function);
        });
  }
  snapshot.count = static_cast<uint32_t>(snapshot.records.size());
#endif
  return snapshot;
}

// Queue fields from stable typed storage. Names remain owned by the loaded
// module, and the snapshot stays alive until the response is submitted.
static int lupine_write_module(conn_t *conn,
                               const lupine_module_snapshot &snapshot) {
  if (rpc_write(conn, &snapshot.count, sizeof(snapshot.count)) < 0) {
    return -1;
  }
#if CUDA_VERSION >= 12040
  for (const auto &record : snapshot.records) {
    if (lupine_write_kernel_record(conn, record, false) < 0) {
      return -1;
    }
  }
#endif
  return 0;
}

static int lupine_handle_module_load(conn_t *conn, bool has_kind,
                                     bool has_jit) {
  uint32_t kind = LUPINE_MODULE_IMAGE_FATBIN_RAW;
  size_t image_size = 0;
  lupine_jit_state jit;
  CUmodule module = nullptr;

  if ((has_kind && rpc_read(conn, &kind, sizeof(kind)) < 0) ||
      rpc_read(conn, &image_size, sizeof(image_size)) < 0) {
    return -1;
  }

  std::unique_ptr<unsigned char[]> image(
      new unsigned char[has_kind ? image_size : image_size + 1]);
  if (rpc_read(conn, image.get(), image_size) < 0 ||
      (has_jit && lupine_read_jit_options(conn, &jit) < 0)) {
    return -1;
  }
  if (!has_kind) {
    image[image_size] = 0;
  }

  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUresult result = lupine_in_va_arena(conn, [&] {
    if (has_jit) {
      // The client always unwraps fat binary containers, and
      // cuModuleLoadDataEx takes a cubin, fatbin, or PTX image, so the kind
      // tag makes no difference here.
      return cuModuleLoadDataEx(&module, image.get(), jit.num_options,
                                jit.options, jit.option_values);
    }
    if (kind == LUPINE_MODULE_IMAGE_FATBINC_V1 ||
        kind == LUPINE_MODULE_IMAGE_FATBINC_V2) {
      return cuModuleLoadFatBinary(&module, image.get());
    }
    if (kind == LUPINE_MODULE_IMAGE_FATBIN_RAW) {
      return cuModuleLoadData(&module, image.get());
    }
    return CUDA_ERROR_NOT_SUPPORTED;
  });
  if (result == CUDA_SUCCESS) {
    lupine_note_device_stdout_image(image.get(), image_size);
  }
  auto snapshot =
      lupine_collect_module(result == CUDA_SUCCESS ? module : nullptr);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 (has_jit && lupine_write_jit_outputs(conn, &jit) < 0) ||
                 rpc_write(conn, &module, sizeof(module)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 lupine_write_module(conn, snapshot) < 0
             ? -1
             : rpc_write_end(conn);
}

int handle_cuModuleLoad(conn_t *conn) {
  return lupine_handle_module_load(conn, false, false);
}

int handle_cuModuleLoadData(conn_t *conn) {
  return lupine_handle_module_load(conn, true, false);
}

int handle_cuModuleLoadDataEx(conn_t *conn) {
  return lupine_handle_module_load(conn, true, true);
}

int handle_lupineFunctionParamLayoutSnapshot(conn_t *conn) {
  CUfunction function = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &function, sizeof(function)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  struct wire_rec {
    unsigned char bytes[2 * sizeof(size_t) + sizeof(CUresult)];
  };
  lupine_inline_vec<wire_rec, 65> records;
  {
    lupine_internal_cuda_query probe;
    for (uint32_t i = 0;; ++i) {
      size_t offset = 0, size = 0;
      CUresult param_result = cuFuncGetParamInfo(function, i, &offset, &size);
      wire_rec rec;
      std::memcpy(rec.bytes, &offset, sizeof(offset));
      std::memcpy(rec.bytes + sizeof(offset), &size, sizeof(size));
      std::memcpy(rec.bytes + 2 * sizeof(size_t), &param_result,
                  sizeof(param_result));
      records.push(rec);
      if (param_result != CUDA_SUCCESS) {
        break;
      }
    }
  }

  size_t rec_bytes = records.count * sizeof(wire_rec);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 (rec_bytes > 0 &&
                  rpc_write(conn, records.data(), rec_bytes) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_lupineFunctionAttributeSnapshot(conn_t *conn) {
  CUfunction function = nullptr;
  if (rpc_read(conn, &function, sizeof(function)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  std::array<lupine_attribute_record,
             static_cast<size_t>(CU_FUNC_ATTRIBUTE_MAX) + 1>
      records;
  uint32_t count = static_cast<uint32_t>(records.size());
  {
    lupine_internal_cuda_query probe;
    for (int attribute = LUPINE_FUNC_ATTRIBUTE_DEVICE;
         attribute < CU_FUNC_ATTRIBUTE_MAX; ++attribute) {
      auto &entry = records[static_cast<size_t>(attribute -
                                                LUPINE_FUNC_ATTRIBUTE_DEVICE)];
      entry.attribute = attribute;
      entry.value = 0;
      entry.result =
          attribute == LUPINE_FUNC_ATTRIBUTE_DEVICE
              ? cuCtxGetDevice(&entry.value)
              : cuFuncGetAttribute(&entry.value,
                                   static_cast<CUfunction_attribute>(attribute),
                                   function);
    }
  }

  if (rpc_write_start_response(conn, request_id) < 0 ||
      lupine_write_attribute_records(conn, records.data(), count) < 0) {
    return -1;
  }
  return rpc_write_end(conn);
}

struct lupine_library_snapshot {
  CUresult result = CUDA_ERROR_NOT_SUPPORTED;
  CUdevice device = -1;
  CUmodule module = nullptr;
  uint32_t count = 0;
#if CUDA_VERSION >= 12040
  std::vector<lupine_kernel_record> records;
#endif
};

// Resolving a kernel to a function can synchronize CUDA work, including a
// pinned HtoD callback that needs the RPC write lock to fetch client bytes.
// Finish every CUDA query before starting the response and taking that lock.
static lupine_library_snapshot lupine_collect_library(CUlibrary library) {
  lupine_internal_cuda_query probe;
  lupine_library_snapshot snapshot;
#if CUDA_VERSION >= 12040
  CUdevice current_device = -1;
  if (cuCtxGetDevice(&current_device) == CUDA_SUCCESS) {
    snapshot.device = current_device;
    if (cuLibraryGetModule(&snapshot.module, library) != CUDA_SUCCESS) {
      snapshot.module = nullptr;
    }
  }
  unsigned int kernel_count = 0;
  snapshot.result = cuLibraryGetKernelCount(&kernel_count, library);
  lupine_inline_buf<CUkernel, 64> kern_buf;
  CUkernel *kernels = nullptr;
  if (snapshot.result == CUDA_SUCCESS && kernel_count != 0) {
    kernels = kern_buf.alloc(kernel_count);
    snapshot.result = cuLibraryEnumerateKernels(kernels, kernel_count, library);
  }
  if (snapshot.result != CUDA_SUCCESS) {
    return snapshot;
  }
  snapshot.records.reserve(kernel_count);
  for (unsigned int i = 0; i < kernel_count; ++i) {
    CUkernel kernel = kernels[i];
    const char *name = nullptr;
    if (kernel == nullptr || cuKernelGetName(&name, kernel) != CUDA_SUCCESS ||
        name == nullptr) {
      continue;
    }
    auto &record = snapshot.records.emplace_back();
    record.name = name;
    record.name_length = static_cast<uint32_t>(std::strlen(name) + 1);
    record.kernel = kernel;
    if (cuKernelGetFunction(&record.function, kernel) != CUDA_SUCCESS) {
      record.function = nullptr;
    }
    lupine_collect_params(
        record, [kernel](size_t index, size_t *offset, size_t *size) {
          return cuKernelGetParamInfo(kernel, index, offset, size);
        });
    record.function_attribute_count =
        record.function != nullptr ? CU_FUNC_ATTRIBUTE_MAX : 0;
    record.kernel_attribute_count =
        snapshot.device >= 0 ? CU_FUNC_ATTRIBUTE_MAX : 0;
    lupine_collect_attributes(
        record.function_attributes, record.function_attribute_count,
        [&](int *value, CUfunction_attribute attribute) {
          return cuFuncGetAttribute(value, attribute, record.function);
        });
    lupine_collect_attributes(record.kernel_attributes,
                              record.kernel_attribute_count,
                              [&](int *value, CUfunction_attribute attribute) {
                                return cuKernelGetAttribute(
                                    value, attribute, kernel, snapshot.device);
                              });
  }
  snapshot.count = static_cast<uint32_t>(snapshot.records.size());
#endif
  return snapshot;
}

// Queue fields from stable typed storage. Names remain owned by the loaded
// library, and the snapshot stays alive until the response is submitted.
static int lupine_write_library(conn_t *conn,
                                const lupine_library_snapshot &snapshot) {
  if (rpc_write(conn, &snapshot.result, sizeof(snapshot.result)) < 0 ||
      rpc_write(conn, &snapshot.device, sizeof(snapshot.device)) < 0 ||
      rpc_write(conn, &snapshot.module, sizeof(snapshot.module)) < 0 ||
      rpc_write(conn, &snapshot.count, sizeof(snapshot.count)) < 0) {
    return -1;
  }
#if CUDA_VERSION >= 12040
  for (const auto &record : snapshot.records) {
    if (lupine_write_kernel_record(conn, record, true) < 0) {
      return -1;
    }
  }
#endif
  return 0;
}

struct lupine_library_options {
  unsigned int count = 0;
  bool has_values = false;
  lupine_inline_buf<CUlibraryOption, 16> opt_buf;
  lupine_inline_buf<void *, 16> val_buf;

  CUlibraryOption *options() { return opt_buf.ptr; }
  void **values() { return val_buf.ptr; }
};

static CUresult lupine_load_library(conn_t *conn, CUlibrary *library,
                                    uint32_t kind, const unsigned char *image,
                                    size_t image_size,
                                    const lupine_jit_state &jit,
                                    lupine_library_options &options) {
  lupine_fatbin_wrapper wrapper = {
      LUPINE_FATBINC_MAGIC,
      kind == LUPINE_MODULE_IMAGE_FATBINC_V2 ? 2U : 1U,
      image,
      nullptr,
  };
  const void *code = kind == LUPINE_MODULE_IMAGE_FATBIN_RAW
                         ? static_cast<const void *>(image)
                         : &wrapper;
  if (kind != LUPINE_MODULE_IMAGE_FATBINC_V1 &&
      kind != LUPINE_MODULE_IMAGE_FATBINC_V2 &&
      kind != LUPINE_MODULE_IMAGE_FATBIN_RAW) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  CUresult result = lupine_in_va_arena(conn, [&] {
    return cuLibraryLoadData(library, code, jit.options, jit.option_values,
                             jit.num_options, options.options(),
                             options.has_values ? options.values() : nullptr,
                             options.count);
  });
  if (result == CUDA_SUCCESS) {
    lupine_note_device_stdout_image(image, image_size);
  }
  return result;
}

static int lupine_read_library_options(conn_t *conn,
                                       lupine_library_options *opts) {
  unsigned int num_options = 0;
  if (rpc_read(conn, &num_options, sizeof(num_options)) < 0) {
    return -1;
  }
  opts->count = num_options;
  opts->has_values = false;
  if (num_options == 0) {
    return 0;
  }
  CUlibraryOption *options = opts->opt_buf.alloc(num_options);
  void **values = opts->val_buf.alloc(num_options);
  if (rpc_read(conn, options, num_options * sizeof(CUlibraryOption)) < 0 ||
      rpc_read(conn, values, num_options * sizeof(void *)) < 0) {
    return -1;
  }
  for (unsigned int i = 0; i < num_options; ++i) {
    opts->has_values |= reinterpret_cast<uintptr_t>(values[i]) !=
                        ~static_cast<uintptr_t>(options[i]);
  }
  if (opts->has_values) {
    // The client-side image is not the buffer passed to CUDA on this process.
    // Clear the preservation hint so the driver retains its own copy rather
    // than requiring a global library-to-image lifetime table.
    for (unsigned int i = 0; i < num_options; ++i) {
      if (options[i] == CU_LIBRARY_BINARY_IS_PRESERVED) {
        values[i] = nullptr;
      }
    }
  }
  return 0;
}

int handle_cuLibraryLoadData(conn_t *conn) {
  uint32_t kind = 0;
  size_t image_size = 0;
  int request_id;
  CUlibrary library = nullptr;
  lupine_jit_state jit_state;

  if (rpc_read(conn, &kind, sizeof(kind)) < 0 ||
      rpc_read(conn, &image_size, sizeof(image_size)) < 0) {
    return -1;
  }

  std::unique_ptr<unsigned char[]> image(new unsigned char[image_size]);
  lupine_library_options library_options;
  if (rpc_read(conn, image.get(), image_size) < 0 ||
      lupine_read_jit_options(conn, &jit_state) < 0 ||
      lupine_read_library_options(conn, &library_options) < 0) {
    return -1;
  }

  request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUresult result = lupine_load_library(conn, &library, kind, image.get(),
                                        image_size, jit_state, library_options);
  lupine_library_snapshot snapshot;
  if (result == CUDA_SUCCESS) {
    snapshot = lupine_collect_library(library);
  }
  if (rpc_write_start_response(conn, request_id) < 0 ||
      rpc_write(conn, &library, sizeof(library)) < 0 ||
      lupine_write_jit_outputs(conn, &jit_state) < 0 ||
      rpc_write(conn, &result, sizeof(result)) < 0 ||
      (result == CUDA_SUCCESS && lupine_write_library(conn, snapshot) < 0) ||
      rpc_write_end(conn) < 0) {
    return -1;
  }
  return 0;
}

// Each entry answers like a cuLibraryLoadData response without JIT outputs.
int handle_lupineLibraryLoadBatch(conn_t *conn) {
  struct entry {
    CUlibrary library = nullptr;
    CUresult result = CUDA_ERROR_INVALID_CONTEXT;
    lupine_library_snapshot snapshot;
  };
  CUcontext context = nullptr;
  uint32_t count = 0;
  if (rpc_read(conn, &context, sizeof(context)) < 0 ||
      rpc_read(conn, &count, sizeof(count)) < 0) {
    return -1;
  }
  // Every image loads as soon as it is read, before rpc_read_end: this lane
  // belongs to the client's helper thread and nothing else waits on it.
  std::vector<entry> entries(count);
  std::unique_ptr<unsigned char[]> image;
  size_t image_capacity = 0;
  lupine_library_options options;
  lupine_jit_state jit;
  bool pushed = cuCtxPushCurrent(context) == CUDA_SUCCESS;
  auto pop_ctx = [&] {
    if (pushed) {
      CUcontext popped = nullptr;
      cuCtxPopCurrent(&popped);
    }
  };
  for (entry &e : entries) {
    uint32_t kind = 0;
    size_t image_size = 0;
    if (rpc_read(conn, &kind, sizeof(kind)) < 0 ||
        rpc_read(conn, &image_size, sizeof(image_size)) < 0) {
      pop_ctx();
      return -1;
    }
    if (image_size > image_capacity) {
      image.reset(new unsigned char[image_size]);
      image_capacity = image_size;
    }
    if (rpc_read(conn, image.get(), image_size) < 0 ||
        lupine_read_library_options(conn, &options) < 0) {
      pop_ctx();
      return -1;
    }
    if (pushed) {
      e.result = lupine_load_library(conn, &e.library, kind, image.get(),
                                     image_size, jit, options);
    }
    if (e.result == CUDA_SUCCESS) {
      e.snapshot = lupine_collect_library(e.library);
    }
  }
  pop_ctx();
  int request_id = rpc_read_end(conn);
  if (request_id < 0 || rpc_write_start_response(conn, request_id) < 0) {
    return -1;
  }
  for (entry &e : entries) {
    if (rpc_write(conn, &e.library, sizeof(e.library)) < 0 ||
        rpc_write(conn, &e.result, sizeof(e.result)) < 0 ||
        (e.result == CUDA_SUCCESS &&
         lupine_write_library(conn, e.snapshot) < 0)) {
      return -1;
    }
  }
  return rpc_write_end(conn);
}

// POSIX-fd shareable handles cannot cross the wire as raw fd numbers. Export
// parks the real fd with the parent-process broker under a random token and
// returns the token; import redeems a token for the real fd (see ipc.h).

template <typename Handle, typename ExportFn>
static int lupine_handle_shareable_export(conn_t *conn, uint32_t kind,
                                          ExportFn export_fn) {
  Handle handle{};
  CUmemAllocationHandleType handleType;
  unsigned long long flags = 0;
  lupine_ipc_token token = {};
  CUresult result = CUDA_ERROR_NOT_SUPPORTED;
  int request_id = -1;

  if (rpc_read(conn, &handle, sizeof(handle)) < 0 ||
      rpc_read(conn, &handleType, sizeof(handleType)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR &&
      lupine_ipc_make_token(&token) == 0) {
    int shareable_fd = -1;
    result = export_fn(&shareable_fd, handle, handleType, flags);
    if (result == CUDA_SUCCESS) {
      if (lupine_ipc_broker_register_fd(kind, &token, shareable_fd) < 0) {
        result = CUDA_ERROR_UNKNOWN;
      }
      lupine_ipc_close_fd(shareable_fd);
    }
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &token, sizeof(token)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

template <typename Handle, bool HasFlags, typename ImportFn>
static int lupine_handle_shareable_import(conn_t *conn, uint32_t kind,
                                          ImportFn import_fn) {
  lupine_ipc_token token = {};
  CUmemAllocationHandleType handleType;
  unsigned long long flags = 0;
  Handle handle{};
  CUresult result = CUDA_ERROR_INVALID_VALUE;
  int request_id = -1;

  if (rpc_read(conn, &token, sizeof(token)) < 0 ||
      rpc_read(conn, &handleType, sizeof(handleType)) < 0 ||
      (HasFlags && rpc_read(conn, &flags, sizeof(flags)) < 0) ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  if (handleType == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
    int import_fd = lupine_ipc_broker_get_fd(kind, &token);
    if (import_fd >= 0) {
      void *os_handle =
          reinterpret_cast<void *>(static_cast<uintptr_t>(import_fd));
      result = import_fn(&handle, os_handle, handleType, flags);
      lupine_ipc_close_fd(import_fd);
    }
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &handle, sizeof(handle)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuMemExportToShareableHandle(conn_t *conn) {
  return lupine_handle_shareable_export<CUmemGenericAllocationHandle>(
      conn, LUPINE_IPC_FD_KIND_VMM_ALLOCATION, cuMemExportToShareableHandle);
}

int handle_cuMemImportFromShareableHandle(conn_t *conn) {
  return lupine_handle_shareable_import<CUmemGenericAllocationHandle, false>(
      conn, LUPINE_IPC_FD_KIND_VMM_ALLOCATION,
      [](CUmemGenericAllocationHandle *h, void *os,
         CUmemAllocationHandleType type, unsigned long long) {
        return cuMemImportFromShareableHandle(h, os, type);
      });
}

int handle_cuMemPoolExportToShareableHandle(conn_t *conn) {
  return lupine_handle_shareable_export<CUmemoryPool>(
      conn, LUPINE_IPC_FD_KIND_MEMORY_POOL, cuMemPoolExportToShareableHandle);
}

int handle_cuMemPoolImportFromShareableHandle(conn_t *conn) {
  return lupine_handle_shareable_import<CUmemoryPool, true>(
      conn, LUPINE_IPC_FD_KIND_MEMORY_POOL, cuMemPoolImportFromShareableHandle);
}

int handle_cuPointerGetAttributes(conn_t *conn) {
  unsigned int num_attributes = 0;
  CUdeviceptr ptr = 0;
  int request_id = -1;
  CUresult result = CUDA_SUCCESS;

  if (rpc_read(conn, &num_attributes, sizeof(num_attributes)) < 0) {
    return -1;
  }
  lupine_inline_buf<CUpointer_attribute, 16> attr_buf;
  CUpointer_attribute *attributes = attr_buf.alloc(num_attributes);
  if ((num_attributes != 0 &&
       rpc_read(conn, attributes,
                num_attributes * sizeof(CUpointer_attribute)) < 0) ||
      rpc_read(conn, &ptr, sizeof(ptr)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  size_t total_size = 0;
  for (unsigned int i = 0; i < num_attributes; ++i) {
    size_t value_size = 0;
    if (!lupine_pointer_attribute_size(attributes[i], &value_size)) {
      result = CUDA_ERROR_INVALID_VALUE;
      break;
    }
    total_size += value_size;
  }

  lupine_inline_buf<unsigned char, 256, alignof(std::max_align_t)> val_buf;
  lupine_inline_buf<void *, 16> data_buf;
  unsigned char *values = nullptr;
  if (result == CUDA_SUCCESS) {
    values = val_buf.alloc(total_size);
    std::memset(values, 0, total_size);
    void **data = data_buf.alloc(num_attributes);
    size_t offset = 0;
    for (unsigned int i = 0; i < num_attributes; ++i) {
      size_t value_size = 0;
      lupine_pointer_attribute_size(attributes[i], &value_size);
      data[i] = values + offset;
      offset += value_size;
    }
    result = cuPointerGetAttributes(num_attributes, attributes, data, ptr);
  }

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 (result == CUDA_SUCCESS && total_size > 0 &&
                  rpc_write(conn, values, total_size) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuLinkCreate_v2(conn_t *conn) {
  auto link_state = std::make_unique<lupine_link_state>();
  CUlinkState client_state = nullptr;
  int request_id = -1;
  if (lupine_read_jit_options(conn, &link_state->jit) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result =
      cuLinkCreate_v2(link_state->jit.num_options, link_state->jit.options,
                      link_state->jit.option_values, &link_state->cuda_state);
  if (result == CUDA_SUCCESS) {
    client_state = reinterpret_cast<CUlinkState>(link_state.release());
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &client_state, sizeof(client_state)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// The client sends cuLinkAddFile_v2 as the file's bytes, named by its path.
int handle_cuLinkAddData_v2(conn_t *conn) {
  CUlinkState state = nullptr;
  CUjitInputType type = CU_JIT_INPUT_PTX;
  size_t size = 0;
  size_t name_size = 0;
  if (rpc_read(conn, &state, sizeof(state)) < 0 ||
      rpc_read(conn, &type, sizeof(type)) < 0 ||
      rpc_read(conn, &size, sizeof(size)) < 0) {
    return -1;
  }
  std::unique_ptr<unsigned char[]> data(new unsigned char[size + 1]);
  if (rpc_read(conn, data.get(), size) < 0 ||
      rpc_read(conn, &name_size, sizeof(name_size)) < 0) {
    return -1;
  }
  data[size] = 0;
  lupine_inline_buf<char, 512> name_buf;
  char *name = name_size == 0 ? nullptr : name_buf.alloc(name_size);
  lupine_jit_state jit_state;
  int request_id = -1;
  if (rpc_read(conn, name, name_size) < 0 ||
      lupine_read_jit_options(conn, &jit_state) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto *link_state = reinterpret_cast<lupine_link_state *>(state);
  CUresult result =
      link_state == nullptr
          ? CUDA_ERROR_INVALID_HANDLE
          : cuLinkAddData_v2(link_state->cuda_state, type,
                             size == 0 ? nullptr : data.get(), size, name,
                             jit_state.num_options, jit_state.options,
                             jit_state.option_values);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 lupine_write_jit_outputs(conn, &jit_state) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuLinkComplete(conn_t *conn) {
  CUlinkState state = nullptr;
  void *cubin = nullptr;
  size_t size = 0;
  CUresult result = CUDA_ERROR_INVALID_VALUE;
  int request_id = -1;
  if (rpc_read(conn, &state, sizeof(state)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto *link_state = reinterpret_cast<lupine_link_state *>(state);
  lupine_jit_state empty_jit_outputs;
  lupine_jit_state *jit_outputs = &empty_jit_outputs;
  // Held until the response is flushed: the cubin buffer belongs to the
  // driver's link state, and a concurrent cuLinkDestroy would free it while
  // the queued cursor still points at it.
  std::unique_lock<std::mutex> lock;
  if (link_state != nullptr) {
    lock = std::unique_lock<std::mutex>(link_state->mutex);
    result = cuLinkComplete(link_state->cuda_state, &cubin, &size);
    jit_outputs = &link_state->jit;
  }
  size_t returned_size = result == CUDA_SUCCESS ? size : 0;
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &returned_size, sizeof(returned_size)) < 0 ||
                 rpc_write(conn, cubin, returned_size) < 0 ||
                 lupine_write_jit_outputs(conn, jit_outputs) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuLinkDestroy(conn_t *conn) {
  CUlinkState state = nullptr;
  CUresult result = CUDA_ERROR_INVALID_VALUE;
  int request_id = -1;
  if (rpc_read(conn, &state, sizeof(state)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  auto *link_state = reinterpret_cast<lupine_link_state *>(state);
  if (link_state != nullptr) {
    // Wait for any cuLinkComplete on another lane to finish flushing the
    // driver-owned cubin buffer before cuLinkDestroy frees it.
    std::lock_guard<std::mutex> lock(link_state->mutex);
    result = cuLinkDestroy(link_state->cuda_state);
    if (result == CUDA_SUCCESS) {
      link_state->jit.clear();
    }
  }
  // Retain the opaque handle wrapper until process exit so stale client
  // handles never dereference freed memory.
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// The library stays loaded: the client mirrors libraries onto other routes and
// caches the CUkernel handles this one owns, but it only ever sends the unload
// to the route that loaded it, so freeing here would dangle those handles.
int handle_cuLibraryUnload(conn_t *conn) {
  CUlibrary library = nullptr;

  if (rpc_read(conn, &library, sizeof(library)) < 0) {
    return -1;
  }
  if (rpc_read_end(conn) < 0) {
    return -1;
  }
  return 0;
}

struct lupine_server_launch_params {
  lupine_inline_buf<void *, 64> param_buf;
  lupine_inline_buf<unsigned char, 4096, alignof(std::max_align_t)> storage_buf;
  uint32_t count = 0;

  int read(conn_t *conn) {
    if (rpc_read(conn, &count, sizeof(count)) < 0) {
      return -1;
    }
    lupine_inline_buf<size_t, 64> size_buf;
    size_t *sizes = size_buf.alloc(count);
    void **params = param_buf.alloc(count);
    if (!sizes || !params ||
        rpc_read(conn, sizes, count * sizeof(*sizes)) != 0) {
      return -1;
    }
    size_t storage_size = 0;
    for (size_t i = 0; i < count; ++i) {
      storage_size += sizes[i];
    }
    unsigned char *storage = storage_buf.alloc(storage_size);
    if (!storage || rpc_read(conn, storage, storage_size) != 0) {
      return -1;
    }
    for (size_t i = 0; i < count; ++i) {
      params[i] = storage;
      storage += sizes[i];
    }
    return 0;
  }

  template <typename KernelNodeParams>
  int read_node(conn_t *conn, KernelNodeParams *node_params) {
    if (read(conn) < 0) {
      return -1;
    }
    node_params->kernelParams = data();
    node_params->extra = nullptr;
    return 0;
  }

  void **data() const { return count != 0 ? param_buf.ptr : nullptr; }
};

static int handle_cuLaunchKernelCommon(conn_t *conn, bool cooperative) {
  CUfunction f = nullptr;
  unsigned int gridDimX = 0, gridDimY = 0, gridDimZ = 0;
  unsigned int blockDimX = 0, blockDimY = 0, blockDimZ = 0;
  unsigned int sharedMemBytes = 0;
  CUstream hStream = nullptr;
  lupine_server_launch_params launch_params;

  if (rpc_read(conn, &f, sizeof(f)) < 0 ||
      rpc_read(conn, &gridDimX, sizeof(gridDimX)) < 0 ||
      rpc_read(conn, &gridDimY, sizeof(gridDimY)) < 0 ||
      rpc_read(conn, &gridDimZ, sizeof(gridDimZ)) < 0 ||
      rpc_read(conn, &blockDimX, sizeof(blockDimX)) < 0 ||
      rpc_read(conn, &blockDimY, sizeof(blockDimY)) < 0 ||
      rpc_read(conn, &blockDimZ, sizeof(blockDimZ)) < 0 ||
      rpc_read(conn, &sharedMemBytes, sizeof(sharedMemBytes)) < 0 ||
      rpc_read(conn, &hStream, sizeof(hStream)) < 0 ||
      launch_params.read(conn) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }

  CUresult result =
      cooperative ? cuLaunchCooperativeKernel(f, gridDimX, gridDimY, gridDimZ,
                                              blockDimX, blockDimY, blockDimZ,
                                              sharedMemBytes, hStream,
                                              launch_params.data())
                  : cuLaunchKernel(f, gridDimX, gridDimY, gridDimZ, blockDimX,
                                   blockDimY, blockDimZ, sharedMemBytes,
                                   hStream, launch_params.data(), nullptr);
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_cuLaunchKernel(conn_t *conn) {
  return handle_cuLaunchKernelCommon(conn, false);
}

int handle_cuLaunchKernelEx(conn_t *conn) {
  CUlaunchConfig config = {};
  CUfunction f = nullptr;
  lupine_server_launch_params launch_params;
  lupine_inline_buf<CUlaunchAttribute, 8> attr_buf;

  if (rpc_read(conn, &config, sizeof(config)) < 0) {
    return -1;
  }
  CUlaunchAttribute *attributes = attr_buf.alloc(config.numAttrs);
  if ((config.numAttrs != 0 &&
       rpc_read(conn, attributes, config.numAttrs * sizeof(*attributes)) < 0) ||
      rpc_read(conn, &f, sizeof(f)) < 0 || launch_params.read(conn) < 0 ||
      rpc_read_end(conn) < 0) {
    return -1;
  }
  config.attrs = config.numAttrs != 0 ? attributes : nullptr;

#if CUDA_VERSION < 11080
  CUresult result = CUDA_ERROR_NOT_SUPPORTED;
#else
  CUresult result = cuLaunchKernelEx(&config, f, launch_params.data(), nullptr);
#endif
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_cuLaunchCooperativeKernel(conn_t *conn) {
  return handle_cuLaunchKernelCommon(conn, true);
}

namespace {

struct lupine_host_callback_data {
  conn_t *conn = nullptr;
  CUhostFn fn = nullptr;
  void *userData = nullptr;
  // Uncaptured launches run once; a captured one is replayed by its graph.
  bool one_shot = false;
};

struct lupine_stream_callback_data {
  conn_t *conn = nullptr;
  CUstreamCallback callback = nullptr;
  void *userData = nullptr;
};

} // namespace

template <typename... Args>
static void lupine_send_side_effect(conn_t *conn, int op, const Args &...args) {
  void *response = nullptr;
  if (rpc_write_start_request(conn, op) >= 0 &&
      ((rpc_write(conn, &args, sizeof(args)) >= 0) && ...) &&
      rpc_wait_for_response(conn) >= 0) {
    rpc_read(conn, &response, sizeof(response));
    rpc_read_end(conn);
  }
}

// A host callback carries the deliveries numbered when it started: the copies
// ordered before it, on any stream, have pushed their bytes by then, and the
// client applies them before running the callback.
static void CUDA_CB lupine_graph_host_callback(void *userData) {
  auto *callback = static_cast<lupine_host_callback_data *>(userData);
  conn_t *conn = callback->conn;
  uint64_t delivered = lupine_dtoh_watermark(conn);
  lupine_send_side_effect(conn, LUPINE_SIDE_EFFECT_HOST_FUNCTION, delivered,
                          callback->fn, callback->userData);
  if (callback->one_shot) {
    delete callback;
  }
}

static void CUDA_CB lupine_stream_callback(CUstream stream, CUresult status,
                                           void *userData) {
  auto *callback = static_cast<lupine_stream_callback_data *>(userData);
  conn_t *conn = callback->conn;
  uint64_t delivered = lupine_dtoh_watermark(conn);
  void *fn = reinterpret_cast<void *>(callback->callback);
  lupine_send_side_effect(conn, LUPINE_SIDE_EFFECT_STREAM_CALLBACK, delivered,
                          stream, status, fn, callback->userData);
  delete callback;
}

#if CUDA_VERSION >= 12090
static void CUDA_CB lupine_logs_callback(void *user_data, CUlogLevel level,
                                         char *message, size_t length) {
  if (lupine_is_internal_cuda_query()) {
    return;
  }
  auto *callback = static_cast<lupine_logs_callback_data *>(user_data);
  conn_t *conn = nullptr;
  CUlogsCallback client_callback = nullptr;
  void *client_user_data = nullptr;
  {
    std::lock_guard<std::mutex> lock(lupine_logs_callback_mutex());
    conn = callback->conn.load(std::memory_order_acquire);
    client_callback = callback->callback;
    client_user_data = callback->user_data;
  }
  if (conn == nullptr || client_callback == nullptr) {
    return;
  }

  void *response = nullptr;
  int32_t origin_stream_id = rpc_current_http2_stream(conn);
  if (rpc_write_start_request(conn, LUPINE_SIDE_EFFECT_LOG_CALLBACK) >= 0 &&
      rpc_write(conn, &level, sizeof(level)) >= 0 &&
      rpc_write(conn, &origin_stream_id, sizeof(origin_stream_id)) >= 0 &&
      rpc_write(conn, &length, sizeof(length)) >= 0 &&
      rpc_write(conn, message, length) >= 0 &&
      rpc_write(conn, &client_callback, sizeof(client_callback)) >= 0 &&
      rpc_write(conn, &client_user_data, sizeof(client_user_data)) >= 0 &&
      rpc_wait_for_response(conn) >= 0) {
    rpc_read(conn, &response, sizeof(response));
    rpc_read_end(conn);
  }
}
#endif

int handle_cuGraphAddKernelNode(conn_t *conn) {
  CUgraph hGraph = nullptr;
  lupine_server_graph_deps deps;
  CUDA_KERNEL_NODE_PARAMS nodeParams = {};
  CUgraphNode graphNode = nullptr;
  lupine_server_launch_params params;
  int request_id = -1;

  if (rpc_read(conn, &hGraph, sizeof(hGraph)) < 0 || deps.read(conn) < 0 ||
      rpc_read(conn, &nodeParams, sizeof(nodeParams)) < 0 ||
      params.read_node(conn, &nodeParams) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = cuGraphAddKernelNode_v2(&graphNode, hGraph, deps.data(),
                                            deps.size(), &nodeParams);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &graphNode, sizeof(graphNode)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphKernelNodeGetParams(conn_t *conn) {
  CUgraphNode hNode = nullptr;
  int request_id = -1;
  CUDA_KERNEL_NODE_PARAMS node_params = {};

  if (rpc_read(conn, &hNode, sizeof(hNode)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = cuGraphKernelNodeGetParams_v2(hNode, &node_params);
  if (result == CUDA_SUCCESS && node_params.extra != nullptr) {
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  struct wire_hdr {
    unsigned char bytes[sizeof(size_t) + sizeof(CUresult)];
  };
  lupine_inline_vec<wire_hdr, 65> headers;
  lupine_inline_vec<size_t, 64> sizes;
  if (result == CUDA_SUCCESS) {
    lupine_internal_cuda_query probe;
    for (size_t i = 0;; ++i) {
      size_t offset = 0, size = 0;
      CUresult param_result = CUDA_ERROR_INVALID_HANDLE;
      if (node_params.func != nullptr) {
        param_result = cuFuncGetParamInfo(node_params.func, i, &offset, &size);
      }
#if CUDA_VERSION >= 12000
      else if (node_params.kern != nullptr) {
        param_result =
            cuKernelGetParamInfo(node_params.kern, i, &offset, &size);
      }
#endif
      wire_hdr hdr;
      std::memcpy(hdr.bytes, &size, sizeof(size));
      std::memcpy(hdr.bytes + sizeof(size), &param_result,
                  sizeof(param_result));
      headers.push(hdr);
      if (param_result != CUDA_SUCCESS) {
        break;
      }
      sizes.push(size);
    }
  }
  if (rpc_write_start_response(conn, request_id) < 0 ||
      rpc_write(conn, &result, sizeof(result)) < 0 ||
      rpc_write(conn, &node_params, sizeof(node_params)) < 0) {
    return -1;
  }
  if (result == CUDA_SUCCESS) {
    const wire_hdr *hdrs = headers.data();
    const size_t *sz = sizes.data();
    for (size_t i = 0; i < sizes.count; ++i) {
      if (rpc_write(conn, &hdrs[i], sizeof(wire_hdr)) < 0 ||
          rpc_write(conn, node_params.kernelParams[i], sz[i]) < 0) {
        return -1;
      }
    }
    if (rpc_write(conn, &hdrs[sizes.count], sizeof(wire_hdr)) < 0) {
      return -1;
    }
  }
  return rpc_write_end(conn) < 0 ? -1 : 0;
}

static int handle_cuGraphKernelNodeSetParamsCommon(conn_t *conn,
                                                   bool exec_node) {
  CUgraphExec hGraphExec = nullptr;
  CUgraphNode hNode = nullptr;
  CUDA_KERNEL_NODE_PARAMS nodeParams = {};
  lupine_server_launch_params params;
  int request_id = -1;

  if ((exec_node && rpc_read(conn, &hGraphExec, sizeof(hGraphExec)) < 0) ||
      rpc_read(conn, &hNode, sizeof(hNode)) < 0 ||
      rpc_read(conn, &nodeParams, sizeof(nodeParams)) < 0 ||
      params.read_node(conn, &nodeParams) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result =
      exec_node
          ? cuGraphExecKernelNodeSetParams_v2(
                hGraphExec, lupine_htod_graph_exec_node(hGraphExec, hNode),
                &nodeParams)
          : cuGraphKernelNodeSetParams_v2(hNode, &nodeParams);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphKernelNodeSetParams(conn_t *conn) {
  return handle_cuGraphKernelNodeSetParamsCommon(conn, false);
}

int handle_cuGraphExecKernelNodeSetParams(conn_t *conn) {
  return handle_cuGraphKernelNodeSetParamsCommon(conn, true);
}

int handle_cuGraphAddMemcpyNode(conn_t *conn) {
  CUgraph hGraph = nullptr;
  lupine_server_graph_deps deps;
  CUDA_MEMCPY3D copyParams = {};
  CUcontext ctx = nullptr;
  size_t host_src_bytes = 0;
  CUgraphNode graphNode = nullptr;

  if (rpc_read(conn, &hGraph, sizeof(hGraph)) < 0 || deps.read(conn) < 0 ||
      rpc_read(conn, &copyParams, sizeof(copyParams)) < 0 ||
      rpc_read(conn, &ctx, sizeof(ctx)) < 0 ||
      rpc_read(conn, &host_src_bytes, sizeof(host_src_bytes)) < 0) {
    return -1;
  }

  if (host_src_bytes != 0) {
    void *host = lupine_alloc_process_host_buffer(host_src_bytes);
    if (host == nullptr || rpc_read(conn, host, host_src_bytes) < 0) {
      return -1;
    }
    lupine_pack_host_source(copyParams);
    copyParams.srcHost = host;
  }

  lupine_host_rows client;
  if (copyParams.dstMemoryType == CU_MEMORYTYPE_HOST) {
    client = lupine_host_destination_rows(copyParams);
    lupine_pack_host_destination(copyParams);
    void *host = lupine_alloc_process_host_buffer(client.bytes());
    if (host == nullptr && client.bytes() != 0) {
      return -1;
    }
    copyParams.dstHost = host;
  }

  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUresult result = cuGraphAddMemcpyNode(&graphNode, hGraph, deps.data(),
                                         deps.size(), &copyParams, ctx);
  // The copy lands in graph-owned staging; a host node behind it pushes the
  // bytes at every launch.
  if (copyParams.dstMemoryType == CU_MEMORYTYPE_HOST && client.bytes() != 0) {
    CUresult pushed = lupine_graph_add_dtoh_push(
        conn, hGraph, result == CUDA_SUCCESS ? graphNode : nullptr, client,
        copyParams.dstHost);
    result = result == CUDA_SUCCESS ? pushed : result;
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &graphNode, sizeof(graphNode)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

template <typename Call>
static CUresult lupine_call_with_host_node_trampoline(
    conn_t *conn, const CUDA_HOST_NODE_PARAMS &params, Call &&call) {
  if (params.fn == nullptr) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  auto *callback =
      new lupine_host_callback_data{conn, params.fn, params.userData};
  CUDA_HOST_NODE_PARAMS server_params{lupine_graph_host_callback, callback};
  CUresult result = call(&server_params);
  if (result != CUDA_SUCCESS) {
    delete callback;
  }
  return result;
}

int handle_cuGraphAddHostNode(conn_t *conn) {
  CUgraphNode graphNode = nullptr;
  CUgraph hGraph = nullptr;
  lupine_server_graph_deps deps;
  CUDA_HOST_NODE_PARAMS nodeParams = {};
  int request_id = -1;

  if (rpc_read(conn, &graphNode, sizeof(graphNode)) < 0 ||
      rpc_read(conn, &hGraph, sizeof(hGraph)) < 0 || deps.read(conn) < 0 ||
      rpc_read(conn, &nodeParams, sizeof(nodeParams)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = lupine_call_with_host_node_trampoline(
      conn, nodeParams, [&](const CUDA_HOST_NODE_PARAMS *server_params) {
        return cuGraphAddHostNode(&graphNode, hGraph, deps.data(), deps.size(),
                                  server_params);
      });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &graphNode, sizeof(graphNode)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

static CUresult lupine_server_cuGraphAddNode(
    CUgraphNode *phGraphNode, CUgraph hGraph, const CUgraphNode *dependencies,
    const CUgraphEdgeData *dependencyData, size_t numDependencies,
    CUgraphNodeParams *nodeParams) {
#if CUDA_VERSION >= 12060
  return cuGraphAddNode_v2(phGraphNode, hGraph, dependencies, dependencyData,
                           numDependencies, nodeParams);
#else
  if (dependencyData != nullptr) {
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  return cuGraphAddNode(phGraphNode, hGraph, dependencies, numDependencies,
                        nodeParams);
#endif
}

int handle_cuGraphAddNode(conn_t *conn) {
  CUgraph hGraph = nullptr;
  lupine_server_graph_deps deps;
  CUgraphNodeParams nodeParams = {};
  CUgraphNode graphNode = nullptr;
  lupine_server_launch_params params;

  if (rpc_read(conn, &hGraph, sizeof(hGraph)) < 0 || deps.read(conn) < 0 ||
      rpc_read(conn, &nodeParams, sizeof(nodeParams)) < 0 ||
      (nodeParams.type == CU_GRAPH_NODE_TYPE_KERNEL &&
       params.read_node(conn, &nodeParams.kernel) < 0)) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  if (nodeParams.type == CU_GRAPH_NODE_TYPE_CONDITIONAL) {
    nodeParams.conditional.phGraph_out = nullptr;
  }
  CUresult result =
      (nodeParams.type == CU_GRAPH_NODE_TYPE_KERNEL ||
       nodeParams.type == CU_GRAPH_NODE_TYPE_CONDITIONAL)
          ? lupine_server_cuGraphAddNode(&graphNode, hGraph, deps.data(),
                                         nullptr, deps.size(), &nodeParams)
          : CUDA_ERROR_NOT_SUPPORTED;
  LUPINE_TRACE_LOG("LUPINE cuGraphAddNode type="
                   << nodeParams.type << " graph=" << hGraph
                   << " node=" << graphNode << " result=" << result);

  size_t cond_bytes = (result == CUDA_SUCCESS &&
                       nodeParams.type == CU_GRAPH_NODE_TYPE_CONDITIONAL)
                          ? nodeParams.conditional.size * sizeof(CUgraph)
                          : 0;
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &graphNode, sizeof(graphNode)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 (cond_bytes > 0 &&
                  rpc_write(conn, nodeParams.conditional.phGraph_out,
                            cond_bytes) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Host-node callbacks set after node creation have no graph handle to own their
// trampoline data. The server process is their lifetime boundary, so allocate
// them directly without a synchronized container that never reclaimed them.
static int handle_cuGraphHostNodeSetParamsCommon(conn_t *conn, bool exec_node) {
  CUgraphExec hGraphExec = nullptr;
  CUgraphNode hNode = nullptr;
  CUDA_HOST_NODE_PARAMS params{};
  int request_id = -1;

  if ((exec_node && rpc_read(conn, &hGraphExec, sizeof(hGraphExec)) < 0) ||
      rpc_read(conn, &hNode, sizeof(hNode)) < 0 ||
      rpc_read(conn, &params, sizeof(params)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = lupine_call_with_host_node_trampoline(
      conn, params, [&](const CUDA_HOST_NODE_PARAMS *server_params) {
        return exec_node ? cuGraphExecHostNodeSetParams(
                               hGraphExec,
                               lupine_htod_graph_exec_node(hGraphExec, hNode),
                               server_params)
                         : cuGraphHostNodeSetParams(hNode, server_params);
      });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphHostNodeSetParams(conn_t *conn) {
  return handle_cuGraphHostNodeSetParamsCommon(conn, false);
}

int handle_cuGraphExecHostNodeSetParams(conn_t *conn) {
  return handle_cuGraphHostNodeSetParamsCommon(conn, true);
}

int handle_cuGraphHostNodeGetParams(conn_t *conn) {
  CUgraphNode hNode = nullptr;
  CUDA_HOST_NODE_PARAMS params{};
  int request_id = -1;

  if (rpc_read(conn, &hNode, sizeof(hNode)) < 0 ||
      rpc_read(conn, &params, sizeof(params)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = cuGraphHostNodeGetParams(hNode, &params);
  // Unwrap the trampoline so the client sees the fn/userData it registered.
  if (result == CUDA_SUCCESS && params.fn == lupine_graph_host_callback &&
      params.userData != nullptr) {
    auto *callback = static_cast<lupine_host_callback_data *>(params.userData);
    params.fn = callback->fn;
    params.userData = callback->userData;
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &params, sizeof(params)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuLaunchHostFunc(conn_t *conn) {
  // Unanswered: a failure reaches the client from its next synchronize.
  CUstream stream = nullptr;
  CUhostFn fn = nullptr;
  void *userData = nullptr;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &fn, sizeof(fn)) < 0 ||
      rpc_read(conn, &userData, sizeof(userData)) < 0 ||
      rpc_read_end(conn) < 0) {
    return -1;
  }

  CUstreamCaptureStatus capture_status = CU_STREAM_CAPTURE_STATUS_NONE;
  if (stream != nullptr) {
    cuStreamIsCapturing(stream, &capture_status);
  }
  auto *callback = new lupine_host_callback_data{
      conn, fn, userData, capture_status == CU_STREAM_CAPTURE_STATUS_NONE};
  CUresult result =
      cuLaunchHostFunc(stream, lupine_graph_host_callback, callback);
  if (result != CUDA_SUCCESS) {
    delete callback;
  }
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_cuStreamAddCallback(conn_t *conn) {
  // Unanswered: a failure reaches the client from its next synchronize.
  CUstream stream = nullptr;
  CUstreamCallback callback = nullptr;
  void *userData = nullptr;
  unsigned int flags = 0;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &callback, sizeof(callback)) < 0 ||
      rpc_read(conn, &userData, sizeof(userData)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }

  auto *data = new lupine_stream_callback_data{conn, callback, userData};
  CUresult result =
      cuStreamAddCallback(stream, lupine_stream_callback, data, flags);
  if (result != CUDA_SUCCESS) {
    delete data;
  }
  lupine_keep_async_error(conn, result);
  return 0;
}

#if CUDA_VERSION >= 12090
int handle_cuLogsRegisterCallback(conn_t *conn) {
  CUlogsCallback callback = nullptr;
  void *user_data = nullptr;
  CUlogsCallbackHandle callback_handle = nullptr;
  CUresult result = CUDA_ERROR_INVALID_VALUE;

  if (rpc_read(conn, &callback, sizeof(callback)) < 0 ||
      rpc_read(conn, &user_data, sizeof(user_data)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  if (callback != nullptr) {
    auto *data = new lupine_logs_callback_data;
    data->conn.store(conn, std::memory_order_release);
    data->callback = callback;
    data->user_data = user_data;
    result =
        cuLogsRegisterCallback(lupine_logs_callback, data, &callback_handle);
    if (result == CUDA_SUCCESS) {
      std::lock_guard<std::mutex> lock(lupine_logs_callback_mutex());
      lupine_logs_callbacks()[callback_handle] = data;
    } else {
      delete data;
    }
  }

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &callback_handle, sizeof(callback_handle)) <
                     0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuLogsUnregisterCallback(conn_t *conn) {
  CUlogsCallbackHandle callback_handle = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &callback_handle, sizeof(callback_handle)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = cuLogsUnregisterCallback(callback_handle);
  lupine_logs_callback_data *data = nullptr;
  if (result == CUDA_SUCCESS) {
    std::lock_guard<std::mutex> lock(lupine_logs_callback_mutex());
    auto it = lupine_logs_callbacks().find(callback_handle);
    if (it != lupine_logs_callbacks().end()) {
      data = it->second;
      lupine_logs_callbacks().erase(it);
    }
  }
  delete data;
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}
#endif

void lupine_server_cleanup_log_callbacks(conn_t *conn) {
#if CUDA_VERSION >= 12090
  std::vector<std::pair<CUlogsCallbackHandle, lupine_logs_callback_data *>>
      callbacks;
  {
    std::lock_guard<std::mutex> lock(lupine_logs_callback_mutex());
    for (auto it = lupine_logs_callbacks().begin();
         it != lupine_logs_callbacks().end();) {
      if (it->second->conn.load(std::memory_order_acquire) == conn) {
        it->second->conn.store(nullptr, std::memory_order_release);
        callbacks.emplace_back(it->first, it->second);
        it = lupine_logs_callbacks().erase(it);
      } else {
        ++it;
      }
    }
  }
  for (const auto &[handle, data] : callbacks) {
    if (cuLogsUnregisterCallback(handle) == CUDA_SUCCESS) {
      delete data;
    }
  }
#else
  (void)conn;
#endif
}

static int handle_cuEventRecordCommon(conn_t *conn, bool with_flags) {
  CUevent event = nullptr;
  CUstream stream = nullptr;
  unsigned int flags = 0;

  if (rpc_read(conn, &event, sizeof(event)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      (with_flags && rpc_read(conn, &flags, sizeof(flags)) < 0)) {
    return -1;
  }
  if (rpc_read_end(conn) < 0) {
    return -1;
  }

  CUresult result = with_flags ? cuEventRecordWithFlags(event, stream, flags)
                               : cuEventRecord(event, stream);
  if (result == CUDA_SUCCESS) {
    lupine_record_event_capture_resources(event, stream);
  }
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_cuEventRecord(conn_t *conn) {
  return handle_cuEventRecordCommon(conn, false);
}

int handle_cuEventRecordWithFlags(conn_t *conn) {
  return handle_cuEventRecordCommon(conn, true);
}

int handle_cuEventDestroy_v2(conn_t *conn) {
  // Unanswered: a failure reaches the client from its next synchronize.
  CUevent event = nullptr;
  if (rpc_read(conn, &event, sizeof(event)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUresult result = cuEventDestroy_v2(event);
  if (result == CUDA_SUCCESS) {
    lupine_forget_event_capture_resources(event);
  }
  lupine_keep_async_error(conn, result);
  return 0;
}

int handle_cuEventQuery(conn_t *conn) {
  CUevent events[kLupineEventQueryBatch + 1] = {};
  uint64_t tickets[kLupineEventQueryBatch + 1] = {};
  uint32_t count = 0;
  if (rpc_read(conn, &events[0], sizeof(events[0])) < 0 ||
      rpc_read(conn, &count, sizeof(count)) < 0 ||
      rpc_read(conn, events + 1, count * sizeof(*events)) < 0 ||
      rpc_read(conn, tickets + 1, count * sizeof(*tickets)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  // A record the client sent that is not submitted yet makes the answer not
  // ready; the driver would still report the event's previous record.
  CUresult results[kLupineEventQueryBatch + 1];
  for (uint32_t i = 0; i <= count; ++i) {
    bool unsettled = i == 0 ? rpc_request_unsettled(conn)
                            : !rpc_async_ticket_released(conn, tickets[i]);
    results[i] = unsettled ? CUDA_ERROR_NOT_READY : cuEventQuery(events[i]);
  }
  // Every success above is covered: copies its event follows have numbered
  // their deliveries by now. The client applies them before using any of it.
  uint64_t delivered = lupine_dtoh_watermark(conn);
  results[0] = lupine_take_async_error(conn, results[0]);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
                 rpc_write(conn, results, (count + 1) * sizeof(*results)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuStreamWaitEvent(conn_t *conn) {
  CUstream stream = nullptr;
  CUevent event = nullptr;
  unsigned int flags = 0;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &event, sizeof(event)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  lupine_wait_event_capture_resources(stream, event);
  // Fire-and-forget like cuEventRecord: a failure surfaces at the next sync.
  lupine_keep_async_error(conn, cuStreamWaitEvent(stream, event, flags));
  return 0;
}

static int lupine_handle_stream_begin_capture(conn_t *conn, bool to_graph) {
  CUstream stream = nullptr;
  CUgraph graph = nullptr;
  lupine_server_graph_deps deps;
  CUstreamCaptureMode mode = CU_STREAM_CAPTURE_MODE_GLOBAL;
  int request_id = -1;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      (to_graph &&
       (rpc_read(conn, &graph, sizeof(graph)) < 0 || deps.read(conn) < 0)) ||
      rpc_read(conn, &mode, sizeof(mode)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  lupine_capture_id capture_id = lupine_begin_stream_capture_resources(stream);
  CUresult result = lupine_server_prepare_htod_capture(conn);
  if (result == CUDA_SUCCESS) {
    result = to_graph ? cuStreamBeginCaptureToGraph(stream, graph, deps.data(),
                                                    nullptr, deps.size(), mode)
                      : cuStreamBeginCapture_v2(stream, mode);
  }
  if (result != CUDA_SUCCESS) {
    lupine_discard_stream_capture_resources(capture_id);
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuStreamBeginCaptureToGraph(conn_t *conn) {
  return lupine_handle_stream_begin_capture(conn, true);
}

int handle_cuStreamGetCaptureInfo(conn_t *conn) {
  CUstream stream = nullptr;
  CUstreamCaptureStatus status = CU_STREAM_CAPTURE_STATUS_NONE;
  cuuint64_t id = 0;
  CUgraph graph = nullptr;
  const CUgraphNode *deps_ptr = nullptr;
  const CUgraphEdgeData *edge_ptr = nullptr;
  size_t dep_count = 0;
  int request_id = -1;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = cuStreamGetCaptureInfo_v3(stream, &status, &id, &graph,
                                              &deps_ptr, &edge_ptr, &dep_count);
  bool has_edge_data = edge_ptr != nullptr && dep_count != 0;

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &status, sizeof(status)) < 0 ||
                 rpc_write(conn, &id, sizeof(id)) < 0 ||
                 rpc_write(conn, &graph, sizeof(graph)) < 0 ||
                 rpc_write(conn, &dep_count, sizeof(dep_count)) < 0 ||
                 rpc_write(conn, &has_edge_data, sizeof(has_edge_data)) < 0 ||
                 (deps_ptr != nullptr && dep_count > 0 &&
                  rpc_write(conn, deps_ptr, dep_count * sizeof(CUgraphNode)) <
                      0) ||
                 (has_edge_data &&
                  rpc_write(conn, edge_ptr,
                            dep_count * sizeof(CUgraphEdgeData)) < 0) ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuStreamBeginCapture(conn_t *conn) {
  return lupine_handle_stream_begin_capture(conn, false);
}

int handle_cuStreamEndCapture(conn_t *conn) {
  CUstream stream = nullptr;
  uint8_t graph_present = 0;
  CUgraph graph = nullptr;
  int request_id = -1;

  if (rpc_read(conn, &stream, sizeof(stream)) < 0 ||
      rpc_read(conn, &graph_present, sizeof(graph_present)) < 0 ||
      (graph_present && rpc_read(conn, &graph, sizeof(graph)) < 0) ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result =
      cuStreamEndCapture(stream, graph_present ? &graph : nullptr);
  lupine_finish_stream_capture_resources(stream, graph, result == CUDA_SUCCESS);

  return rpc_write_start_response(conn, request_id) < 0 ||
                 (graph_present &&
                  rpc_write(conn, &graph, sizeof(graph)) < 0) ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphClone(conn_t *conn) {
  CUgraph clone = nullptr, original = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &clone, sizeof(clone)) < 0 ||
      rpc_read(conn, &original, sizeof(original)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result = cuGraphClone(&clone, original);
  if (result == CUDA_SUCCESS) {
    lupine_clone_graph_resources(clone, original);
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &clone, sizeof(clone)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

template <typename InstantiateFn>
static CUresult lupine_instantiate_prepared_graph(CUgraph graph,
                                                  CUgraphExec *exec,
                                                  CUgraphNode *error_node,
                                                  InstantiateFn instantiate) {
  lupine_htod_graph_binding binding;
  CUresult result = lupine_prepare_graph_exec_resources(graph, &binding);
  if (result == CUDA_SUCCESS) {
    result = instantiate(binding.prepared);
  }
  if (result != CUDA_SUCCESS && error_node != nullptr) {
    *error_node = lupine_original_htod_graph_node(binding, *error_node);
  }
  if (result == CUDA_SUCCESS) {
    result = lupine_associate_graph_exec_resources(*exec, binding);
    if (result != CUDA_SUCCESS) {
      (void)cuGraphExecDestroy(*exec);
      *exec = nullptr;
    }
  }
  lupine_release_htod_graph_binding(&binding);
  return result;
}

int handle_cuGraphInstantiate_v2(conn_t *conn) {
  CUgraphExec exec = nullptr;
  CUgraph graph = nullptr;
  uint8_t error_node_present = 0;
  CUgraphNode error_node = nullptr;
  size_t log_buffer_size = 0;
  char *log_buffer = nullptr;
  uint8_t log_buffer_null = 0;

  if (rpc_read(conn, &graph, sizeof(graph)) < 0 ||
      rpc_read(conn, &error_node_present, sizeof(error_node_present)) < 0 ||
      (error_node_present &&
       rpc_read(conn, &error_node, sizeof(error_node)) < 0) ||
      rpc_read(conn, &log_buffer_size, sizeof(log_buffer_size)) < 0 ||
      rpc_read(conn, &log_buffer_null, sizeof(log_buffer_null)) < 0) {
    return -1;
  }
  if (!log_buffer_null) {
    log_buffer = static_cast<char *>(
        calloc(log_buffer_size != 0 ? log_buffer_size : 1, sizeof(char)));
    if (log_buffer == nullptr) {
      return -1;
    }
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    free(log_buffer);
    return -1;
  }

  CUresult result = lupine_instantiate_prepared_graph(
      graph, &exec, error_node_present ? &error_node : nullptr,
      [&](CUgraph prepared) {
        return cuGraphInstantiate_v2(&exec, prepared,
                                     error_node_present ? &error_node : nullptr,
                                     log_buffer, log_buffer_size);
      });

  uint8_t log_buffer_has_data = !log_buffer_null && result != CUDA_SUCCESS;
  bool failed =
      rpc_write_start_response(conn, request_id) < 0 ||
      rpc_write(conn, &exec, sizeof(exec)) < 0 ||
      (error_node_present &&
       rpc_write(conn, &error_node, sizeof(error_node)) < 0) ||
      rpc_write(conn, &log_buffer_has_data, sizeof(log_buffer_has_data)) < 0 ||
      (log_buffer_has_data != 0 && log_buffer_size != 0 &&
       rpc_write(conn, log_buffer, log_buffer_size) < 0) ||
      rpc_write(conn, &result, sizeof(result)) < 0 || rpc_write_end(conn) < 0;
  free(log_buffer);
  return failed ? -1 : 0;
}

int handle_cuGraphInstantiateWithFlags(conn_t *conn) {
  CUgraphExec exec = nullptr;
  CUgraph graph = nullptr;
  unsigned long long flags = 0;
  int request_id = -1;

  if (rpc_read(conn, &exec, sizeof(exec)) < 0 ||
      rpc_read(conn, &graph, sizeof(graph)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUresult result = lupine_instantiate_prepared_graph(
      graph, &exec, nullptr, [&](CUgraph prepared) {
        return cuGraphInstantiateWithFlags(&exec, prepared, flags);
      });
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &exec, sizeof(exec)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphInstantiateWithParams(conn_t *conn) {
  CUgraphExec exec = nullptr;
  CUgraph graph = nullptr;
  CUDA_GRAPH_INSTANTIATE_PARAMS params = {};
  int request_id = -1;

  if (rpc_read(conn, &exec, sizeof(exec)) < 0 ||
      rpc_read(conn, &graph, sizeof(graph)) < 0 ||
      rpc_read(conn, &params, sizeof(params)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUgraphNode *err_node = nullptr;
#if CUDA_VERSION >= 12000
  err_node = &params.hErrNode_out;
#endif
  CUresult result = lupine_instantiate_prepared_graph(
      graph, &exec, err_node, [&](CUgraph prepared) {
        return cuGraphInstantiateWithParams(&exec, prepared, &params);
      });

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &exec, sizeof(exec)) < 0 ||
                 rpc_write(conn, &params, sizeof(params)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuGraphExecDestroy(conn_t *conn) {
  CUgraphExec exec = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &exec, sizeof(exec)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result = cuGraphExecDestroy(exec);
  rpc_async_sequence_end(conn);
  if (result == CUDA_SUCCESS) {
    result = lupine_release_graph_exec_resources(exec);
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Unanswered, as the generated client sends it: a failure reaches the client
// from its next synchronize.
int handle_cuGraphDestroy(conn_t *conn) {
  CUgraph graph = nullptr;
  if (rpc_read(conn, &graph, sizeof(graph)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  CUresult result = cuGraphDestroy(graph);
  lupine_erase_graph_resources(graph);
  lupine_keep_async_error(conn, result);
  return 0;
}

#if defined(_WIN32)
static int lupine_windows_read_managed_flush(conn_t *conn, void *pointer,
                                             size_t size, CUresult *cuda_error);
#endif

// Unanswered: the bytes land before the ticket is released, so later
// requests from every lane see them.
int handle_lupineManagedHostFlush(conn_t *conn) {
  uint32_t count = 0;

  if (rpc_read(conn, &count, sizeof(count)) < 0) {
    return -1;
  }

  for (uint32_t i = 0; i < count; ++i) {
    void *server_host_ptr = nullptr;
    size_t bytes = 0;
    if (rpc_read(conn, &server_host_ptr, sizeof(server_host_ptr)) < 0 ||
        rpc_read(conn, &bytes, sizeof(bytes)) < 0) {
      return -1;
    }
#if defined(_WIN32)
    // A Windows arena holds device memory, so these bytes cannot be written
    // straight into it the way a CPU-accessible mapping takes them. Record
    // CUDA copy failures as async errors after draining the payload so the
    // connection stays alive and framed.
    CUresult flush_error = CUDA_SUCCESS;
    int managed_flush = lupine_windows_read_managed_flush(conn, server_host_ptr,
                                                          bytes, &flush_error);
    if (managed_flush < 0) {
      return -1;
    }
    if (managed_flush > 0) {
      lupine_keep_async_error(conn, flush_error);
      continue;
    }
#endif
    // Host mappings and native identity-VA managed allocations are both CPU
    // accessible. Reading directly avoids a context-dependent pinned
    // allocation in the flush handler.
    if (rpc_read(conn, server_host_ptr, bytes) < 0) {
      return -1;
    }
  }

  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }
  // A host callback's acknowledgement waits for its writes to land.
  if (rpc_request_awaited(conn) &&
      (rpc_write_start_response(conn, request_id) < 0 ||
       rpc_write_end(conn) < 0)) {
    return -1;
  }
  return 0;
}
// Serves LUPINE_RPC_lupineDeviceSnapshot: every immutable per-device value the
// client caches, for every device, in one response. Mutable state (primary
// context state, context limits) is deliberately excluded. The response is all
// or nothing: any query failure fails the whole RPC and the client falls back
// to the per-call paths. Individual attributes the driver rejects are simply
// absent from the pair list; that is expected, not an error.
struct lupine_device_snapshot_record {
  char name[256] = {};
  CUuuid uuid = {};
  uint64_t total_mem = 0;
  uint32_t pair_count = 0;
  std::vector<int32_t> pairs;
};

static CUresult
lupine_build_device_snapshot_record(size_t ordinal,
                                    lupine_device_snapshot_record *record) {
  CUdevice device = 0;
  size_t bytes = 0;
  CUresult result = cuDeviceGet(&device, static_cast<int>(ordinal));
  if (result == CUDA_SUCCESS) {
    result = cuDeviceGetName(record->name, sizeof(record->name), device);
    record->name[sizeof(record->name) - 1] = '\0';
  }
  if (result == CUDA_SUCCESS) {
    result = cuDeviceGetUuid_v2(&record->uuid, device);
  }
  if (result == CUDA_SUCCESS) {
    result = cuDeviceTotalMem_v2(&bytes, device);
    record->total_mem = bytes;
  }
  if (result != CUDA_SUCCESS) {
    return result;
  }

  record->pairs.reserve(static_cast<size_t>(CU_DEVICE_ATTRIBUTE_MAX - 1) * 2);
  for (int attrib = 1; attrib < CU_DEVICE_ATTRIBUTE_MAX; ++attrib) {
    int value = 0;
    if (cuDeviceGetAttribute(&value, static_cast<CUdevice_attribute>(attrib),
                             device) == CUDA_SUCCESS) {
      record->pairs.push_back(static_cast<int32_t>(attrib));
      record->pairs.push_back(static_cast<int32_t>(value));
    }
  }
  record->pair_count = static_cast<uint32_t>(record->pairs.size() / 2);
  return CUDA_SUCCESS;
}

int handle_lupineDeviceSnapshot(conn_t *conn) {
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  int device_count = 0;
  CUresult result = cuDeviceGetCount(&device_count);
  if (result == CUDA_SUCCESS && device_count < 0) {
    result = CUDA_ERROR_UNKNOWN;
  }

  // rpc_write queues iovecs that are only sent at rpc_write_end, so all
  // records are built first in storage that stays stable until then.
  std::vector<lupine_device_snapshot_record> records;
  std::vector<CUresult> record_results;
  if (result == CUDA_SUCCESS) {
    records.resize(static_cast<size_t>(device_count));
    record_results.resize(records.size(), CUDA_ERROR_UNKNOWN);
  }
  if (result == CUDA_SUCCESS && !records.empty()) {
    std::vector<std::thread> workers;
    auto build_record = [&records, &record_results](size_t ordinal) {
      record_results[ordinal] =
          lupine_build_device_snapshot_record(ordinal, &records[ordinal]);
    };
    for (size_t ordinal = 1; ordinal < records.size(); ++ordinal) {
      workers.emplace_back(build_record, ordinal);
    }
    build_record(0);
    for (auto &worker : workers) {
      worker.join();
    }
    for (CUresult record_result : record_results) {
      if (record_result != CUDA_SUCCESS) {
        result = record_result;
        break;
      }
    }
  }

  uint32_t devices = static_cast<uint32_t>(records.size());
  if (rpc_write_start_response(conn, request_id) < 0 ||
      rpc_write(conn, &result, sizeof(result)) < 0) {
    return -1;
  }
  if (result != CUDA_SUCCESS) {
    return rpc_write_end(conn) < 0 ? -1 : 0;
  }
  if (rpc_write(conn, &devices, sizeof(devices)) < 0) {
    return -1;
  }
  for (const auto &record : records) {
    if (rpc_write(conn, record.name, sizeof(record.name)) < 0 ||
        rpc_write(conn, &record.uuid, sizeof(record.uuid)) < 0 ||
        rpc_write(conn, &record.total_mem, sizeof(record.total_mem)) < 0 ||
        rpc_write(conn, &record.pair_count, sizeof(record.pair_count)) < 0 ||
        rpc_write(conn, record.pairs.data(),
                  record.pairs.size() * sizeof(int32_t)) < 0) {
      return -1;
    }
  }
  return rpc_write_end(conn) < 0 ? -1 : 0;
}

namespace {

#if defined(__linux__)
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif

static constexpr uintptr_t LUPINE_SERVER_VA_ALIGNMENT = UINT64_C(0x200000);

void *lupine_server_mmap(conn_t *conn, void *address, size_t size,
                         size_t alignment, int protection, int flags, int fd,
                         off_t offset) {
  if (conn != nullptr) {
    uintptr_t claimed = 0;
    if (!lupine_va_claim(conn, size, alignment, &claimed)) {
      errno = ENOMEM;
      return MAP_FAILED;
    }
    address = reinterpret_cast<void *>(claimed);
    flags = (flags & ~(MAP_FIXED | MAP_FIXED_NOREPLACE)) | MAP_FIXED;
  }
  return reinterpret_cast<void *>(
      syscall(SYS_mmap, address, size, protection, flags, fd, offset));
}
#endif

enum class lupine_server_allocation_kind { host, managed, host_alloc };

struct lupine_server_allocation {
  conn_t *conn = nullptr;
  size_t size = 0;
  unsigned int flags = 0;
  lupine_server_allocation_kind kind = lupine_server_allocation_kind::host;
};

struct lupine_server_allocation_state {
  std::mutex mutex;
  std::unordered_map<uintptr_t, lupine_server_allocation> allocations;
};

lupine_server_allocation_state lupine_server_state;

bool lupine_record_server_allocation(
    uintptr_t address, const lupine_server_allocation &allocation) {
  std::lock_guard<std::mutex> lock(lupine_server_state.mutex);
  return lupine_server_state.allocations.emplace(address, allocation).second;
}

bool lupine_take_server_allocation(uintptr_t address,
                                   lupine_server_allocation_kind kind,
                                   lupine_server_allocation *allocation);
CUresult
lupine_release_server_allocation(uintptr_t address,
                                 const lupine_server_allocation &allocation);

#if defined(_WIN32)
// WDDM cannot be steered the way the Linux allocator is: there is no symbol to
// interpose, and the managed CPU address is assigned in kernel mode. Instead
// the arena is a CUDA VA reservation and each allocation is physical memory
// mapped into it, which puts the pointer at an address we chose.
//
// Fixed-address hints are honored only in a low band [64 GiB, 512 GiB); above
// roughly 1 TiB the driver fails, and higher still cuMemAddressReserve hangs,
// so [128 GiB, 384 GiB) (8 x 32 GiB) is stated and out-of-window hints are
// rejected before touching CUDA.
static constexpr uintptr_t LUPINE_WIN_VA_BASE = UINT64_C(0x2000000000);
static constexpr size_t LUPINE_WIN_VA_SIZE = UINT64_C(0x4000000000);

bool lupine_windows_va_window(lupine_va_window *window) {
  *window = {LUPINE_WIN_VA_BASE, LUPINE_WIN_VA_SIZE};
  return true;
}

bool lupine_windows_ensure_init() {
  static std::mutex init_mutex;
  static std::atomic<bool> cu_inited{false};
  if (cu_inited.load(std::memory_order_acquire)) {
    return true;
  }
  std::lock_guard<std::mutex> lock(init_mutex);
  if (!cu_inited.load(std::memory_order_relaxed)) {
    if (cuInit(0) != CUDA_SUCCESS) {
      return false;
    }
    cu_inited.store(true, std::memory_order_release);
  }
  return true;
}

// Created before a managed range is exposed so flushing that range never has
// to allocate CUDA resources while another stream is being captured. Keyed by
// (conn, context) so one slow client never stalls another sharing the context.
class lupine_windows_flush_resources {
public:
  lupine_windows_flush_resources(CUcontext context, CUdevice device)
      : context_(context), device_(device) {}

  ~lupine_windows_flush_resources() { destroy(); }

  CUcontext context() const { return context_; }
  CUdevice device() const { return device_; }

  CUresult prepare() {
    CUresult result = cuMemAllocHost(&staging_, staging_bytes);
    if (result != CUDA_SUCCESS) {
      return result;
    }
    result = cuStreamCreate(&stream_, CU_STREAM_NON_BLOCKING);
    if (result != CUDA_SUCCESS) {
      (void)cuMemFreeHost(staging_);
      staging_ = nullptr;
    }
    return result;
  }

  // Waits for any in-flight flush, then destroys the stream and staging buffer
  // while the owning context is still alive. Idempotent.
  void destroy() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (destroyed_) {
      return;
    }
    destroyed_ = true;
    if (context_ != nullptr && cuCtxPushCurrent_v2(context_) == CUDA_SUCCESS) {
      if (stream_ != nullptr) {
        (void)cuStreamDestroy_v2(stream_);
      }
      if (staging_ != nullptr) {
        (void)cuMemFreeHost(staging_);
      }
      CUcontext popped = nullptr;
      (void)cuCtxPopCurrent_v2(&popped);
    }
    stream_ = nullptr;
    staging_ = nullptr;
  }

  // Returns 0 when all payload bytes were consumed from `conn` (recording any
  // CUDA failure in `*cuda_error`), or -1 on transport failure.
  int read_and_copy(conn_t *conn, CUdeviceptr destination, size_t bytes,
                    CUresult *cuda_error) {
    *cuda_error = CUDA_SUCCESS;
    if (bytes == 0) {
      return 0;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (destroyed_) {
      *cuda_error = CUDA_ERROR_INVALID_CONTEXT;
      return rpc_drain(conn, bytes) < 0 ? -1 : 0;
    }
    // Managed flushes arrive on the dedicated RPC_SCOPE_HOST_WRITES lane,
    // which has no current CUDA context of its own. Push the owning context
    // for the copy and pop it on exit.
    CUcontext current = nullptr;
    CUresult ctx_res = cuCtxGetCurrent(&current);
    bool pushed = false;
    if (ctx_res == CUDA_SUCCESS && current != context_) {
      ctx_res = cuCtxPushCurrent_v2(context_);
      pushed = ctx_res == CUDA_SUCCESS;
    }
    if (ctx_res != CUDA_SUCCESS) {
      *cuda_error = ctx_res;
      return rpc_drain(conn, bytes) < 0 ? -1 : 0;
    }
    struct ctx_pop_guard {
      bool active;
      ~ctx_pop_guard() {
        if (active) {
          CUcontext popped = nullptr;
          (void)cuCtxPopCurrent_v2(&popped);
        }
      }
    } pop_guard{pushed};

    CUstreamCaptureMode capture_mode = CU_STREAM_CAPTURE_MODE_RELAXED;
    bool exchanged =
        cuThreadExchangeStreamCaptureMode(&capture_mode) == CUDA_SUCCESS;
    struct capture_guard {
      bool active;
      CUstreamCaptureMode previous;
      ~capture_guard() {
        if (active) {
          (void)cuThreadExchangeStreamCaptureMode(&previous);
        }
      }
    } restore_capture{exchanged, capture_mode};

    for (size_t offset = 0; offset < bytes;) {
      const size_t chunk = std::min(bytes - offset, staging_bytes);
      if (rpc_read(conn, staging_, chunk) < 0) {
        return -1;
      }
      if (*cuda_error == CUDA_SUCCESS) {
        CUresult copy_res = cuMemcpyHtoDAsync_v2(destination + offset, staging_,
                                                 chunk, stream_);
        if (copy_res == CUDA_SUCCESS) {
          copy_res = cuStreamSynchronize(stream_);
        }
        if (copy_res != CUDA_SUCCESS) {
          *cuda_error = copy_res;
          size_t remaining = bytes - offset - chunk;
          if (remaining != 0 && rpc_drain(conn, remaining) < 0) {
            return -1;
          }
          break;
        }
      }
      offset += chunk;
    }
    return 0;
  }

private:
  static constexpr size_t staging_bytes = LUPINE_RPC_TRANSFER_CHUNK_BYTES;

  CUcontext context_ = nullptr;
  CUdevice device_ = 0;
  void *staging_ = nullptr;
  CUstream stream_ = nullptr;
  bool destroyed_ = false;
  std::mutex mutex_;
};

struct lupine_windows_vmm_mapping {
  conn_t *conn = nullptr;
  CUcontext context = nullptr;
  CUdevice device = 0;
  CUmemGenericAllocationHandle handle = 0;
  size_t mapped_size = 0;
  size_t allocation_size = 0;
  lupine_vmm_release_progress release_progress;
  std::shared_ptr<lupine_windows_flush_resources> flush_resources;
};

struct lupine_windows_primary_ctx_state {
  CUcontext context = nullptr;
  uint64_t refcount = 0;
};

using lupine_windows_flush_key = std::pair<conn_t *, CUcontext>;

std::mutex lupine_windows_vmm_mutex;
std::map<uintptr_t, lupine_windows_vmm_mapping> lupine_windows_vmm;
std::map<lupine_windows_flush_key,
         std::shared_ptr<lupine_windows_flush_resources>>
    lupine_windows_flush_by_key;
std::unordered_map<conn_t *, lupine_va_free_list> lupine_windows_va_free_lists;
std::unordered_map<CUdevice, lupine_windows_primary_ctx_state>
    lupine_windows_primary_ctxs;

int lupine_windows_va_reserve(conn_t *conn, uintptr_t base, size_t size) {
  if (size == 0 || size > LUPINE_WIN_VA_SIZE || base < LUPINE_WIN_VA_BASE ||
      base - LUPINE_WIN_VA_BASE > LUPINE_WIN_VA_SIZE - size) {
    return -1;
  }
  if (!lupine_windows_ensure_init()) {
    return -1;
  }
  CUdeviceptr reserved = 0;
  CUresult rc = cuMemAddressReserve(&reserved, size, 0, base, 0);
  if (rc == CUDA_ERROR_INVALID_CONTEXT) {
    // Balance retain/release if the driver requires a temporary context before
    // the first VA reservation so primary-context state is never perturbed.
    CUdevice device = 0;
    CUcontext temp_ctx = nullptr;
    if (cuDeviceGet(&device, 0) == CUDA_SUCCESS &&
        cuDevicePrimaryCtxRetain(&temp_ctx, device) == CUDA_SUCCESS) {
      if (cuCtxPushCurrent_v2(temp_ctx) == CUDA_SUCCESS) {
        rc = cuMemAddressReserve(&reserved, size, 0, base, 0);
        CUcontext popped = nullptr;
        (void)cuCtxPopCurrent_v2(&popped);
      }
      (void)cuDevicePrimaryCtxRelease_v2(device);
    }
  }
  if (rc != CUDA_SUCCESS) {
    return -1;
  }
  if (reserved != base) {
    (void)cuMemAddressFree(reserved, size);
    return -1;
  }
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    lupine_windows_va_free_lists[conn].init(base, size);
  }
  return 0;
}

void lupine_windows_va_release(conn_t *conn) {
  if (conn == nullptr || conn->va_size == 0) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    lupine_windows_va_free_lists.erase(conn);
  }
  (void)cuMemAddressFree(static_cast<CUdeviceptr>(conn->va_base),
                         conn->va_size);
}

const rpc_va_provider lupine_windows_va_provider = {
    lupine_windows_va_window,
    lupine_windows_va_reserve,
    lupine_windows_va_release,
};

[[maybe_unused]] const int lupine_windows_va_provider_installed =
    rpc_set_va_provider(&lupine_windows_va_provider);

size_t lupine_windows_vmm_granularity(CUdevice device) {
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  size_t value = 0;
  if (cuMemGetAllocationGranularity(&value, &prop,
                                    CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) !=
          CUDA_SUCCESS ||
      value == 0 || (value & (value - 1)) != 0) {
    value = 2 * 1024 * 1024;
  }
  return value;
}

void lupine_windows_release_va_span(conn_t *conn, uintptr_t address,
                                    size_t size) {
  std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
  auto it = lupine_windows_va_free_lists.find(conn);
  if (it != lupine_windows_va_free_lists.end()) {
    it->second.release(address, size);
  }
}

std::shared_ptr<lupine_windows_flush_resources>
lupine_windows_prepare_flush_resources(conn_t *conn, CUcontext context,
                                       CUdevice device, CUresult *result) {
  lupine_windows_flush_key key{conn, context};
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto existing = lupine_windows_flush_by_key.find(key);
    if (existing != lupine_windows_flush_by_key.end()) {
      *result = CUDA_SUCCESS;
      return existing->second;
    }
  }

  std::shared_ptr<lupine_windows_flush_resources> created;
  try {
    created = std::make_shared<lupine_windows_flush_resources>(context, device);
  } catch (const std::bad_alloc &) {
    *result = CUDA_ERROR_OUT_OF_MEMORY;
    return nullptr;
  }
  *result = created->prepare();
  if (*result != CUDA_SUCCESS) {
    return nullptr;
  }
  std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
  auto existing = lupine_windows_flush_by_key.find(key);
  if (existing != lupine_windows_flush_by_key.end()) {
    *result = CUDA_SUCCESS;
    return existing->second;
  }
  try {
    lupine_windows_flush_by_key.emplace(key, created);
  } catch (const std::bad_alloc &) {
    *result = CUDA_ERROR_OUT_OF_MEMORY;
    return nullptr;
  }
  return created;
}

CUresult lupine_windows_managed_alloc(conn_t *conn, CUdeviceptr *pointer,
                                      size_t bytes) {
  if (bytes == 0) {
    return CUDA_ERROR_INVALID_VALUE;
  }
  CUcontext context = nullptr;
  CUresult result = cuCtxGetCurrent(&context);
  if (result != CUDA_SUCCESS || context == nullptr) {
    return result == CUDA_SUCCESS ? CUDA_ERROR_INVALID_CONTEXT : result;
  }
  CUdevice device = 0;
  result = cuCtxGetDevice(&device);
  if (result != CUDA_SUCCESS) {
    return result;
  }
  auto flush_resources =
      lupine_windows_prepare_flush_resources(conn, context, device, &result);
  if (flush_resources == nullptr) {
    return result;
  }
  size_t granularity = lupine_windows_vmm_granularity(device);
  if (bytes > SIZE_MAX - (granularity - 1)) {
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  size_t mapped = (bytes + granularity - 1) & ~(granularity - 1);
  uintptr_t claimed = 0;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_va_free_lists.find(conn);
    if (it == lupine_windows_va_free_lists.end() ||
        !it->second.claim(mapped, granularity, &claimed)) {
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
  }

  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = device;
  CUmemGenericAllocationHandle handle = 0;
  result = cuMemCreate(&handle, mapped, &prop, 0);
  if (result != CUDA_SUCCESS) {
    lupine_windows_release_va_span(conn, claimed, mapped);
    return result;
  }
  result = cuMemMap(static_cast<CUdeviceptr>(claimed), mapped, 0, handle, 0);
  if (result == CUDA_SUCCESS) {
    CUmemAccessDesc access = {};
    access.location = prop.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    result =
        cuMemSetAccess(static_cast<CUdeviceptr>(claimed), mapped, &access, 1);
    if (result != CUDA_SUCCESS) {
      (void)cuMemUnmap(static_cast<CUdeviceptr>(claimed), mapped);
    }
  }
  if (result != CUDA_SUCCESS) {
    (void)cuMemRelease(handle);
    lupine_windows_release_va_span(conn, claimed, mapped);
    return result;
  }
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    try {
      lupine_windows_vmm.emplace(
          claimed, lupine_windows_vmm_mapping{conn,
                                              context,
                                              device,
                                              handle,
                                              mapped,
                                              bytes,
                                              {},
                                              std::move(flush_resources)});
    } catch (const std::bad_alloc &) {
      (void)cuMemUnmap(static_cast<CUdeviceptr>(claimed), mapped);
      (void)cuMemRelease(handle);
      auto it = lupine_windows_va_free_lists.find(conn);
      if (it != lupine_windows_va_free_lists.end()) {
        it->second.release(claimed, mapped);
      }
      return CUDA_ERROR_OUT_OF_MEMORY;
    }
  }
  *pointer = static_cast<CUdeviceptr>(claimed);
  return CUDA_SUCCESS;
}

// Synchronizes the owning context before unmapping, preserves metadata on any
// failure so retries/cleanup never leak or double-unmap, and returns the VA
// range to the connection's free list only after unmap + release both succeed.
CUresult lupine_windows_managed_free(uintptr_t address) {
  conn_t *conn = nullptr;
  CUcontext context = nullptr;
  CUmemGenericAllocationHandle handle = 0;
  size_t mapped_size = 0;
  lupine_vmm_release_progress progress;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_vmm.find(address);
    if (it == lupine_windows_vmm.end()) {
      return CUDA_ERROR_INVALID_VALUE;
    }
    conn = it->second.conn;
    context = it->second.context;
    handle = it->second.handle;
    mapped_size = it->second.mapped_size;
    progress = it->second.release_progress;
  }

  CUresult status = lupine_vmm_complete_free(
      &progress, CUDA_SUCCESS,
      [context] {
        if (context != nullptr &&
            cuCtxPushCurrent_v2(context) == CUDA_SUCCESS) {
          (void)cuCtxSynchronize();
          CUcontext popped = nullptr;
          (void)cuCtxPopCurrent_v2(&popped);
        }
      },
      [address, mapped_size] {
        return cuMemUnmap(static_cast<CUdeviceptr>(address), mapped_size);
      },
      [handle] { return cuMemRelease(handle); });

  std::shared_ptr<lupine_windows_flush_resources> dropped_flush;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_vmm.find(address);
    if (it != lupine_windows_vmm.end()) {
      if (status != CUDA_SUCCESS) {
        it->second.release_progress = progress;
        return status;
      }
      dropped_flush = std::move(it->second.flush_resources);
      lupine_windows_vmm.erase(it);
    }
    auto free_it = lupine_windows_va_free_lists.find(conn);
    if (free_it != lupine_windows_va_free_lists.end()) {
      free_it->second.release(address, mapped_size);
    }
  }
  return CUDA_SUCCESS;
}

// Tears down flush resources (waiting for in-flight flushes) and unmaps/frees
// VMM allocations matching `match_ctx`/`match_dev` while the context is still
// alive. Also used on connection disconnect when `match_conn != nullptr`.
void lupine_windows_teardown_resources(conn_t *match_conn, CUcontext match_ctx,
                                       CUdevice match_dev, bool by_device) {
  std::vector<std::shared_ptr<lupine_windows_flush_resources>> to_destroy;
  std::vector<uintptr_t> to_free;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    for (auto it = lupine_windows_flush_by_key.begin();
         it != lupine_windows_flush_by_key.end();) {
      bool hit = (match_conn != nullptr && it->first.first == match_conn) ||
                 (match_ctx != nullptr && it->first.second == match_ctx) ||
                 (by_device && it->second->device() == match_dev);
      if (hit) {
        to_destroy.push_back(std::move(it->second));
        it = lupine_windows_flush_by_key.erase(it);
      } else {
        ++it;
      }
    }
    if (match_conn == nullptr) {
      for (const auto &entry : lupine_windows_vmm) {
        bool hit =
            (match_ctx != nullptr && entry.second.context == match_ctx) ||
            (by_device && entry.second.device == match_dev);
        if (hit) {
          to_free.push_back(entry.first);
        }
      }
    }
  }
  for (auto &res : to_destroy) {
    res->destroy();
  }
  for (uintptr_t address : to_free) {
    lupine_server_allocation allocation;
    if (lupine_take_server_allocation(
            address, lupine_server_allocation_kind::managed, &allocation)) {
      (void)lupine_release_server_allocation(address, allocation);
    }
  }
}

void lupine_windows_note_primary_ctx_retain(CUdevice device,
                                            CUcontext context) {
  if (context == nullptr) {
    return;
  }
  std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
  auto &state = lupine_windows_primary_ctxs[device];
  state.context = context;
  ++state.refcount;
}

void lupine_windows_prepare_primary_ctx_teardown(CUdevice device, bool reset) {
  CUcontext primary_ctx = nullptr;
  bool will_deactivate = reset;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_primary_ctxs.find(device);
    if (it != lupine_windows_primary_ctxs.end()) {
      primary_ctx = it->second.context;
      if (it->second.refcount <= 1) {
        will_deactivate = true;
      }
    }
  }
  if (!will_deactivate) {
    return;
  }
  if (primary_ctx != nullptr) {
    lupine_windows_teardown_resources(nullptr, primary_ctx, device, false);
  } else {
    lupine_windows_teardown_resources(nullptr, nullptr, device, true);
  }
}

void lupine_windows_finish_primary_ctx_teardown(CUdevice device, bool reset,
                                                CUresult result) {
  unsigned int flags = 0;
  int active = 0;
  bool inactive =
      reset ||
      (cuDevicePrimaryCtxGetState(device, &flags, &active) == CUDA_SUCCESS &&
       active == 0);
  CUcontext stale_ctx = nullptr;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_primary_ctxs.find(device);
    if (it != lupine_windows_primary_ctxs.end()) {
      if (inactive) {
        stale_ctx = it->second.context;
        lupine_windows_primary_ctxs.erase(it);
      } else if (result == CUDA_SUCCESS && it->second.refcount > 0) {
        --it->second.refcount;
      }
    }
  }
  if (inactive) {
    if (stale_ctx != nullptr) {
      lupine_windows_teardown_resources(nullptr, stale_ctx, device, false);
    } else {
      lupine_windows_teardown_resources(nullptr, nullptr, device, true);
    }
  }
}

#endif

CUresult lupine_server_map_host_allocation(conn_t *conn, void **pointer,
                                           CUdeviceptr *device_pointer,
                                           size_t bytes, unsigned int flags,
                                           unsigned int register_flags) {
#if !defined(__linux__)
  *pointer = nullptr;
  *device_pointer = 0;
  return CUDA_ERROR_NOT_SUPPORTED;
#else
  void *requested = *pointer;
  *pointer = nullptr;
  *device_pointer = 0;
  long configured_page_size = sysconf(_SC_PAGESIZE);
  size_t page_size = configured_page_size > 0
                         ? static_cast<size_t>(configured_page_size)
                         : static_cast<size_t>(4096);
  size_t storage_size = (bytes + page_size - 1) & ~(page_size - 1);
  // Portable replicas use the original device address. A foreign address must
  // never replace an existing mapping, including another connection's arena.
  conn_t *arena = requested == nullptr && conn->va_size != 0 ? conn : nullptr;
  // A client on this host maps a fresh allocation's pages as its own view.
  int shared_fd = arena != nullptr && lupine_shared_host_active()
                      ? lupine_shared_host_create(storage_size)
                      : -1;
  int map_flags = shared_fd >= 0 ? MAP_SHARED : MAP_PRIVATE | MAP_ANONYMOUS;
  if (requested != nullptr) {
    map_flags |= MAP_FIXED_NOREPLACE;
  }
  void *mapping =
      lupine_server_mmap(arena, requested, storage_size, page_size,
                         PROT_READ | PROT_WRITE, map_flags, shared_fd, 0);
  uintptr_t address = reinterpret_cast<uintptr_t>(mapping);
  if (mapping == MAP_FAILED) {
    if (shared_fd >= 0) {
      close(shared_fd);
    }
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  // Older kernels may ignore MAP_FIXED_NOREPLACE and choose another address.
  if (requested != nullptr && mapping != requested) {
    munmap(mapping, storage_size);
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  CUresult result = cuMemHostRegister_v2(mapping, storage_size, register_flags);
  bool registered = result == CUDA_SUCCESS;
  CUdeviceptr mapped_device_pointer = 0;
  if (registered) {
    result = cuMemHostGetDevicePointer(&mapped_device_pointer, mapping, 0);
  }
  // Pointer-rich mapped memory requires the CPU and GPU views to use the same
  // numeric address. Do not silently create an allocation that violates the
  // connection invariant on systems without identical host UVA aliases.
  if (result == CUDA_SUCCESS && mapped_device_pointer != address) {
    result = CUDA_ERROR_NOT_SUPPORTED;
  }
  if (result != CUDA_SUCCESS ||
      !lupine_record_server_allocation(
          address,
          {conn, storage_size, flags, lupine_server_allocation_kind::host})) {
    if (registered) {
      (void)cuMemHostUnregister(mapping);
    }
    munmap(mapping, storage_size);
    if (shared_fd >= 0) {
      close(shared_fd);
    }
    return result == CUDA_SUCCESS ? CUDA_ERROR_OUT_OF_MEMORY : result;
  }
  if (shared_fd >= 0) {
    lupine_shared_host_publish(address, storage_size, shared_fd);
  }
  *pointer = mapping;
  *device_pointer = mapped_device_pointer;
  return CUDA_SUCCESS;
#endif
}

CUresult lupine_server_host_alloc(conn_t *conn, void **pointer,
                                  CUdeviceptr *device_pointer, size_t bytes,
                                  unsigned int flags) {
#if defined(_WIN32)
  // cuMemHostRegister always maps into the driver's pinned aperture on WDDM, so
  // a caller-chosen host address can never be the device address. Reject
  // fixed-address requests (clearing outputs so callers never free the input
  // pointer), serve unhinted cuMemHostAlloc, and record it for disconnect
  // cleanup.
  if (*pointer != nullptr) {
    *pointer = nullptr;
    *device_pointer = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  *device_pointer = 0;
  CUresult result = cuMemHostAlloc(pointer, bytes, flags);
  if (result != CUDA_SUCCESS) {
    *pointer = nullptr;
    return result;
  }
  if ((flags & CU_MEMHOSTALLOC_DEVICEMAP) != 0) {
    CUdeviceptr mapped = 0;
    CUresult ptr_res = cuMemHostGetDevicePointer(&mapped, *pointer, 0);
    if (conn->va_size != 0 &&
        (ptr_res != CUDA_SUCCESS ||
         mapped != reinterpret_cast<uintptr_t>(*pointer))) {
      (void)cuMemFreeHost(*pointer);
      *pointer = nullptr;
      return CUDA_ERROR_NOT_SUPPORTED;
    }
    *device_pointer = ptr_res == CUDA_SUCCESS ? mapped : 0;
  }
  if (!lupine_record_server_allocation(
          reinterpret_cast<uintptr_t>(*pointer),
          {conn, bytes, flags, lupine_server_allocation_kind::host_alloc})) {
    (void)cuMemFreeHost(*pointer);
    *pointer = nullptr;
    *device_pointer = 0;
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  return CUDA_SUCCESS;
#else
  if (conn->va_size == 0 && *pointer == nullptr) {
    CUresult result = cuMemHostAlloc(pointer, bytes, flags);
    if (result == CUDA_SUCCESS && (flags & CU_MEMHOSTALLOC_DEVICEMAP) != 0 &&
        cuMemHostGetDevicePointer(device_pointer, *pointer, 0) !=
            CUDA_SUCCESS) {
      *device_pointer = 0;
    }
    return result;
  }
  unsigned int register_flags = CU_MEMHOSTREGISTER_DEVICEMAP;
  if ((flags & CU_MEMHOSTALLOC_PORTABLE) != 0) {
    register_flags |= CU_MEMHOSTREGISTER_PORTABLE;
  }
  return lupine_server_map_host_allocation(conn, pointer, device_pointer, bytes,
                                           flags, register_flags);
#endif
}

CUresult lupine_server_managed_alloc(conn_t *conn, CUdeviceptr *pointer,
                                     size_t bytes, unsigned int flags) {
  if (conn->va_size == 0) {
    return cuMemAllocManaged(pointer, bytes, flags);
  }
#if defined(_WIN32)
  CUresult windows_result = lupine_windows_managed_alloc(conn, pointer, bytes);
  if (windows_result != CUDA_SUCCESS) {
    return windows_result;
  }
  if (!lupine_record_server_allocation(
          *pointer,
          {conn, bytes, flags, lupine_server_allocation_kind::managed})) {
    (void)lupine_windows_managed_free(*pointer);
    *pointer = 0;
    return CUDA_ERROR_OUT_OF_MEMORY;
  }
  return CUDA_SUCCESS;
#elif !defined(__linux__)
  return CUDA_ERROR_NOT_SUPPORTED;
#else
  CUresult result = lupine_in_va_arena(
      conn, [&] { return cuMemAllocManaged(pointer, bytes, flags); });
  if (result != CUDA_SUCCESS) {
    return result;
  }
  uintptr_t address = *pointer;
  if (!lupine_va_contains(conn, address, bytes) ||
      !lupine_record_server_allocation(
          address,
          {conn, bytes, flags, lupine_server_allocation_kind::managed})) {
    (void)cuMemFree_v2(address);
    *pointer = 0;
    return CUDA_ERROR_NOT_SUPPORTED;
  }
  return CUDA_SUCCESS;
#endif
}

CUresult
lupine_free_server_allocation(uintptr_t address,
                              const lupine_server_allocation &allocation) {
  CUresult result = CUDA_SUCCESS;
  if (allocation.kind == lupine_server_allocation_kind::host) {
    result = cuMemHostUnregister(reinterpret_cast<void *>(address));
#if defined(__linux__)
    if (result == CUDA_SUCCESS &&
        munmap(reinterpret_cast<void *>(address), allocation.size) != 0) {
      result = CUDA_ERROR_UNKNOWN;
    }
    if (result == CUDA_SUCCESS) {
      lupine_shared_host_forget(address);
    }
#endif
  } else if (allocation.kind == lupine_server_allocation_kind::host_alloc) {
    result = cuMemFreeHost(reinterpret_cast<void *>(address));
  } else {
#if defined(_WIN32)
    result = lupine_windows_managed_free(address);
#else
    result = cuMemFree_v2(address);
#endif
  }
  return result;
}

// The native free runs unlocked: cuMemFree synchronizes the device, and other
// lanes' allocations must not wait behind it.
bool lupine_take_server_allocation(uintptr_t address,
                                   lupine_server_allocation_kind kind,
                                   lupine_server_allocation *allocation) {
  std::lock_guard<std::mutex> lock(lupine_server_state.mutex);
  auto &allocations = lupine_server_state.allocations;
  auto it = allocations.find(address);
  if (it == allocations.end() || it->second.kind != kind) {
    return false;
  }
  *allocation = it->second;
  allocations.erase(it);
  return true;
}

CUresult
lupine_release_server_allocation(uintptr_t address,
                                 const lupine_server_allocation &allocation) {
  CUresult result = lupine_free_server_allocation(address, allocation);
  if (result != CUDA_SUCCESS) {
    (void)lupine_record_server_allocation(address, allocation);
  }
  return result;
}

bool lupine_server_host_allocation_flags(void *pointer, unsigned int *flags) {
  std::lock_guard<std::mutex> lock(lupine_server_state.mutex);
  auto it = lupine_server_state.allocations.find(
      reinterpret_cast<uintptr_t>(pointer));
  if (it == lupine_server_state.allocations.end() ||
      (it->second.kind != lupine_server_allocation_kind::host &&
       it->second.kind != lupine_server_allocation_kind::host_alloc)) {
    return false;
  }
  *flags = it->second.flags;
  return true;
}

} // namespace

#if defined(__linux__)
extern "C" __attribute__((visibility("default"))) void *
mmap(void *address, size_t size, int protection, int flags, int fd,
     off_t offset) {
  conn_t *conn = lupine_server_va_connection;
  if (conn == nullptr || address != nullptr || fd != -1 ||
      protection != PROT_NONE || (flags & MAP_ANONYMOUS) == 0 ||
      (flags & MAP_STACK) != 0) {
    conn = nullptr;
  }
  return lupine_server_mmap(conn, address, size, LUPINE_SERVER_VA_ALIGNMENT,
                            protection, flags, fd, offset);
}

extern "C" __attribute__((visibility("default"))) void *
mmap64(void *address, size_t size, int protection, int flags, int fd,
       off64_t offset) {
  static_assert(sizeof(off_t) == sizeof(off64_t));
  return mmap(address, size, protection, flags, fd, static_cast<off_t>(offset));
}
#endif

#if defined(_WIN32)
// Returns one when the payload was consumed for a Windows device-backed arena
// range, zero for a CPU-accessible host mapping, and minus one on transport
// failure. CUDA copy errors are returned in `*cuda_error` after draining.
static int lupine_windows_read_managed_flush(conn_t *conn, void *pointer,
                                             size_t size,
                                             CUresult *cuda_error) {
  uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  std::shared_ptr<lupine_windows_flush_resources> resources;
  {
    std::lock_guard<std::mutex> lock(lupine_windows_vmm_mutex);
    auto it = lupine_windows_vmm.upper_bound(address);
    if (it != lupine_windows_vmm.begin()) {
      --it;
      if (size <= it->second.allocation_size && address >= it->first &&
          address - it->first <= it->second.allocation_size - size) {
        resources = it->second.flush_resources;
      }
    }
  }
  if (resources == nullptr) {
    return 0;
  }

  if (resources->read_and_copy(conn, static_cast<CUdeviceptr>(address), size,
                               cuda_error) < 0) {
    return -1;
  }
  return 1;
}
#endif

// Resolve the device alias here so the client does not need a second round
// trip for it.
int handle_cuMemHostAlloc(conn_t *conn) {
  void *pp = nullptr;
  size_t bytesize = 0;
  unsigned int flags = 0;
  int request_id = -1;
  if (rpc_read(conn, &pp, sizeof(pp)) < 0 ||
      rpc_read(conn, &bytesize, sizeof(bytesize)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUdeviceptr device_ptr = 0;
  CUresult result =
      lupine_server_host_alloc(conn, &pp, &device_ptr, bytesize, flags);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &pp, sizeof(pp)) < 0 ||
                 rpc_write(conn, &device_ptr, sizeof(device_ptr)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuMemHostGetFlags(conn_t *conn) {
  unsigned int flags = 0;
  void *p = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      rpc_read(conn, &p, sizeof(p)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result = lupine_server_host_allocation_flags(p, &flags)
                        ? CUDA_SUCCESS
                        : cuMemHostGetFlags(&flags, p);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &flags, sizeof(flags)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuMemFreeHost(conn_t *conn) {
  void *pointer = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &pointer, sizeof(pointer)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  lupine_server_allocation allocation;
  CUresult result =
      pointer == nullptr
          ? CUDA_SUCCESS
          : ((lupine_take_server_allocation(
                  address, lupine_server_allocation_kind::host, &allocation) ||
              lupine_take_server_allocation(
                  address, lupine_server_allocation_kind::host_alloc,
                  &allocation))
                 ? lupine_release_server_allocation(address, allocation)
                 : cuMemFreeHost(pointer));
  if (result == CUDA_SUCCESS) {
    lupine_dtoh_sync_contexts(conn);
  }
  // Copies into the memory have numbered their deliveries by now; the client
  // applies them before it unmaps its view.
  uint64_t delivered = lupine_dtoh_watermark(conn);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &delivered, sizeof(delivered)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuMemAllocManaged(conn_t *conn) {
  CUdeviceptr pointer = 0;
  size_t bytes = 0;
  unsigned int flags = 0;
  int request_id = -1;
  if (rpc_read(conn, &pointer, sizeof(pointer)) < 0 ||
      rpc_read(conn, &bytes, sizeof(bytes)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUresult result = lupine_server_managed_alloc(conn, &pointer, bytes, flags);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &pointer, sizeof(pointer)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuMemFree_v2(conn_t *conn) {
  CUdeviceptr pointer = 0;
  int request_id = -1;
  if (rpc_read(conn, &pointer, sizeof(pointer)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  lupine_server_allocation allocation;
  CUresult result;
  if (lupine_take_server_allocation(
          pointer, lupine_server_allocation_kind::managed, &allocation)) {
    result = lupine_release_server_allocation(pointer, allocation);
  } else {
    auto release = reinterpret_cast<decltype(&cuMemFree_v2)>(
        lupine_server_checkpoint_cuda_symbol("cuMemFree_v2"));
    result = release != nullptr ? release(pointer) : cuMemFree_v2(pointer);
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

void lupine_server_cleanup_identity_allocations(conn_t *conn) {
  // Extract under the lock so cuCtxSynchronize / cuMemUnmap / cuMemFreeHost run
  // unlocked without blocking other connections.
  std::vector<std::pair<uintptr_t, lupine_server_allocation>> owned;
  {
    std::lock_guard<std::mutex> lock(lupine_server_state.mutex);
    auto &allocations = lupine_server_state.allocations;
    for (auto it = allocations.begin(); it != allocations.end();) {
      if (it->second.conn != conn) {
        ++it;
        continue;
      }
      owned.emplace_back(it->first, it->second);
      it = allocations.erase(it);
    }
  }
#if defined(_WIN32)
  lupine_windows_teardown_resources(conn, nullptr, 0, false);
#endif
  for (const auto &entry : owned) {
    (void)lupine_free_server_allocation(entry.first, entry.second);
  }
}

int handle_cuGraphLaunch(conn_t *conn) {
  CUgraphExec exec = nullptr;
  CUstream stream = nullptr;
  if (rpc_read(conn, &exec, sizeof(exec)) < 0 ||
      rpc_read(conn, &stream, sizeof(stream)) < 0 || rpc_read_end(conn) < 0) {
    return -1;
  }
  lupine_dtoh_wait_for_room(conn);
  lupine_keep_async_error(conn, cuGraphLaunch(exec, stream));
  return 0;
}

// Context handlers. The staging bookkeeping they drive lives in
// cuda_server_memcpy.cpp, because it exists to own copy staging buffers.
extern "C" CUresult CUDAAPI cuCtxCreate_v2(CUcontext *context,
                                           unsigned int flags, CUdevice device);

static int lupine_handle_context_acquire(conn_t *conn, bool primary) {
  unsigned int flags = 0;
  CUdevice device = 0;
  int request_id = -1;
  if ((!primary && rpc_read(conn, &flags, sizeof(flags)) < 0) ||
      rpc_read(conn, &device, sizeof(device)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }
  CUcontext context = nullptr;
  lupine_server_begin_lifecycle_transaction(conn);
  lupine_monitoring_begin_context_create(device);
  CUresult result = primary ? cuDevicePrimaryCtxRetain(&context, device)
                            : cuCtxCreate_v2(&context, flags, device);
#if defined(_WIN32)
  if (primary && result == CUDA_SUCCESS) {
    lupine_windows_note_primary_ctx_retain(device, context);
  }
#endif
  lupine_monitoring_end_context_create(result == CUDA_SUCCESS);
  lupine_server_note_context(conn, context, result, primary ? device : -1);
  lupine_server_end_lifecycle_transaction(conn);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &context, sizeof(context)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuCtxCreate_v2(conn_t *conn) {
  return lupine_handle_context_acquire(conn, false);
}

// The first event is the caller's allocation; later creations are speculative.
// A failure stops the batch. If the first creation failed, report it without
// modifying the caller's output; otherwise hand out only real, created events.
int handle_lupineEventCreateBatch(conn_t *conn) {
  constexpr uint32_t kBatchSize = 32;
  CUcontext context = nullptr;
  unsigned int flags = 0;
  if (rpc_read(conn, &context, sizeof(context)) < 0 ||
      rpc_read(conn, &flags, sizeof(flags)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }
  CUevent events[kBatchSize];
  CUdevice device = -1;
  uint32_t count = 0;
  CUresult result = cuCtxPushCurrent(context);
  if (result == CUDA_SUCCESS) {
    result = cuCtxGetDevice(&device);
    if (result == CUDA_SUCCESS) {
      for (; count < kBatchSize; ++count) {
        result = cuEventCreate(&events[count], flags);
        if (result != CUDA_SUCCESS) {
          break;
        }
      }
    }
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }
  if (count != 0) {
    result = CUDA_SUCCESS;
  }
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write(conn, &device, sizeof(device)) < 0 ||
                 rpc_write(conn, &count, sizeof(count)) < 0 ||
                 (count > 0 &&
                  rpc_write(conn, events, count * sizeof(*events)) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

// Creates the client's stream pool under the context it names in one round
// trip: kStreamPoolPerPriority streams at each usable priority from the least
// downward, capped at kStreamPoolMaxPriorities, in torch's c10 creation order
// (stream-major, priority-minor), all CU_STREAM_NON_BLOCKING. Creation stops
// at the first failure; the streams already created are still returned.
int handle_lupineStreamPoolInit(conn_t *conn) {
  constexpr uint32_t kStreamPoolPerPriority = 32;
  constexpr uint32_t kStreamPoolMaxPriorities = 4;
  CUcontext context = nullptr;
  if (rpc_read(conn, &context, sizeof(context)) < 0) {
    return -1;
  }
  int request_id = rpc_read_end(conn);
  if (request_id < 0) {
    return -1;
  }

  CUstream streams[kStreamPoolPerPriority * kStreamPoolMaxPriorities];
  uint32_t created = 0;
  uint32_t priorities = 0;
  int least = 0;
  int greatest = 0;
  if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
    priorities = 1;
    if (cuCtxGetStreamPriorityRange(&least, &greatest) == CUDA_SUCCESS) {
      priorities =
          std::min<uint32_t>(kStreamPoolMaxPriorities,
                             static_cast<uint32_t>(least - greatest) + 1);
    }
    for (; created < kStreamPoolPerPriority * priorities; ++created) {
      int priority = least - static_cast<int>(created % priorities);
      if (cuStreamCreateWithPriority(&streams[created], CU_STREAM_NON_BLOCKING,
                                     priority) != CUDA_SUCCESS) {
        break;
      }
    }
    CUcontext popped = nullptr;
    cuCtxPopCurrent(&popped);
  }

  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &created, sizeof(created)) < 0 ||
                 rpc_write(conn, &priorities, sizeof(priorities)) < 0 ||
                 rpc_write(conn, &least, sizeof(least)) < 0 ||
                 (created > 0 &&
                  rpc_write(conn, streams, created * sizeof(*streams)) < 0) ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

int handle_cuDevicePrimaryCtxRetain(conn_t *conn) {
  return lupine_handle_context_acquire(conn, true);
}

static int handle_cuDevicePrimaryCtxTeardown(conn_t *conn, bool reset) {
  CUdevice device = 0;
  int request_id = -1;
  if (rpc_read(conn, &device, sizeof(device)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  lupine_server_begin_lifecycle_transaction(conn);
  lupine_server_prepare_primary_context(conn, device);
#if defined(_WIN32)
  lupine_windows_prepare_primary_ctx_teardown(device, reset);
#endif
  CUresult result = reset ? cuDevicePrimaryCtxReset_v2(device)
                          : cuDevicePrimaryCtxRelease_v2(device);
#if defined(_WIN32)
  lupine_windows_finish_primary_ctx_teardown(device, reset, result);
#endif
  lupine_server_finish_primary_context(conn, device, reset, result);
  lupine_server_end_lifecycle_transaction(conn);
  return lupine_write_lifecycle_response(conn, request_id, result);
}

int handle_cuDevicePrimaryCtxRelease_v2(conn_t *conn) {
  return handle_cuDevicePrimaryCtxTeardown(conn, false);
}

int handle_cuDevicePrimaryCtxReset_v2(conn_t *conn) {
  return handle_cuDevicePrimaryCtxTeardown(conn, true);
}

int handle_cuCtxAttach(conn_t *conn) {
  unsigned int flags = 0;
  int request_id = -1;
  if (rpc_read(conn, &flags, sizeof(flags)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  CUcontext context = nullptr;
  lupine_server_begin_lifecycle_transaction(conn);
  CUresult result = cuCtxAttach(&context, flags);
  lupine_server_end_lifecycle_transaction(conn);
  return rpc_write_start_response(conn, request_id) < 0 ||
                 rpc_write(conn, &context, sizeof(context)) < 0 ||
                 rpc_write(conn, &result, sizeof(result)) < 0 ||
                 rpc_write_end(conn) < 0
             ? -1
             : 0;
}

static int handle_cuCtxTeardown(conn_t *conn, bool detach) {
  CUcontext context = nullptr;
  int request_id = -1;
  if (rpc_read(conn, &context, sizeof(context)) < 0 ||
      (request_id = rpc_read_end(conn)) < 0) {
    return -1;
  }

  lupine_server_begin_lifecycle_transaction(conn);
  lupine_server_prepare_context_destroy(conn, context);
#if defined(_WIN32)
  if (!detach && context != nullptr) {
    lupine_windows_teardown_resources(nullptr, context, 0, false);
  }
#endif
  CUresult result = detach ? cuCtxDetach(context) : cuCtxDestroy_v2(context);
  unsigned int version = 0;
  bool forget_context = !detach || result != CUDA_SUCCESS ||
                        cuCtxGetApiVersion(context, &version) != CUDA_SUCCESS;
#if defined(_WIN32)
  if (forget_context && context != nullptr) {
    lupine_windows_teardown_resources(nullptr, context, 0, false);
  }
#endif
  lupine_server_finish_context_teardown(conn, context, forget_context);
  lupine_server_end_lifecycle_transaction(conn);
  return lupine_write_lifecycle_response(conn, request_id, result);
}

int handle_cuCtxDestroy_v2(conn_t *conn) {
  return handle_cuCtxTeardown(conn, false);
}

int handle_cuCtxDetach(conn_t *conn) {
  return handle_cuCtxTeardown(conn, true);
}
