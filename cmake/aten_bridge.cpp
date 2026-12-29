// A C ABI over PyTorch's packaged CUDA operators: any of them, called by name
// through PyTorch's own dispatcher. No GPU kernels. See wire.h.
#include "wire.h"

#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/CUDAHooksInterface.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/version.h>

#include <algorithm>
#include <mutex>
#include <unordered_map>

namespace allocator = c10::cuda::CUDACachingAllocator;
using namespace lupine_torch;

namespace {

thread_local std::string error;

template <class F> int guarded(F work) {
  try {
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    work();
    return error_none;
  } catch (const c10::Error &e) {
    error = e.what_without_backtrace();
    if (dynamic_cast<const c10::OutOfMemoryError *>(&e))
      return error_memory;
    if (dynamic_cast<const c10::IndexError *>(&e))
      return error_index;
    if (dynamic_cast<const c10::ValueError *>(&e))
      return error_value;
    if (dynamic_cast<const c10::TypeError *>(&e))
      return error_type;
    if (dynamic_cast<const c10::NotImplementedError *>(&e))
      return error_unimplemented;
    if (dynamic_cast<const c10::LinAlgError *>(&e))
      return error_linalg;
    return error_other;
  } catch (const std::exception &e) {
    error = e.what();
    return error_other;
  }
}

// The generators the host has made, after the default one.
struct {
  std::mutex mutex;
  std::unordered_map<int64_t, at::Generator> all;
  int64_t last = 0;

  at::Generator get(int64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    return id == 0 ? at::detail::getCUDAHooks().getDefaultGenerator(0)
                   : all.at(id);
  }
  int64_t add() {
    std::lock_guard<std::mutex> lock(mutex);
    all.emplace(++last, at::detail::getCUDAHooks().getNewGenerator(0));
    return last;
  }
  void remove(int64_t id) {
    std::lock_guard<std::mutex> lock(mutex);
    all.erase(id);
  }
} generators;

c10::Storage borrow(const storage_ref &ref) {
  c10::Device device =
      ref.on_device ? c10::Device(at::kCUDA, 0) : c10::Device(at::kCPU);
  return c10::Storage(c10::Storage::use_byte_size_t(), ref.nbytes,
                      at::DataPtr(ref.data, device),
                      ref.on_device ? allocator::get()
                                    : c10::GetAllocator(at::kCPU),
                      /*resizable=*/true);
}

// Takes a storage's memory for the host to free. The host copies a CPU one's
// before this thread's next call.
void *take(const c10::Storage &storage,
           std::vector<c10::Storage> &cpu_results) {
  if (storage.device().is_cpu()) {
    cpu_results.push_back(storage);
    return storage.mutable_data();
  }
  at::DataPtr data = storage.set_data_ptr(
      at::DataPtr(storage.mutable_data(), storage.device()));
  TORCH_CHECK_NOT_IMPLEMENTED(
      data.get() == nullptr ||
          (data.get() == data.get_context() &&
           data.get_deleter() == allocator::get()->raw_deleter()),
      "lupine: an operator returned memory that isn't its own");
  return data.release_context();
}

// PyTorch's settings are for the whole process and not synchronized, so other
// threads' operators only see a write when the user changes one.
void use_settings(reader &in) {
  static std::mutex mutex;
  std::lock_guard<std::mutex> lock(mutex);
  static settings current;
  auto wanted = in.get<settings>(); // reads PyTorch's before in's
  static_assert(std::has_unique_object_representations_v<settings>);
  if (std::memcmp(&current, &wanted, sizeof(settings)) != 0) {
    wanted.apply();
    current = wanted;
  }
}

void call(reader in, writer &reply) {
  use_settings(in);
  std::vector<c10::Storage> storages(in.get<int64_t>());
  for (c10::Storage &storage : storages) {
    storage = borrow(in.get<storage_ref>());
  }
  thread_local std::vector<c10::Storage> cpu_results;
  cpu_results.clear();
  const size_t borrowed = storages.size();
  std::vector<void *> before;
  for (const c10::Storage &storage : storages) {
    before.push_back(storage.mutable_data());
  }

  std::string name = in.text(), overload = in.text();
  c10::OperatorHandle op = c10::Dispatcher::singleton().findSchemaOrThrow(
      name.c_str(), overload.c_str());

  std::vector<at::Tensor> tensors;
  writer out;
  value_codec codec;
  codec.get_tensor = [&]() -> at::Tensor {
    if (!in.get<bool>()) {
      return {};
    }
    tensor_ref ref(in);
    const c10::Storage &storage = storages[ref.storage];
    tensors.push_back(ref.over(storage, storage.device().is_cpu()
                                            ? c10::DispatchKey::CPU
                                            : c10::DispatchKey::CUDA));
    return tensors.back();
  };
  codec.get_generator = [&] { return generators.get(in.get<int64_t>()); };
  // Undefined, an argument, or something new.
  codec.put_tensor = [&](const at::Tensor &t) {
    if (!t.defined()) {
      out.put<int64_t>(-1);
      return;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
      if (tensors[i].is_same(t)) {
        out.put<int64_t>(i);
        return;
      }
    }
    TORCH_CHECK_NOT_IMPLEMENTED(t.layout() == at::kStrided && !t.is_nested() &&
                                    !t.is_quantized(),
                                "lupine: ", name, " returned a ", t.toString());
    auto found = std::find_if(storages.begin(), storages.end(),
                              [&](const c10::Storage &storage) {
                                return storage.is_alias_of(t.storage());
                              });
    int64_t storage = found - storages.begin();
    if (found == storages.end()) {
      storages.push_back(t.storage());
    }
    out.put<int64_t>(tensors.size());
    tensor_ref(t, storage).write(out);
  };

  torch::jit::Stack stack(in.get<int64_t>());
  for (c10::IValue &argument : stack) {
    argument = codec.get(in, at::kCUDA);
  }
  {
    // Autograd is the host's.
    at::AutoDispatchBelowADInplaceOrView guard;
    op.callBoxed(stack);
  }
  for (const at::Tensor &t : tensors) {
    out.put(t.storage_offset());
    out.put(t.sizes());
    out.put(t.strides());
  }
  out.put<int64_t>(stack.size());
  for (const c10::IValue &result : stack) {
    codec.put(out, result);
  }

  reply.put<int64_t>(storages.size());
  for (size_t i = 0; i < storages.size(); ++i) {
    const c10::Storage &storage = storages[i];
    bool is_new = i >= borrowed || storage.mutable_data() != before[i];
    int64_t nbytes = storage.nbytes();
    reply.put(is_new);
    reply.put(storage_ref{is_new ? take(storage, cpu_results) : before[i],
                          nbytes, !storage.device().is_cpu()});
  }
  reply.data += out.data;
}

} // namespace

extern "C" {

const char *lupine_aten_error() { return error.c_str(); }

const char *lupine_aten_torch_version() { return TORCH_VERSION; }

int lupine_aten_call(const void *request, int64_t, const void **reply,
                     int64_t *reply_size) {
  thread_local writer out;
  return guarded([&] {
    out.data.clear();
    call(reader{static_cast<const char *>(request)}, out);
    *reply = out.data.data();
    *reply_size = out.data.size();
  });
}

int lupine_aten_has_kernel(const char *name, const char *overload) {
  auto op = c10::Dispatcher::singleton().findSchema({name, overload});
  return op.has_value() && op->hasKernelForDispatchKey(c10::DispatchKey::CUDA);
}

int lupine_aten_alloc(int64_t size, void **pointer) {
  return guarded([&] { *pointer = allocator::raw_alloc(size); });
}

int lupine_aten_free(void *pointer) {
  return guarded([&] { allocator::raw_delete(pointer); });
}

int lupine_aten_synchronize() {
  return guarded([] { at::detail::getCUDAHooks().deviceSynchronize(0); });
}

int lupine_aten_generator(int64_t id, int action, uint64_t *value) {
  return guarded([&] {
    if (action == generator_new) {
      *value = generators.add();
      return;
    }
    if (action == generator_delete) {
      generators.remove(id);
      return;
    }
    at::Generator g = generators.get(id);
    std::lock_guard<std::mutex> lock(g.mutex());
    switch (action) {
    case generator_get_seed:
      *value = g.current_seed();
      break;
    case generator_set_seed:
      g.set_current_seed(*value);
      break;
    case generator_random_seed:
      *value = g.seed();
      break;
    case generator_get_offset:
      *value = g.get_offset();
      break;
    case generator_set_offset:
      g.set_offset(*value);
      break;
    }
  });
}

// name, and values: compute capability's major and minor, processors and
// memory.
int lupine_aten_device(char *name, int64_t name_size, int64_t *values) {
  return guarded([&] {
    cudaDeviceProp properties;
    TORCH_CHECK(cudaGetDeviceProperties(&properties, 0) == cudaSuccess,
                "lupine: cannot query the GPU");
    std::strncpy(name, properties.name, name_size);
    values[0] = properties.major;
    values[1] = properties.minor;
    values[2] = properties.multiProcessorCount;
    values[3] = properties.totalGlobalMem;
  });
}

int lupine_aten_free_memory(int64_t *value) {
  return guarded([&] {
    size_t free = 0, total = 0;
    TORCH_CHECK(cudaMemGetInfo(&free, &total) == cudaSuccess,
                "lupine: cannot query the GPU's memory");
    *value = free;
  });
}

// The allocator's allocated and reserved bytes, each current then peak.
int lupine_aten_memory(int64_t *values) {
  return guarded([&] {
    auto stats = allocator::getDeviceStats(0);
    values[0] = stats.allocated_bytes[0].current;
    values[1] = stats.allocated_bytes[0].peak;
    values[2] = stats.reserved_bytes[0].current;
    values[3] = stats.reserved_bytes[0].peak;
  });
}

int lupine_aten_empty_cache() {
  return guarded([] { allocator::emptyCache(); });
}

int lupine_aten_reset_peak_memory() {
  return guarded([] { allocator::resetPeakStats(0); });
}
}
