// PyTorch's device on the host. Its storages are CUDA memory, from the packaged
// CUDA operators' own allocator, and an operator runs in those (wire.h), which
// know how it promotes types, resizes outputs and so on. This file adds what
// PyTorch asks of a device: the guard, hooks and generator, and the operators
// that only touch a tensor's metadata.
#include "backend.h"
#include "wire.h"

#include <ATen/ATen.h>
#include <ATen/EmptyTensor.h>
#include <ATen/autocast_mode.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/detail/PrivateUse1HooksInterface.h>
#include <ATen/native/DispatchStub.h>
#include <ATen/native/ResizeCommon.h>
#include <ATen/native/TensorFactories.h>
#include <ATen/native/transformers/attention.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <ATen/ops/_reshape_alias_native.h>
#include <ATen/ops/as_strided_native.h>
#include <ATen/ops/unfold_native.h>
#include <ATen/ops/view_as_complex_native.h>
#include <ATen/ops/view_as_real_native.h>
#include <ATen/ops/view_native.h>
#include <c10/core/Allocator.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/GeneratorImpl.h>
#include <c10/core/impl/DeviceGuardImplInterface.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

namespace lupine_torch {

namespace {

c10::DeviceType g_device_type = c10::DeviceType::PrivateUse1;
int g_device_count = 0;
aten_api g_api;
// Null once Python is exiting, when the operators may already be gone.
std::atomic<int (*)(void *)> g_free{nullptr};
thread_local c10::DeviceIndex t_current_device = 0;
// The device new storages are placed on while an empty() call runs.
thread_local c10::Device t_alloc_device(c10::DeviceType::PrivateUse1, 0);

bool is_ours_type(c10::DeviceType type) {
  return type == c10::DeviceType::PrivateUse1;
}

c10::DispatchKey key_for(c10::DeviceType) {
  return c10::DispatchKey::PrivateUse1;
}

void check(int status) {
  if (status == error_none) {
    return;
  }
  std::string message = g_api.error();
  TORCH_CHECK_WITH(OutOfMemoryError, status != error_memory, message);
  TORCH_CHECK_INDEX(status != error_index, message);
  TORCH_CHECK_VALUE(status != error_value, message);
  TORCH_CHECK_TYPE(status != error_type, message);
  TORCH_CHECK_NOT_IMPLEMENTED(status != error_unimplemented, message);
  TORCH_CHECK_LINALG(status != error_linalg, message);
  TORCH_CHECK(false, message);
}

void synchronize() {
  if (g_free.load() != nullptr) {
    check(g_api.synchronize());
  }
}

void free_memory(void *pointer) {
  if (auto free = g_free.load()) {
    free(pointer);
  }
}

at::DataPtr own(void *pointer) {
  return {pointer, pointer, &free_memory, c10::Device(g_device_type, 0)};
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

struct generator_impl;
int64_t generator_id(const at::Generator &generator);

torch::jit::Stack invoke(const c10::OperatorName &op,
                         at::ArrayRef<c10::IValue> arguments);

struct lupine_allocator final : at::Allocator {
  at::DataPtr allocate(size_t size) override {
    void *pointer = nullptr;
    if (size != 0) {
      check(g_api.alloc(size, &pointer));
    }
    return own(pointer);
  }
  at::DeleterFnPtr raw_deleter() const override { return &free_memory; }
  void copy_data(void *target, const void *source,
                 std::size_t size) const override {
    auto bytes = [&](void *data) {
      tensor_ref ref(at::empty({0}, at::kByte), 0);
      ref.sizes = {static_cast<int64_t>(size)};
      return ref.over(
          c10::Storage(c10::Storage::use_byte_size_t(), size,
                       at::DataPtr(data, c10::Device(g_device_type, 0))),
          c10::DispatchKey::PrivateUse1);
    };
    invoke({"aten::copy_", ""},
           {bytes(target), bytes(const_cast<void *>(source)), false});
  }
};

lupine_allocator g_allocator;

void resize_storage(const c10::Storage &storage, size_t nbytes) {
  at::DataPtr data = g_allocator.allocate(nbytes);
  if (size_t kept = std::min(nbytes, storage.nbytes())) {
    g_allocator.copy_data(data.get(), storage.data(), kept);
  }
  storage.set_data_ptr_noswap(std::move(data));
  storage.set_nbytes(nbytes);
}

// Runs an operator in the packaged ones, and returns its results.
torch::jit::Stack invoke(const c10::OperatorName &op,
                         at::ArrayRef<c10::IValue> arguments) {
  std::vector<c10::Storage> storages;
  std::vector<at::Tensor> tensors;
  writer body;
  value_codec codec;
  std::function<void(const at::Tensor &)> put_strided;
  codec.put_tensor = [&](const at::Tensor &t) {
    body.put(t.defined());
    if (!t.defined()) {
      return;
    }
    if (t._is_zerotensor()) {
      put_strided(at::zeros(t.sizes(), t.options()));
    } else {
      put_strided(t);
    }
  };
  put_strided = [&](const at::Tensor &t) {
    TORCH_CHECK_NOT_IMPLEMENTED(
        t.layout() == at::kStrided &&
            (t.device().is_cpu() || is_ours_type(t.device().type())),
        "lupine: ", op, " got a ", t.layout(), " tensor on ", t.device());
    auto found = std::find_if(storages.begin(), storages.end(),
                              [&](const c10::Storage &storage) {
                                return storage.is_alias_of(t.storage());
                              });
    int64_t storage = found - storages.begin();
    if (found == storages.end()) {
      storages.push_back(t.storage());
    }
    tensors.push_back(t);
    tensor_ref(t, storage).write(body);
  };
  codec.put_generator = [&](const at::Generator &generator) {
    body.put(generator_id(generator));
  };
  body.put(op.name);
  body.put(op.overload_name);
  body.put<int64_t>(arguments.size());
  for (const c10::IValue &argument : arguments) {
    codec.put(body, argument);
  }

  writer request;
  request.put(settings{});
  request.put<int64_t>(storages.size());
  for (const c10::Storage &storage : storages) {
    request.put(storage_ref{const_cast<void *>(storage.data()),
                            static_cast<int64_t>(storage.nbytes()),
                            !storage.device().is_cpu()});
  }
  request.data += body.data;

  const void *reply = nullptr;
  int64_t reply_size = 0;
  check(g_api.call(request.data.data(), request.data.size(), &reply,
                   &reply_size));

  reader in{static_cast<const char *>(reply)};
  const size_t borrowed = storages.size();
  storages.resize(in.get<int64_t>());
  for (size_t i = 0; i < storages.size(); ++i) {
    bool is_new = in.get<bool>();
    storage_ref ref = in.get<storage_ref>();
    if (is_new && !ref.on_device) {
      at::Tensor bytes = at::empty({ref.nbytes}, at::kByte);
      std::memcpy(bytes.mutable_data_ptr(), ref.data, ref.nbytes);
      storages[i] = bytes.storage();
    } else if (i >= borrowed) {
      storages[i] = c10::Storage(c10::Storage::use_byte_size_t(), ref.nbytes,
                                 own(ref.data), &g_allocator,
                                 /*resizable=*/true);
    } else if (is_new) {
      storages[i].set_data_ptr_noswap(own(ref.data));
      storages[i].set_nbytes(ref.nbytes);
    }
  }
  codec.get_tensor = [&]() -> at::Tensor {
    auto number = in.get<int64_t>();
    if (number < 0) {
      return {};
    }
    if (static_cast<size_t>(number) < tensors.size()) {
      return tensors[number];
    }
    tensor_ref ref(in);
    const c10::Storage &storage = storages[ref.storage];
    return ref.over(storage, storage.device().is_cpu()
                                 ? c10::DispatchKey::CPU
                                 : c10::DispatchKey::PrivateUse1);
  };
  for (const at::Tensor &t : tensors) {
    auto offset = in.get<int64_t>();
    auto sizes = in.ints(), strides = in.ints();
    if (t.sizes() != sizes || t.strides() != strides ||
        t.storage_offset() != offset) {
      t.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides, offset);
    }
  }
  torch::jit::Stack results(in.get<int64_t>());
  for (c10::IValue &result : results) {
    result = codec.get(in, g_device_type);
  }
  return results;
}

void run_operator(const c10::OperatorHandle &op, torch::jit::Stack *stack) {
  size_t count = op.schema().arguments().size();
  auto results = invoke(op.operator_name(), torch::jit::last(*stack, count));
  torch::jit::drop(*stack, count);
  stack->insert(stack->end(), results.begin(), results.end());
}

// Between the device and the CPU, or within the device, in any dtypes.
at::Tensor _copy_from(const at::Tensor &self, const at::Tensor &target, bool) {
  invoke({"aten::copy_", ""}, {target, self, false});
  return target;
}

at::Tensor _copy_from_and_resize(const at::Tensor &self,
                                 const at::Tensor &target) {
  return lupine_torch::_copy_from(self, target.resize_(self.sizes()), false);
}

// Storage growth, by the operators below.
void ensure_storage(const at::Tensor &t) {
  size_t needed = at::detail::computeStorageNbytes(
      t.sizes(), t.strides(), t.element_size(), t.storage_offset());
  if (needed > t.storage().nbytes()) {
    resize_storage(t.storage(), needed);
  }
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

c10::DeviceIndex checked_device_index(c10::DeviceIndex index) {
  TORCH_CHECK(index >= 0 && index < g_device_count, "lupine: invalid device ",
              index);
  return index;
}

c10::DeviceIndex resolve_device_index(c10::DeviceIndex index) {
  return checked_device_index(index == -1 ? t_current_device : index);
}

c10::DeviceIndex resolve_index(const std::optional<c10::Device> &device) {
  c10::Device d = c10::device_or_default(device);
  TORCH_CHECK(is_ours_type(d.type()), "lupine: expected a ", g_device_type,
              " device, got ", d);
  return checked_device_index(d.has_index() ? d.index() : t_current_device);
}

// Whether new memory has a set value.
bool fills_memory() {
  return at::globalContext().deterministicAlgorithms() &&
         at::globalContext().deterministicFillUninitializedMemory();
}

at::Tensor filled(at::Tensor t) {
  if (fills_memory()) {
    at::native::fill_empty_deterministic_(t);
  }
  return t;
}

at::Tensor empty_memory_format(c10::IntArrayRef size,
                               std::optional<c10::ScalarType> dtype,
                               std::optional<c10::Layout> layout,
                               std::optional<c10::Device> device,
                               std::optional<bool> pin_memory,
                               std::optional<c10::MemoryFormat> memory_format) {
  TORCH_CHECK(c10::layout_or_default(layout) == c10::Layout::Strided,
              "lupine: only strided tensors are supported");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory),
              "lupine: pinned memory is a host allocation");
  c10::Device d = c10::device_or_default(device);
  t_alloc_device = c10::Device(d.type(), resolve_index(device));
  return filled(at::detail::empty_generic(
      size, &g_allocator, c10::DispatchKeySet(key_for(d.type())),
      c10::dtype_or_default(dtype), memory_format));
}

// Forward-mode gradients that are zero: PyTorch checks for the dispatch key,
// and never reads the storage.
at::Tensor _efficientzerotensor(c10::IntArrayRef size,
                                std::optional<c10::ScalarType> dtype,
                                std::optional<c10::Layout>,
                                std::optional<c10::Device> device,
                                std::optional<bool>) {
  resolve_index(device);
  at::Tensor result = at::detail::empty_generic(
      {0}, &g_allocator,
      c10::DispatchKeySet(
          {key_for(g_device_type), c10::DispatchKey::ZeroTensor}),
      c10::dtype_or_default(dtype), std::nullopt);
  result.unsafeGetTensorImpl()->set_sizes_contiguous(size);
  return result;
}

at::Tensor empty_strided(c10::IntArrayRef size, c10::IntArrayRef stride,
                         std::optional<c10::ScalarType> dtype,
                         std::optional<c10::Layout> layout,
                         std::optional<c10::Device> device,
                         std::optional<bool> pin_memory) {
  TORCH_CHECK(c10::layout_or_default(layout) == c10::Layout::Strided,
              "lupine: only strided tensors are supported");
  TORCH_CHECK(!c10::pinned_memory_or_default(pin_memory),
              "lupine: pinned memory is a host allocation");
  c10::Device d = c10::device_or_default(device);
  t_alloc_device = c10::Device(d.type(), resolve_index(device));
  return filled(at::detail::empty_strided_generic(
      size, stride, &g_allocator, c10::DispatchKeySet(key_for(d.type())),
      c10::dtype_or_default(dtype)));
}

at::Tensor as_strided(const at::Tensor &self, c10::SymIntArrayRef size,
                      c10::SymIntArrayRef stride,
                      std::optional<c10::SymInt> storage_offset) {
  std::optional<int64_t> offset;
  if (storage_offset.has_value()) {
    offset = storage_offset->expect_int();
  }
  return at::native::as_strided_tensorimpl(self, C10_AS_INTARRAYREF_SLOW(size),
                                           C10_AS_INTARRAYREF_SLOW(stride),
                                           offset);
}

at::Tensor view(const at::Tensor &self, c10::SymIntArrayRef size) {
  return at::native::view(self, C10_AS_INTARRAYREF_SLOW(size));
}

at::Tensor _reshape_alias(const at::Tensor &self, c10::SymIntArrayRef size,
                          c10::SymIntArrayRef stride) {
  return at::native::_reshape_alias(self, C10_AS_INTARRAYREF_SLOW(size),
                                    C10_AS_INTARRAYREF_SLOW(stride));
}

at::Tensor unfold(const at::Tensor &self, int64_t dimension, int64_t size,
                  int64_t step) {
  return at::native::unfold(self, dimension, size, step);
}

at::Tensor view_as_real(const at::Tensor &self) {
  return at::native::view_as_real(self);
}

at::Tensor view_as_complex(const at::Tensor &self) {
  return at::native::view_as_complex(self);
}

const at::Tensor &resize_(const at::Tensor &self, c10::SymIntArrayRef size,
                          std::optional<c10::MemoryFormat> memory_format) {
  c10::TensorImpl *impl = self.unsafeGetTensorImpl();
  if (self.sym_sizes() != size) {
    impl->set_sizes_contiguous(C10_AS_INTARRAYREF_SLOW(size));
    auto old_nbytes = static_cast<int64_t>(self.storage().nbytes());
    ensure_storage(self);
    if (fills_memory()) {
      at::native::fill_resize_deterministic_(self, old_nbytes);
    }
  }
  if (memory_format.has_value()) {
    impl->empty_tensor_restride(*memory_format);
  }
  return self;
}

at::Tensor &set_storage(at::Tensor &self, c10::Storage storage,
                        int64_t storage_offset, c10::IntArrayRef size,
                        c10::IntArrayRef stride) {
  TORCH_CHECK(self.device() == storage.device(),
              "lupine: cannot set the storage of a tensor on ", self.device(),
              " to one on ", storage.device());
  c10::TensorImpl *impl = self.unsafeGetTensorImpl();
  impl->set_storage_keep_dtype(std::move(storage));
  if (stride.empty()) {
    std::vector<int64_t> contiguous(size.size(), 1);
    for (int64_t i = static_cast<int64_t>(size.size()) - 2; i >= 0; --i) {
      contiguous[i] = contiguous[i + 1] * std::max<int64_t>(size[i + 1], 1);
    }
    impl->set_sizes_and_strides(size, contiguous, storage_offset);
  } else {
    impl->set_sizes_and_strides(size, stride, storage_offset);
  }
  ensure_storage(self);
  return self;
}

at::Tensor &set_source_Storage(at::Tensor &self, c10::Storage storage) {
  int64_t numel = static_cast<int64_t>(storage.nbytes() / self.element_size());
  return set_storage(self, std::move(storage), 0, {numel}, {});
}

at::Tensor &set_source_Tensor(at::Tensor &self, const at::Tensor &source) {
  TORCH_CHECK(self.dtype() == source.dtype(), "Could not set tensor of type ",
              source.dtype(), " to a tensor of type ", self.dtype());
  return set_storage(self, source.storage(), source.storage_offset(),
                     source.sizes(), source.strides());
}

at::Tensor &set_(at::Tensor &self) {
  t_alloc_device = self.device();
  c10::Storage storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), 0, &g_allocator,
      /*resizable=*/true));
  return set_storage(self, std::move(storage), 0, {0}, {});
}

at::Tensor _pin_memory(const at::Tensor &self, std::optional<c10::Device>) {
  return self.clone();
}

bool _has_compatible_shallow_copy_type(const at::Tensor &, const at::Tensor &) {
  return true;
}

// The attention kernel CUDA would choose. PyTorch runs flash attention only on
// CUDA itself, and has other devices override the operators below instead.
int64_t sdp_choice(const at::Tensor &query, const at::Tensor &key,
                   const at::Tensor &value,
                   const std::optional<at::Tensor> &attn_mask, double dropout_p,
                   bool is_causal, std::optional<double> scale,
                   bool enable_gqa) {
  auto choice = invoke({"aten::_fused_sdp_choice", ""},
                       {query, key, value, attn_mask, dropout_p, is_causal,
                        scale, enable_gqa})[0]
                    .toInt();
  return choice == static_cast<int64_t>(at::SDPBackend::flash_attention)
             ? static_cast<int64_t>(at::SDPBackend::overrideable)
             : choice;
}

// Flash attention takes heads of a multiple of 8, so PyTorch pads them, which
// must not change the scale.
int64_t pad_heads(torch::jit::Stack &arguments, at::ArrayRef<size_t> tensors,
                  c10::IValue &scale) {
  int64_t head = arguments[tensors[0]].toTensor().size(-1);
  if (scale.isNone()) {
    scale = 1 / std::sqrt(static_cast<double>(head));
  }
  if (head % 8 != 0) {
    for (size_t i : tensors) {
      arguments[i] = at::pad(arguments[i].toTensor(), {0, 8 - head % 8});
    }
  }
  return head;
}

// Flash attention, which takes no mask (attn_bias).
void run_attention(const c10::OperatorHandle &, torch::jit::Stack *stack) {
  auto a = torch::jit::pop(*stack, 8);
  int64_t head = pad_heads(a, {0, 1, 2}, a[7]);
  auto results = invoke({"aten::_scaled_dot_product_flash_attention", ""},
                        {a[0], a[1], a[2], a[4], a[5], a[6], a[7]});
  results[0] = results[0].toTensor().narrow(-1, 0, head);
  stack->insert(stack->end(), results.begin(), results.end());
}

void run_attention_backward(const c10::OperatorHandle &,
                            torch::jit::Stack *stack) {
  auto a = torch::jit::pop(*stack, 17);
  // The gradient, query, key, value and output.
  int64_t head = pad_heads(a, {0, 1, 2, 3, 6}, a[16]);
  auto results =
      invoke({"aten::_scaled_dot_product_flash_attention_backward", ""},
             {a[0], a[1], a[2], a[3], a[6], a[7], a[8], a[9], a[10], a[11],
              a[12], a[13], a[14], a[15], a[16]});
  for (c10::IValue &gradient : results) {
    if (gradient.toTensor().defined()) {
      gradient = gradient.toTensor().narrow(-1, 0, head);
    }
  }
  stack->insert(stack->end(), results.begin(), results.end());
  stack->emplace_back(at::Tensor());
}

// ---------------------------------------------------------------------------
// Device guard, hooks, generator
// ---------------------------------------------------------------------------

struct guard_impl final : c10::impl::DeviceGuardImplInterface {
  explicit guard_impl(c10::DeviceType type) : type_(type) {}
  c10::DeviceType type() const override { return type_; }
  c10::Device exchangeDevice(c10::Device d) const override {
    TORCH_CHECK(is_ours_type(d.type()), "lupine: expected a ", type_,
                " device, got ", d);
    c10::Device previous(type_, t_current_device);
    t_current_device =
        checked_device_index(d.has_index() ? d.index() : t_current_device);
    return previous;
  }
  c10::Device getDevice() const override {
    return c10::Device(type_, t_current_device);
  }
  void setDevice(c10::Device d) const override {
    TORCH_CHECK(is_ours_type(d.type()), "lupine: expected a ", type_,
                " device, got ", d);
    t_current_device =
        checked_device_index(d.has_index() ? d.index() : t_current_device);
  }
  void uncheckedSetDevice(c10::Device d) const noexcept override {
    c10::DeviceIndex idx = d.has_index() ? d.index() : t_current_device;
    if (idx >= 0 && idx < g_device_count) {
      t_current_device = idx;
    }
  }
  c10::Stream getStream(c10::Device d) const noexcept override {
    c10::DeviceIndex idx = d.has_index() ? d.index() : t_current_device;
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(type_, idx));
  }
  c10::Stream getDefaultStream(c10::Device d) const override {
    c10::DeviceIndex idx =
        checked_device_index(d.has_index() ? d.index() : t_current_device);
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(type_, idx));
  }
  c10::Stream getNewStream(c10::Device d, int) const override {
    c10::DeviceIndex idx =
        checked_device_index(d.has_index() ? d.index() : t_current_device);
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(type_, idx));
  }
  c10::Stream getStreamFromGlobalPool(c10::Device d, bool) const override {
    c10::DeviceIndex idx =
        checked_device_index(d.has_index() ? d.index() : t_current_device);
    return c10::Stream(c10::Stream::DEFAULT, c10::Device(type_, idx));
  }
  c10::Stream exchangeStream(c10::Stream s) const noexcept override {
    return c10::Stream(c10::Stream::DEFAULT, s.device());
  }
  c10::DeviceIndex deviceCount() const noexcept override {
    return static_cast<c10::DeviceIndex>(g_device_count);
  }
  void record(void **event, const c10::Stream &, const c10::DeviceIndex,
              const c10::EventFlag) const override {
    *event = reinterpret_cast<void *>(1);
  }
  void block(void *, const c10::Stream &) const override {}
  bool queryEvent(void *) const override {
    synchronize();
    return true;
  }
  void destroyEvent(void *, const c10::DeviceIndex) const noexcept override {}
  void synchronizeEvent(void *) const override { synchronize(); }
  bool queryStream(const c10::Stream &) const override {
    synchronize();
    return true;
  }
  void synchronizeStream(const c10::Stream &) const override { synchronize(); }
  void synchronizeDevice(const c10::DeviceIndex index) const override {
    resolve_device_index(index);
    synchronize();
  }
  double elapsedTime(void *, void *, const c10::DeviceIndex) const override {
    return 0.0;
  }

private:
  c10::DeviceType type_;
};

struct generator_impl final : c10::GeneratorImpl {
  explicit generator_impl(int64_t id)
      : c10::GeneratorImpl(c10::Device(g_device_type, 0),
                           c10::DispatchKeySet(key_for(g_device_type))),
        id(id) {}
  ~generator_impl() override {
    uint64_t unused = 0;
    if (id != 0 && g_free.load() != nullptr) {
      g_api.generator(id, generator_delete, &unused);
    }
  }
  void set_current_seed(uint64_t seed) override {
    ask(generator_set_seed, seed);
  }
  void set_offset(uint64_t offset) override {
    ask(generator_set_offset, offset);
  }
  uint64_t get_offset() const override { return ask(generator_get_offset); }
  uint64_t current_seed() const override { return ask(generator_get_seed); }
  uint64_t seed() override { return ask(generator_random_seed); }
  // As CUDA's generator has it: the seed, then the offset.
  void set_state(const c10::TensorImpl &state) override {
    at::detail::check_rng_state(state);
    TORCH_CHECK(state.numel() == 16, "RNG state must be 16 bytes");
    uint64_t values[2];
    std::memcpy(values, state.data(), sizeof(values));
    set_current_seed(values[0]);
    set_offset(values[1]);
  }
  c10::intrusive_ptr<c10::TensorImpl> get_state() const override {
    at::Tensor state = at::empty({16}, at::kByte);
    uint64_t values[2] = {current_seed(), get_offset()};
    std::memcpy(state.mutable_data_ptr(), values, sizeof(values));
    return state.getIntrusivePtr();
  }
  generator_impl *clone_impl() const override {
    auto *copy = new generator_impl(make());
    copy->set_current_seed(current_seed());
    copy->set_offset(get_offset());
    return copy;
  }
  static int64_t make() {
    uint64_t id = 0;
    check(g_api.generator(0, generator_new, &id));
    return id;
  }

  const int64_t id;

private:
  uint64_t ask(int action, uint64_t value = 0) const {
    check(g_api.generator(id, action, &value));
    return value;
  }
};

int64_t generator_id(const at::Generator &generator) {
  TORCH_CHECK(is_ours_type(generator.device().type()), "Expected a ",
              g_device_type, " device type for generator but found ",
              generator.device());
  return static_cast<generator_impl *>(generator.unsafeGetGeneratorImpl())->id;
}

struct hooks_impl final : at::PrivateUse1HooksInterface {
  bool isBuilt() const override { return true; }
  bool isAvailable() const override { return g_device_count > 0; }
  bool hasPrimaryContext(c10::DeviceIndex index) const override {
    return index >= 0 && index < g_device_count;
  }
  void init() const override {}
  c10::DeviceIndex deviceCount() const override {
    return static_cast<c10::DeviceIndex>(g_device_count);
  }
  void setCurrentDevice(c10::DeviceIndex d) const override {
    t_current_device = checked_device_index(d);
  }
  c10::DeviceIndex getCurrentDevice() const override {
    return t_current_device;
  }
  c10::DeviceIndex exchangeDevice(c10::DeviceIndex d) const override {
    c10::DeviceIndex previous = t_current_device;
    t_current_device = checked_device_index(d);
    return previous;
  }
  c10::DeviceIndex maybeExchangeDevice(c10::DeviceIndex d) const override {
    return d == -1 ? t_current_device : exchangeDevice(d);
  }
  bool isPinnedPtr(const void *) const override { return false; }
  at::Allocator *getPinnedMemoryAllocator() const override {
    return c10::GetAllocator(c10::DeviceType::CPU);
  }
  const at::Generator &
  getDefaultGenerator(c10::DeviceIndex index) const override {
    resolve_device_index(index);
    static at::Generator generator = at::make_generator<generator_impl>(0);
    return generator;
  }
  at::Generator getNewGenerator(c10::DeviceIndex index) const override {
    resolve_device_index(index);
    return at::make_generator<generator_impl>(generator_impl::make());
  }
  void resizePrivateUse1Bytes(const c10::Storage &storage,
                              size_t nbytes) const override {
    resize_storage(storage, nbytes);
  }
};

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void register_kernels(c10::DispatchKey key) {
  static std::vector<std::unique_ptr<torch::Library>> libraries;
  auto aten = std::make_unique<torch::Library>(torch::Library::IMPL, "aten",
                                               key, __FILE__, __LINE__);
  aten->impl("empty.memory_format", TORCH_FN(empty_memory_format));
  aten->impl("_efficientzerotensor", TORCH_FN(_efficientzerotensor));
  aten->impl("empty_strided", TORCH_FN(empty_strided));
  aten->impl("as_strided", TORCH_FN(as_strided));
  aten->impl("view", TORCH_FN(view));
  aten->impl("_reshape_alias", TORCH_FN(_reshape_alias));
  aten->impl("unfold", TORCH_FN(unfold));
  aten->impl("view_as_real", TORCH_FN(view_as_real));
  aten->impl("view_as_complex", TORCH_FN(view_as_complex));
  aten->impl("resize_", TORCH_FN(resize_));
  aten->impl("set_.source_Storage_storage_offset", TORCH_FN(set_storage));
  aten->impl("set_.source_Storage", TORCH_FN(set_source_Storage));
  aten->impl("set_.source_Tensor", TORCH_FN(set_source_Tensor));
  aten->impl("set_", TORCH_FN(set_));
  aten->impl("_copy_from", TORCH_FN(_copy_from));
  aten->impl("_copy_from_and_resize", TORCH_FN(_copy_from_and_resize));
  aten->impl("_pin_memory", TORCH_FN(_pin_memory));
  aten->impl("_has_compatible_shallow_copy_type",
             TORCH_FN(_has_compatible_shallow_copy_type));

  // Every other operator CUDA has a kernel for, rather than a decomposition
  // PyTorch would have a new device use.
  auto run = [] {
    return torch::CppFunction::makeFromBoxedFunction<&run_operator>();
  };
  auto &dispatcher = c10::Dispatcher::singleton();
  for (const c10::OperatorName &name : dispatcher.getAllOpNames()) {
    auto op = dispatcher.findSchema(name);
    if (name.getNamespace() != "aten" || !op.has_value() ||
        op->hasKernelForDispatchKey(key) ||
        !g_api.has_kernel(name.name.c_str(), name.overload_name.c_str())) {
      continue;
    }
    // A view needs its base's storage on the host: those are above.
    const auto &returns = op->schema().returns();
    if (std::any_of(returns.begin(), returns.end(), [](const c10::Argument &r) {
          return r.alias_info() != nullptr && !r.alias_info()->isWrite();
        })) {
      continue;
    }
    aten->impl(toString(name).c_str(), run());
  }
  // PyTorch would otherwise pick a convolution for a device it doesn't know.
  aten->impl("convolution", run());
  aten->impl("_scaled_dot_product_fused_attention_overrideable",
             torch::CppFunction::makeFromBoxedFunction<&run_attention>());
  aten->impl(
      "_scaled_dot_product_fused_attention_overrideable_backward",
      torch::CppFunction::makeFromBoxedFunction<&run_attention_backward>());
  libraries.push_back(std::move(aten));
  auto fallback = std::make_unique<torch::Library>(torch::Library::IMPL, "_",
                                                   key, __FILE__, __LINE__);
  fallback->fallback(run());
  libraries.push_back(std::move(fallback));
  at::native::_fused_sdp_choice_stub.set_privateuse1_dispatch_ptr(&sdp_choice);
}

} // namespace

// A copy is how PyTorch resolves a lazy conjugate or negative, so it has to be
// given one unresolved.
TORCH_LIBRARY_IMPL(aten, Conjugate, m) {
  m.impl("_copy_from", torch::CppFunction::makeFallthrough());
}
TORCH_LIBRARY_IMPL(aten, Negative, m) {
  m.impl("_copy_from", torch::CppFunction::makeFallthrough());
}

TORCH_LIBRARY_IMPL(_, AutocastPrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFallthrough());
}

#define LUPINE_AUTOCAST(POLICY, ...) KERNEL_PRIVATEUSEONE(__VA_ARGS__, POLICY)
#define LUPINE_LOWER(...) LUPINE_AUTOCAST(lower_precision_fp, __VA_ARGS__)
#define LUPINE_FP32(...) LUPINE_AUTOCAST(fp32, __VA_ARGS__)
#define LUPINE_FP32_DTYPE(...) LUPINE_AUTOCAST(fp32_set_opt_dtype, __VA_ARGS__)
#define LUPINE_PROMOTE(...) LUPINE_AUTOCAST(promote, __VA_ARGS__)

// The names PyTorch's lists use.
using at::IntArrayRef;
using at::Scalar;
using at::ScalarType;
using at::Tensor;

TORCH_LIBRARY_IMPL(aten, AutocastPrivateUse1, m) {
  AT_FORALL_LOWER_PRECISION_FP(LUPINE_LOWER)
  AT_FORALL_FP32(LUPINE_FP32)
  AT_FORALL_FP32_SET_OPT_DTYPE(LUPINE_FP32_DTYPE)
  AT_FORALL_DIFFERENT_REDISPATCH_SIGNATURE(
      KERNEL_DIFFERENT_REDISPATCH_SIGNATURE_PRIVATEUSEONE)
  AT_FORALL_PROMOTE(LUPINE_PROMOTE)
  m.impl("binary_cross_entropy",
         [](const Tensor &, const Tensor &, const std::optional<Tensor> &,
            int64_t) -> Tensor {
           TORCH_CHECK(false, "binary_cross_entropy and BCELoss are unsafe to "
                              "autocast: use binary_cross_entropy_with_logits "
                              "or BCEWithLogitsLoss");
         });
}

void register_backend(int device_count, const void *const *entry_points) {
  TORCH_CHECK(g_device_count == 0, "lupine: the torch backend is already "
                                   "registered in this process");
  TORCH_CHECK(device_count > 0, "lupine: the native runtime has no device");
  g_device_count = device_count;
  g_device_type = c10::DeviceType::PrivateUse1;
  static_assert(sizeof(g_api) == kEntryPoints * sizeof(void *));
  std::memcpy(static_cast<void *>(&g_api), entry_points, sizeof(g_api));
  g_free.store(g_api.free);
  c10::SetAllocator(c10::DeviceType::PrivateUse1, &g_allocator);
  static guard_impl private_guard(c10::DeviceType::PrivateUse1);
  c10::impl::DeviceGuardImplRegistrar(c10::DeviceType::PrivateUse1,
                                      &private_guard);
  at::RegisterPrivateUse1HooksInterface(new hooks_impl());
  register_kernels(c10::DispatchKey::PrivateUse1);
}

void unregister() { g_free.store(nullptr); }

int device_count() { return g_device_count; }

int current_device() { return t_current_device; }

void set_device(int index) {
  TORCH_CHECK(index >= 0 && index < g_device_count, "lupine: invalid device ",
              index);
  t_current_device = checked_device_index(static_cast<c10::DeviceIndex>(index));
}

int exchange_device(int index) {
  int previous = t_current_device;
  if (index != -1) {
    set_device(index);
  }
  return previous;
}

} // namespace lupine_torch
