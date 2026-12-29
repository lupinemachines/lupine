// How host.cpp hands an operator call to the packaged PyTorch CUDA operators
// (cmake/aten_bridge.cpp). Each is built against its own C++ library, so no
// C++ object crosses between them: a call is one flat buffer each way.
//
// Request: the host's settings, the storages of the arguments, then the
// operator's name and overload, then its arguments. Reply: those storages,
// whose memory an operator that resizes replaces, and the new ones; the shape
// each argument tensor has now; the results. New memory in a reply belongs to
// the host, to free with aten_api::free.
#ifndef LUPINE_TORCH_WIRE_H
#define LUPINE_TORCH_WIRE_H

#include <ATen/ATen.h>
#include <ATen/core/ivalue.h>
#include <ATen/core/jit_type.h>

#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace lupine_torch {

// The packaged operators' entry points, in the order Python passes them. Those
// that return an int return an error_kind, and error() describes it.
struct aten_api {
  const char *(*error)();
  int (*call)(const void *request, int64_t size, const void **reply,
              int64_t *reply_size);
  int (*has_kernel)(const char *name, const char *overload);
  int (*alloc)(int64_t size, void **pointer);
  int (*free)(void *pointer);
  int (*synchronize)();
  int (*generator)(int64_t id, int action, uint64_t *value);
};

enum error_kind {
  error_none,
  error_other,
  error_memory,
  error_index,
  error_value,
  error_type,
  error_unimplemented,
  error_linalg
};

// aten_api::generator's actions. Generator 0 is the device's default one.
enum generator_action {
  generator_new, // value: the new generator's id
  generator_delete,
  generator_get_seed,
  generator_set_seed,
  generator_random_seed,
  generator_get_offset,
  generator_set_offset
};

// What the user has set in the host's PyTorch that a CUDA operator reads.
struct settings {
  c10::ScalarType dtype = c10::get_default_dtype_as_scalartype();
  bool deterministic = context().deterministicAlgorithms();
  bool warn_only = context().deterministicAlgorithmsWarnOnly();
  bool fill = context().deterministicFillUninitializedMemory();
  bool cudnn = context().userEnabledCuDNN();
  bool cudnn_benchmark = context().benchmarkCuDNN();
  bool cudnn_deterministic = context().deterministicCuDNN();
  bool cudnn_tf32 = context().allowTF32CuDNN();
  bool cublas_tf32 = context().allowTF32CuBLAS();
  bool flash_attention = context().userEnabledFlashSDP();
  bool efficient_attention = context().userEnabledMemEfficientSDP();
  bool math_attention = context().userEnabledMathSDP();
  bool cudnn_attention = context().userEnabledCuDNNSDP();

  void apply() const {
    c10::set_default_dtype(c10::scalarTypeToTypeMeta(dtype));
    context().setDeterministicAlgorithms(deterministic, warn_only);
    context().setDeterministicFillUninitializedMemory(fill);
    context().setUserEnabledCuDNN(cudnn);
    context().setBenchmarkCuDNN(cudnn_benchmark);
    context().setDeterministicCuDNN(cudnn_deterministic);
    context().setAllowTF32CuDNN(cudnn_tf32);
    context().setAllowTF32CuBLAS(cublas_tf32);
    context().setSDPUseFlash(flash_attention);
    context().setSDPUseMemEfficient(efficient_attention);
    context().setSDPUseMath(math_attention);
    context().setSDPUseCuDNN(cudnn_attention);
  }

private:
  static at::Context &context() { return at::globalContext(); }
};

struct storage_ref {
  void *data;
  int64_t nbytes;
  int64_t on_device;
};

struct writer {
  std::string data;

  template <class T> void put(T item) {
    data.append(reinterpret_cast<const char *>(&item), sizeof(item));
  }
  void put(const std::string &text) {
    put<int64_t>(text.size());
    data += text;
  }
  void put(c10::IntArrayRef items) {
    put<int64_t>(items.size());
    for (int64_t item : items) {
      put(item);
    }
  }
};

struct reader {
  const char *next;

  template <class T> T get() {
    T item;
    std::memcpy(&item, next, sizeof(item));
    next += sizeof(item);
    return item;
  }
  std::string text() {
    auto size = get<int64_t>();
    next += size;
    return std::string(next - size, size);
  }
  std::vector<int64_t> ints() {
    std::vector<int64_t> items(get<int64_t>());
    for (int64_t &item : items) {
      item = get<int64_t>();
    }
    return items;
  }
};

// A strided tensor as a view of storage number storage.
struct tensor_ref {
  int64_t storage;
  c10::ScalarType dtype;
  bool wrapped_number, conjugate, negative;
  int64_t offset;
  std::vector<int64_t> sizes, strides;

  tensor_ref(const at::Tensor &t, int64_t storage)
      : storage(storage), dtype(t.scalar_type()),
        wrapped_number(t.unsafeGetTensorImpl()->is_wrapped_number()),
        conjugate(t.is_conj()), negative(t.is_neg()),
        offset(t.storage_offset()), sizes(t.sizes().vec()),
        strides(t.strides().vec()) {}
  explicit tensor_ref(reader &in)
      : storage(in.get<int64_t>()), dtype(in.get<c10::ScalarType>()),
        wrapped_number(in.get<bool>()), conjugate(in.get<bool>()),
        negative(in.get<bool>()), offset(in.get<int64_t>()), sizes(in.ints()),
        strides(in.ints()) {}

  void write(writer &out) const {
    out.put(storage);
    out.put(dtype);
    out.put(wrapped_number);
    out.put(conjugate);
    out.put(negative);
    out.put(offset);
    out.put(c10::IntArrayRef(sizes));
    out.put(c10::IntArrayRef(strides));
  }
  at::Tensor over(c10::Storage memory, c10::DispatchKey key) const {
    at::Tensor t = at::detail::make_tensor<c10::TensorImpl>(
        std::move(memory), c10::DispatchKeySet(key),
        c10::scalarTypeToTypeMeta(dtype));
    t.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides, offset);
    if (wrapped_number) {
      t.unsafeGetTensorImpl()->set_wrapped_number(true);
    }
    if (conjugate) {
      t._set_conj(true);
    }
    if (negative) {
      t._set_neg(true);
    }
    return t;
  }
};

// An argument or result. Each side has its own way to write and read the
// tensors and generators in one.
struct value_codec {
  std::function<void(const at::Tensor &)> put_tensor;
  std::function<void(const at::Generator &)> put_generator;
  std::function<at::Tensor()> get_tensor;
  std::function<at::Generator()> get_generator;

  void put(writer &out, const c10::IValue &v) const {
    if (v.isNone()) {
      out.put('0');
    } else if (v.isTensor()) {
      out.put('t');
      put_tensor(v.toTensor());
    } else if (v.isInt() || v.isSymInt()) {
      out.put('i');
      out.put(v.isInt() ? v.toInt() : v.toSymInt().expect_int());
    } else if (v.isUnsigned()) {
      out.put('u');
      out.put(v.toUInt());
    } else if (v.isDouble()) {
      out.put('d');
      out.put(v.toDouble());
    } else if (v.isBool()) {
      out.put('b');
      out.put(v.toBool());
    } else if (v.isComplexDouble()) {
      out.put('c');
      out.put(v.toComplexDouble());
    } else if (v.isString()) {
      out.put('s');
      out.put(v.toStringRef());
    } else if (v.isDevice()) {
      out.put('D');
      TORCH_CHECK(v.toDevice().index() <= 0, "lupine: invalid device ",
                  v.toDevice());
      out.put(v.toDevice().is_cpu());
    } else if (v.isGenerator()) {
      out.put('g');
      put_generator(v.toGenerator());
    } else if (v.isList()) {
      out.put('[');
      out.put(element(*v.toList().elementType()));
      auto items = v.toListRef();
      out.put<int64_t>(items.size());
      for (const auto &item : items) {
        put(out, item);
      }
    } else {
      TORCH_CHECK_NOT_IMPLEMENTED(false, "lupine: operators cannot take a ",
                                  v.tagKind());
    }
  }

  c10::IValue get(reader &in, c10::DeviceType device) const {
    switch (char kind = in.get<char>()) {
    case '0':
      return {};
    case 't':
      return get_tensor();
    case 'i':
      return in.get<int64_t>();
    case 'u':
      return in.get<uint64_t>();
    case 'd':
      return in.get<double>();
    case 'b':
      return in.get<bool>();
    case 'c':
      return in.get<c10::complex<double>>();
    case 's':
      return in.text();
    case 'D':
      return in.get<bool>() ? c10::Device(at::kCPU) : c10::Device(device, 0);
    case 'g':
      return get_generator();
    default: {
      TORCH_INTERNAL_ASSERT(kind == '[');
      c10::impl::GenericList items(list_type(in.get<char>()));
      auto size = in.get<int64_t>();
      items.reserve(size);
      for (int64_t i = 0; i < size; ++i) {
        items.push_back(get(in, device));
      }
      return items;
    }
    }
  }

private:
  static char element(const c10::Type &type) {
    switch (type.kind()) {
    case c10::TypeKind::IntType:
    case c10::TypeKind::SymIntType:
      return 'i';
    case c10::TypeKind::FloatType:
      return 'd';
    case c10::TypeKind::BoolType:
      return 'b';
    case c10::TypeKind::TensorType:
      return 't';
    case c10::TypeKind::OptionalType:
      return 'o';
    case c10::TypeKind::NumberType:
      return 'n';
    default:
      TORCH_CHECK_NOT_IMPLEMENTED(
          false, "lupine: operators cannot take a list of ", type.str());
    }
  }
  static c10::TypePtr list_type(char element) {
    switch (element) {
    case 'i':
      return c10::IntType::get();
    case 'd':
      return c10::FloatType::get();
    case 'b':
      return c10::BoolType::get();
    case 't':
      return c10::TensorType::get();
    case 'o':
      return c10::OptionalType::ofTensor();
    default:
      return c10::NumberType::get();
    }
  }
};

} // namespace lupine_torch

#endif
