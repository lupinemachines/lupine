// PyTorch's device for the packaged CUDA operators (host.cpp).
#ifndef LUPINE_TORCH_BACKEND_H
#define LUPINE_TORCH_BACKEND_H

namespace lupine_torch {

constexpr int kEntryPoints = 7;

// Registers the PrivateUse1 device, over the operators' entry points (aten_api
// in wire.h).
void register_backend(int device_count, const void *const *entry_points);
// Stops using them (interpreter exit).
void unregister();
int device_count();
int current_device();
void set_device(int index);
int exchange_device(int index);

} // namespace lupine_torch

#endif
