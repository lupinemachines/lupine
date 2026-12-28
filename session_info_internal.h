#pragma once

#include <cstdint>
#include <string>

#include "client_api.h"

struct lupine_sanitized_endpoint {
  std::string host;
  uint16_t port = 0;
  std::string label;
};

// Strips any URL scheme, userinfo credentials ("user:pass@"), path, query, or
// fragment from raw_host/raw_port and produces a safe display label.
lupine_sanitized_endpoint
lupine_sanitize_endpoint(const std::string &raw_host,
                         const std::string &raw_port);

// Formats a 16-byte CUDA device UUID into canonical NVIDIA/NVML form:
// "GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx".
std::string lupine_format_gpu_uuid(const unsigned char bytes[16]);

// Derives coarse overall session health from per-server states and local GPU
// availability.
lupine_health_state_v1 lupine_derive_session_health(
    const lupine_server_info_v1 *servers, uint32_t server_count,
    bool local_cuda_available, uint32_t local_device_count);
