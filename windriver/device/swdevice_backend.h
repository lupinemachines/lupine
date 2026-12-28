#ifndef LUPINE_WINDRIVER_SWDEVICE_BACKEND_H
#define LUPINE_WINDRIVER_SWDEVICE_BACKEND_H

#include "windriver/core/config.h"
#include "windriver/core/device_lifecycle.h"

#include <atomic>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace lupine::windriver {

inline constexpr const wchar_t *kWinDriverServiceName = L"LupineWinDriverSvc";
inline constexpr const wchar_t *kWinDriverServiceDisplayName =
    L"Lupine Remote CUDA Compute Device Service";

class PolicyStateStore : public IPolicyStateStore {
public:
  PolicyStateStore(std::filesystem::path state_file, bool use_registry);
  bool load(DevicePolicyState *out) override;
  bool save(const DevicePolicyState &state, std::string *out_error) override;
  bool clear(std::string *out_error) override;

private:
  std::filesystem::path state_file_;
  bool use_registry_ = false;
};

// Bounded, cancellable DNS + TCP reachability probe.
class TcpLupineServerProbe : public IServerProbe {
public:
  ServerProbeResult probe(const std::string &endpoint, uint32_t timeout_ms,
                          const std::atomic<bool> *cancel = nullptr) override;
};

#ifdef _WIN32
class Win32SwDeviceBackend : public IDeviceBackend {
public:
  Win32SwDeviceBackend();
  ~Win32SwDeviceBackend() override;

  std::vector<std::string> list_lupine_instances() override;
  bool has_live_handle(const std::string &instance_id) override;
  bool register_instance(const DeviceProperties &props,
                         std::string *out_created_id,
                         std::string *out_error) override;
  bool update_properties(const DeviceProperties &props,
                         std::string *out_error) override;
  bool remove_instance(const std::string &instance_id,
                       std::string *out_error) override;
  bool is_instance_disabled_in_pnp(const std::string &instance_id) override;
  bool set_pnp_devnode_enabled(const std::string &instance_id, bool enabled,
                               std::string *out_error);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

bool install_or_update_windriver_service(
    const std::filesystem::path &service_exe, std::string *out_error);
bool start_windriver_service(std::string *out_error);
bool stop_windriver_service(std::string *out_error);
bool uninstall_windriver_service(std::string *out_error);
std::string query_windriver_service_state();
#endif

} // namespace lupine::windriver

#endif
