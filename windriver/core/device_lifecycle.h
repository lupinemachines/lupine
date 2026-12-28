#ifndef LUPINE_WINDRIVER_DEVICE_LIFECYCLE_H
#define LUPINE_WINDRIVER_DEVICE_LIFECYCLE_H

#include "windriver/core/config.h"

#include <atomic>
#include <cstdint>
#include <string>
#include <vector>

namespace lupine::windriver {

struct DeviceProperties {
  std::string instance_id;
  std::string friendly_name;
  std::string description;
  std::string manufacturer = "Lupine Machines";
  std::string endpoint;
  std::string status = "unconfigured";
  std::string remote_gpu_summary;
  std::string last_error;
};

struct ServerProbeResult {
  bool reachable = false;
  bool timed_out = false;
  std::string remote_gpu_summary;
  std::string error;
  uint64_t elapsed_ms = 0;
};

class IServerProbe {
public:
  virtual ~IServerProbe() = default;
  virtual ServerProbeResult
  probe(const std::string &endpoint, uint32_t timeout_ms,
        const std::atomic<bool> *cancel = nullptr) = 0;
};

class IDeviceBackend {
public:
  virtual ~IDeviceBackend() = default;
  virtual std::vector<std::string> list_lupine_instances() = 0;
  virtual bool has_live_handle(const std::string &instance_id) = 0;
  // Returns callback-confirmed instance ID in *out_created_id when non-null.
  virtual bool register_instance(const DeviceProperties &props,
                                 std::string *out_created_id,
                                 std::string *out_error) = 0;
  virtual bool update_properties(const DeviceProperties &props,
                                 std::string *out_error) = 0;
  virtual bool remove_instance(const std::string &instance_id,
                               std::string *out_error) = 0;
  virtual bool is_instance_disabled_in_pnp(const std::string &instance_id) = 0;
};

class IPolicyStateStore {
public:
  virtual ~IPolicyStateStore() = default;
  virtual bool load(DevicePolicyState *out) = 0;
  virtual bool save(const DevicePolicyState &state, std::string *out_error) = 0;
  virtual bool clear(std::string *out_error) = 0;
};

std::string build_stable_device_instance_id(const std::string &endpoint);

class DeviceLifecycleController {
public:
  DeviceLifecycleController(IDeviceBackend *backend, IServerProbe *probe,
                            IPolicyStateStore *policy_store);

  bool reconcile(const PersistentConfig &config, uint64_t now_epoch_ms,
                 const std::atomic<bool> *cancel = nullptr,
                 std::string *out_error = nullptr);
  bool poll_once(const PersistentConfig &config, uint64_t now_epoch_ms,
                 const std::atomic<bool> *cancel = nullptr,
                 std::string *out_error = nullptr);
  bool on_suspend(uint64_t now_epoch_ms, std::string *out_error = nullptr);
  bool on_resume(const PersistentConfig &config, uint64_t now_epoch_ms,
                 const std::atomic<bool> *cancel = nullptr,
                 std::string *out_error = nullptr);
  bool on_service_stop(const std::string &reason, uint64_t now_epoch_ms,
                       std::string *out_error = nullptr);
  bool remove_all(std::string *out_error = nullptr);

  const DevicePolicyState &state() const { return state_; }
  bool suspended() const { return suspended_; }
  const std::vector<std::string> &pruned_orphans() const {
    return pruned_orphans_;
  }

private:
  DeviceProperties build_properties(const PersistentConfig &config) const;
  bool persist_if_changed(std::string *out_error);

  IDeviceBackend *backend_;
  IServerProbe *probe_;
  IPolicyStateStore *policy_store_;
  DevicePolicyState state_;
  DevicePolicyState last_persisted_;
  bool has_persisted_ = false;
  bool suspended_ = false;
  std::vector<std::string> pruned_orphans_;
};

} // namespace lupine::windriver

#endif
