#include "windriver/core/device_lifecycle.h"
#include "windriver/core/sha256.h"
#include "windriver/core/util.h"

namespace lupine::windriver {

namespace {

std::string strip_swd_prefix(const std::string &id) {
  const std::string prefix = "swd\\lupinecompute\\";
  if (to_lower_ascii(id).rfind(prefix, 0) == 0) {
    return id.substr(prefix.size());
  }
  return id;
}

bool same_instance_id(const std::string &a, const std::string &b) {
  return equals_ci(strip_swd_prefix(a), strip_swd_prefix(b));
}

} // namespace

std::string build_stable_device_instance_id(const std::string &endpoint) {
  std::string norm = to_lower_ascii(trim(endpoint));
  if (norm.empty()) {
    return "LupineRemoteCuda0";
  }
  return "LupineRemoteCuda_" +
         sha256_hex_string("lupine-windriver-endpoint:" + norm).substr(0, 12);
}

DeviceLifecycleController::DeviceLifecycleController(
    IDeviceBackend *backend, IServerProbe *probe,
    IPolicyStateStore *policy_store)
    : backend_(backend), probe_(probe), policy_store_(policy_store) {
  if (policy_store_ != nullptr && policy_store_->load(&state_)) {
    last_persisted_ = state_;
    has_persisted_ = true;
  }
}

DeviceProperties DeviceLifecycleController::build_properties(
    const PersistentConfig &config) const {
  DeviceProperties props;
  props.instance_id = state_.device_instance_id.empty()
                          ? build_stable_device_instance_id(config.server)
                          : state_.device_instance_id;
  props.endpoint = config.server;
  props.status = state_.status;
  props.remote_gpu_summary = state_.remote_gpu_summary;
  props.last_error = state_.last_error;
  if (!state_.remote_gpu_summary.empty()) {
    props.friendly_name =
        "Lupine Remote CUDA (" + state_.remote_gpu_summary + ")";
  } else if (!config.server.empty()) {
    props.friendly_name = "Lupine Remote CUDA (" + config.server + ")";
  } else {
    props.friendly_name = "Lupine Remote CUDA Compute Device";
  }
  props.description = "Lupine remote CUDA compute accelerator";
  return props;
}

bool DeviceLifecycleController::persist_if_changed(std::string *out_error) {
  if (policy_store_ == nullptr) {
    return true;
  }
  if (has_persisted_ && state_ == last_persisted_) {
    return true;
  }
  if (!policy_store_->save(state_, out_error)) {
    return false;
  }
  last_persisted_ = state_;
  has_persisted_ = true;
  return true;
}

bool DeviceLifecycleController::reconcile(const PersistentConfig &config,
                                          uint64_t now_epoch_ms,
                                          const std::atomic<bool> *cancel,
                                          std::string *out_error) {
  if (backend_ == nullptr) {
    if (out_error != nullptr) {
      *out_error = "Device backend is null";
    }
    return false;
  }

  pruned_orphans_.clear();
  const std::string desired_id = build_stable_device_instance_id(config.server);
  state_.endpoint = config.server;

  // Compare SWD\* instance IDs case-insensitively; prune stale/orphan entries.
  for (const auto &existing : backend_->list_lupine_instances()) {
    if (!same_instance_id(existing, desired_id)) {
      std::string rm_err;
      if (backend_->remove_instance(existing, &rm_err)) {
        pruned_orphans_.push_back(existing);
      }
    }
  }

  // Reload admin_enabled from store so CLI disable sticks across reconciles.
  if (policy_store_ != nullptr) {
    DevicePolicyState stored;
    if (policy_store_->load(&stored)) {
      state_.admin_enabled = stored.admin_enabled;
    }
  }

  if (!config.enabled || !state_.admin_enabled) {
    state_.status = "disabled";
  } else if (config.server.empty()) {
    state_.status = "unconfigured";
  } else if (state_.status == "unconfigured" || state_.status == "removed") {
    state_.status = "offline";
  }

  state_.device_instance_id = desired_id;
  DeviceProperties props = build_properties(config);

  // Only skip SwDeviceCreate when this service holds a LIVE HSWDEVICE handle!
  // A phantom/non-present PnP devnode must never suppress registration.
  if (!backend_->has_live_handle(desired_id)) {
    std::string created_id;
    if (!backend_->register_instance(props, &created_id, out_error)) {
      return false;
    }
    if (!created_id.empty()) {
      state_.device_instance_id = created_id;
    }
  } else {
    if (!backend_->update_properties(props, out_error)) {
      return false;
    }
  }

  if (!persist_if_changed(out_error)) {
    return false;
  }
  if (config.enabled && state_.effective_enabled() && !config.server.empty() &&
      !suspended_) {
    return poll_once(config, now_epoch_ms, cancel, out_error);
  }
  return true;
}

bool DeviceLifecycleController::poll_once(const PersistentConfig &config,
                                          uint64_t now_epoch_ms,
                                          const std::atomic<bool> *cancel,
                                          std::string *out_error) {
  if (backend_ == nullptr) {
    return false;
  }
  if (suspended_) {
    return true;
  }

  // Reload external CLI admin_enabled changes without overwriting them.
  if (policy_store_ != nullptr) {
    DevicePolicyState stored;
    if (policy_store_->load(&stored)) {
      state_.admin_enabled = stored.admin_enabled;
    }
  }

  const std::string instance_id =
      state_.device_instance_id.empty()
          ? build_stable_device_instance_id(config.server)
          : state_.device_instance_id;
  state_.device_instance_id = instance_id;
  state_.endpoint = config.server;

  // Track PnP disable independently from CLI admin_enabled so CLI disable
  // sticks and Device Manager Disable/Enable syncs accurately.
  const bool pnp_disabled = backend_->is_instance_disabled_in_pnp(instance_id);
  state_.pnp_disabled = pnp_disabled;

  if (!config.enabled || !state_.effective_enabled()) {
    state_.status = "disabled";
    state_.last_error =
        pnp_disabled ? "Disabled in Windows Device Manager"
                     : (!state_.admin_enabled ? "Administratively disabled"
                                              : "Disabled in machine config");
    backend_->update_properties(build_properties(config), nullptr);
    return persist_if_changed(out_error);
  }

  if (config.server.empty()) {
    state_.status = "unconfigured";
    state_.remote_gpu_summary.clear();
    state_.last_error.clear();
    backend_->update_properties(build_properties(config), nullptr);
    return persist_if_changed(out_error);
  }

  if (probe_ != nullptr) {
    uint32_t bounded_timeout = clamp_probe_timeout_ms(config.probe_timeout_ms);
    ServerProbeResult pr =
        probe_->probe(config.server, bounded_timeout, cancel);
    if (cancel != nullptr && cancel->load()) {
      return true;
    }
    state_.last_probe_epoch_ms = now_epoch_ms;
    if (pr.reachable) {
      state_.status = "online";
      state_.remote_gpu_summary = pr.remote_gpu_summary;
      state_.last_error.clear();
    } else {
      state_.status = "offline";
      state_.last_error =
          pr.timed_out ? ("Server probe timed out after " +
                          std::to_string(bounded_timeout) + "ms")
                       : (pr.error.empty() ? "Remote Lupine server unreachable"
                                           : pr.error);
    }
  }

  backend_->update_properties(build_properties(config), nullptr);
  return persist_if_changed(out_error);
}

bool DeviceLifecycleController::on_suspend(uint64_t now_epoch_ms,
                                           std::string *out_error) {
  suspended_ = true;
  state_.last_probe_epoch_ms = now_epoch_ms;
  if (state_.effective_enabled() && state_.status == "online") {
    state_.status = "suspended";
  }
  return persist_if_changed(out_error);
}

bool DeviceLifecycleController::on_resume(const PersistentConfig &config,
                                          uint64_t now_epoch_ms,
                                          const std::atomic<bool> *cancel,
                                          std::string *out_error) {
  suspended_ = false;
  if (!state_.effective_enabled()) {
    return persist_if_changed(out_error);
  }
  return poll_once(config, now_epoch_ms, cancel, out_error);
}

bool DeviceLifecycleController::on_service_stop(const std::string &reason,
                                                uint64_t now_epoch_ms,
                                                std::string *out_error) {
  state_.last_probe_epoch_ms = now_epoch_ms;
  if (state_.effective_enabled()) {
    state_.status = "offline";
    state_.last_error =
        reason.empty() ? "Device management service stopped" : reason;
  }
  return persist_if_changed(out_error);
}

bool DeviceLifecycleController::remove_all(std::string *out_error) {
  if (backend_ == nullptr) {
    return false;
  }
  bool ok = true;
  for (const auto &instance : backend_->list_lupine_instances()) {
    std::string rm_err;
    if (!backend_->remove_instance(instance, &rm_err)) {
      ok = false;
      if (out_error != nullptr && out_error->empty()) {
        *out_error = rm_err;
      }
    }
  }
  // Clear DeviceState on removal rather than leaving stale admin_enabled=false
  // that would block future installs (P1 #9).
  state_ = DevicePolicyState{};
  has_persisted_ = false;
  if (policy_store_ != nullptr && !policy_store_->clear(out_error)) {
    ok = false;
  }
  return ok;
}

} // namespace lupine::windriver
