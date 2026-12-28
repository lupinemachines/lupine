#include "windriver/core/device_lifecycle.h"
#include "windriver/core/util.h"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <map>

#define CHECK(cond)                                                            \
  do {                                                                         \
    if (!(cond)) {                                                             \
      std::cerr << "CHECK failed at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                              \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

using namespace lupine::windriver;

namespace {

class FakeDeviceBackend : public IDeviceBackend {
public:
  // PnP instances visible in CfgMgr32 (may include phantom/absent devnodes
  // without a live SWD handle).
  std::vector<std::string> pnp_instances;
  std::map<std::string, DeviceProperties> live_handles;
  std::map<std::string, bool> pnp_disabled;
  std::string callback_id_override;
  int register_calls = 0;

  std::vector<std::string> list_lupine_instances() override {
    return pnp_instances;
  }

  static std::string norm_id(const std::string &id) {
    const std::string p = "swd\\lupinecompute\\";
    std::string l = to_lower_ascii(id);
    return l.rfind(p, 0) == 0 ? l.substr(p.size()) : l;
  }

  bool has_live_handle(const std::string &instance_id) override {
    for (const auto &[k, _] : live_handles) {
      if (norm_id(k) == norm_id(instance_id)) {
        return true;
      }
    }
    return false;
  }

  bool register_instance(const DeviceProperties &props,
                         std::string *out_created_id,
                         std::string * /*out_error*/) override {
    ++register_calls;
    std::string actual =
        callback_id_override.empty() ? props.instance_id : callback_id_override;
    DeviceProperties copy = props;
    copy.instance_id = actual;
    live_handles[actual] = copy;
    bool present = false;
    for (const auto &id : pnp_instances) {
      if (equals_ci(id, actual)) {
        present = true;
      }
    }
    if (!present) {
      pnp_instances.push_back(actual);
    }
    if (out_created_id != nullptr) {
      *out_created_id = actual;
    }
    return true;
  }

  bool update_properties(const DeviceProperties &props,
                         std::string * /*out_error*/) override {
    for (auto &[k, v] : live_handles) {
      if (equals_ci(k, props.instance_id)) {
        v = props;
        return true;
      }
    }
    return false;
  }

  bool remove_instance(const std::string &instance_id,
                       std::string * /*out_error*/) override {
    for (auto it = live_handles.begin(); it != live_handles.end();) {
      if (equals_ci(it->first, instance_id)) {
        it = live_handles.erase(it);
      } else {
        ++it;
      }
    }
    for (auto it = pnp_instances.begin(); it != pnp_instances.end();) {
      if (equals_ci(*it, instance_id)) {
        it = pnp_instances.erase(it);
      } else {
        ++it;
      }
    }
    return true;
  }

  bool is_instance_disabled_in_pnp(const std::string &instance_id) override {
    for (const auto &[k, v] : pnp_disabled) {
      if (equals_ci(k, instance_id)) {
        return v;
      }
    }
    return false;
  }
};

class FakeServerProbe : public IServerProbe {
public:
  bool reachable = true;
  bool timed_out = false;
  bool observed_cancel = false;
  int calls = 0;

  ServerProbeResult probe(const std::string &, uint32_t,
                          const std::atomic<bool> *cancel) override {
    ++calls;
    ServerProbeResult r;
    if (cancel != nullptr && cancel->load()) {
      observed_cancel = true;
      r.error = "cancelled";
      return r;
    }
    r.reachable = reachable;
    r.timed_out = timed_out;
    r.remote_gpu_summary = reachable ? "Remote GPU online" : "";
    r.error = reachable ? "" : (timed_out ? "timed out" : "refused");
    return r;
  }
};

class FakePolicyStore : public IPolicyStateStore {
public:
  bool has_state = false;
  DevicePolicyState current;
  int save_calls = 0;
  int clear_calls = 0;

  bool load(DevicePolicyState *out) override {
    if (!has_state) {
      return false;
    }
    *out = current;
    return true;
  }

  bool save(const DevicePolicyState &state, std::string *) override {
    ++save_calls;
    has_state = true;
    current = state;
    return true;
  }

  bool clear(std::string *) override {
    ++clear_calls;
    has_state = false;
    current = DevicePolicyState{};
    return true;
  }
};

void test_deterministic_id_and_case_insensitive_orphan_pruning() {
  std::string id1 = build_stable_device_instance_id("10.0.0.5:14833");
  std::string id2 = build_stable_device_instance_id("10.0.0.5:14833");
  std::string id3 = build_stable_device_instance_id("10.0.0.6:14833");
  CHECK(id1 == id2);
  CHECK(id1 != id3);
  CHECK(id1.find("LupineRemoteCuda_") == 0);

  FakeDeviceBackend backend;
  FakeServerProbe probe;
  FakePolicyStore store;

  // Plant a phantom/absent uppercase SWD\* version of the SAME target ID plus
  // an unrelated stale orphan.
  std::string upper_target = "SWD\\LUPINECOMPUTE\\" + id1;
  for (char &c : upper_target) {
    if (c >= 'a' && c <= 'z') {
      c = static_cast<char>(c - 'a' + 'A');
    }
  }
  backend.pnp_instances = {upper_target,
                           "SWD\\LUPINECOMPUTE\\LUPINEREMOTECUDA_DEADBEEF0000"};
  // Callback returns canonical Windows uppercase instance ID.
  backend.callback_id_override = upper_target;

  DeviceLifecycleController ctrl(&backend, &probe, &store);
  PersistentConfig cfg;
  cfg.server = "10.0.0.5:14833";
  cfg.enabled = true;

  // Even though upper_target was in pnp_instances as a phantom,
  // !has_live_handle means SwDeviceCreate MUST still be invoked!
  CHECK(ctrl.reconcile(cfg, 1000));
  CHECK(backend.register_calls == 1);
  CHECK(ctrl.pruned_orphans().size() == 1);
  CHECK(ctrl.state().device_instance_id == upper_target);
  CHECK(ctrl.state().status == "online");

  // Second identical poll MUST NOT re-register and MUST NOT write state again.
  int saves_after_first = store.save_calls;
  CHECK(ctrl.poll_once(cfg, 2000));
  CHECK(backend.register_calls == 1);
  CHECK(store.save_calls == saves_after_first);
}

void test_distinct_admin_and_pnp_disable_semantics() {
  FakeDeviceBackend backend;
  FakeServerProbe probe;
  FakePolicyStore store;
  DeviceLifecycleController ctrl(&backend, &probe, &store);

  PersistentConfig cfg;
  cfg.server = "10.0.0.5:14833";
  cfg.enabled = true;

  CHECK(ctrl.reconcile(cfg, 1000));
  CHECK(ctrl.state().effective_enabled());

  // CLI / admin disables device in store; subsequent poll MUST keep it disabled
  // even though PnP does not report DN_DISABLEABLE/DISABLED.
  store.current.admin_enabled = false;
  CHECK(ctrl.poll_once(cfg, 2000));
  CHECK(!ctrl.state().admin_enabled);
  CHECK(!ctrl.state().pnp_disabled);
  CHECK(!ctrl.state().effective_enabled());
  CHECK(ctrl.state().status == "disabled");

  // Re-enable via CLI -> back online.
  store.current.admin_enabled = true;
  CHECK(ctrl.poll_once(cfg, 3000));
  CHECK(ctrl.state().effective_enabled());
  CHECK(ctrl.state().status == "online");

  // Disable in Device Manager (PnP) -> pnp_disabled=true, admin_enabled stays
  // true.
  backend.pnp_disabled[ctrl.state().device_instance_id] = true;
  CHECK(ctrl.poll_once(cfg, 4000));
  CHECK(ctrl.state().admin_enabled);
  CHECK(ctrl.state().pnp_disabled);
  CHECK(!ctrl.state().effective_enabled());
  CHECK(ctrl.state().status == "disabled");

  // Re-enable in Device Manager -> online again.
  backend.pnp_disabled[ctrl.state().device_instance_id] = false;
  CHECK(ctrl.poll_once(cfg, 5000));
  CHECK(ctrl.state().effective_enabled());
  CHECK(ctrl.state().status == "online");
}

void test_offline_cancel_suspend_stop_and_remove_all() {
  FakeDeviceBackend backend;
  FakeServerProbe probe;
  FakePolicyStore store;
  DeviceLifecycleController ctrl(&backend, &probe, &store);

  PersistentConfig cfg;
  cfg.server = "10.0.0.5:14833";
  cfg.enabled = true;

  // Offline/timeout transitions to offline without failing reconcile.
  probe.reachable = false;
  probe.timed_out = true;
  CHECK(ctrl.reconcile(cfg, 1000));
  CHECK(ctrl.state().status == "offline");

  // Cancel flag short-circuits probe cleanly.
  std::atomic<bool> cancel{true};
  CHECK(ctrl.poll_once(cfg, 2000, &cancel));
  CHECK(probe.observed_cancel);

  // Suspend pauses probes; resume re-probes.
  probe.reachable = true;
  probe.timed_out = false;
  int calls_before = probe.calls;
  CHECK(ctrl.on_suspend(3000));
  CHECK(ctrl.suspended());
  CHECK(ctrl.poll_once(cfg, 4000));
  CHECK(probe.calls == calls_before);

  CHECK(ctrl.on_resume(cfg, 5000));
  CHECK(!ctrl.suspended());
  CHECK(ctrl.state().status == "online");

  // Service stop marks offline without erasing config/admin_enabled.
  CHECK(ctrl.on_service_stop("service stopping", 6000));
  CHECK(ctrl.state().status == "offline");
  CHECK(ctrl.state().admin_enabled);

  // remove_all removes instances AND clears policy store (does not leave
  // admin_enabled=false behind).
  CHECK(ctrl.remove_all());
  CHECK(backend.pnp_instances.empty());
  CHECK(store.clear_calls == 1);
  CHECK(!store.has_state);
}

} // namespace

int main() {
  test_deterministic_id_and_case_insensitive_orphan_pruning();
  test_distinct_admin_and_pnp_disable_semantics();
  test_offline_cancel_suspend_stop_and_remove_all();
  std::cout << "windriver_device_lifecycle_test PASSED\n";
  return 0;
}
