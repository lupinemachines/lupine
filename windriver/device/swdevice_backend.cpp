#include "windriver/device/swdevice_backend.h"
#include "rpc.h"
#include "windriver/core/util.h"

#include <chrono>
#include <condition_variable>
#include <map>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// clang-format off
#include <windows.h>
#include <initguid.h>
#include <devpkey.h>
#include <cfgmgr32.h>
#include <swdevice.h>
#include <winsvc.h>
// clang-format on
#endif

namespace lupine::windriver {

PolicyStateStore::PolicyStateStore(std::filesystem::path state_file,
                                   bool use_registry)
    : state_file_(std::move(state_file)), use_registry_(use_registry) {}

bool PolicyStateStore::load(DevicePolicyState *out) {
#ifdef _WIN32
  if (use_registry_) {
    return load_registry_device_state(out);
  }
#endif
  return load_device_policy_state_file(state_file_, out);
}

bool PolicyStateStore::save(const DevicePolicyState &state,
                            std::string *out_error) {
#ifdef _WIN32
  if (use_registry_) {
    return save_registry_device_state(state, out_error);
  }
#endif
  return save_device_policy_state_file(state_file_, state, out_error);
}

bool PolicyStateStore::clear(std::string *out_error) {
#ifdef _WIN32
  if (use_registry_) {
    return delete_registry_device_state(out_error);
  }
#endif
  std::error_code ec;
  std::filesystem::remove(state_file_, ec);
  if (ec) {
    if (out_error != nullptr) {
      *out_error = "Failed to remove device state file: " + ec.message();
    }
    return false;
  }
  return true;
}

ServerProbeResult TcpLupineServerProbe::probe(const std::string &endpoint,
                                              uint32_t timeout_ms,
                                              const std::atomic<bool> *cancel) {
  ServerProbeResult res;
  std::string host;
  std::string port;
  if (!extract_first_host_port(endpoint, &host, &port)) {
    res.error = "Invalid endpoint format: " + endpoint;
    return res;
  }
  const uint32_t bounded = clamp_probe_timeout_ms(timeout_ms);
  const auto start = std::chrono::steady_clock::now();

  // Run DNS + connect on a detached helper thread so a slow getaddrinfo or
  // service stop signal is bounded under one deadline (P1 #9).
  struct ProbeState {
    std::mutex mu;
    std::condition_variable cv;
    bool done = false;
    bool reachable = false;
    std::atomic<bool> cancelled{false};
  };
  auto st = std::make_shared<ProbeState>();
  std::thread([st, host, port, bounded]() {
    lupine_socket_t sock = lupine_tcp_connect(
        host.c_str(), port.c_str(), 0, [st](lupine_socket_t s) {
          if (st->cancelled.load() && s != LUPINE_INVALID_SOCKET) {
            lupine_socket_shutdown_read(s);
            return false;
          }
          return true;
        });
    bool ok = (sock != LUPINE_INVALID_SOCKET);
    if (ok) {
      lupine_socket_close(sock);
    }
    {
      std::lock_guard<std::mutex> lk(st->mu);
      st->reachable = ok;
      st->done = true;
    }
    st->cv.notify_all();
    (void)bounded;
  }).detach();

  const auto deadline = start + std::chrono::milliseconds(bounded);
  {
    std::unique_lock<std::mutex> lk(st->mu);
    while (!st->done) {
      if (cancel != nullptr && cancel->load()) {
        st->cancelled.store(true);
        res.error = "Probe cancelled";
        break;
      }
      if (std::chrono::steady_clock::now() >= deadline) {
        st->cancelled.store(true);
        res.timed_out = true;
        res.error = "Timed out connecting to " + host + ":" + port;
        break;
      }
      st->cv.wait_for(lk, std::chrono::milliseconds(50));
    }
    if (st->done) {
      res.reachable = st->reachable;
      if (res.reachable) {
        res.remote_gpu_summary = endpoint;
      } else if (res.error.empty()) {
        res.error = "Unable to connect to " + host + ":" + port;
      }
    }
  }
  res.elapsed_ms = static_cast<uint64_t>(
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - start)
          .count());
  return res;
}

#ifdef _WIN32

namespace {

DEFINE_GUID(kLupineComputeClassGuid, 0xf01a9d53, 0x3ff6, 0x48d2, 0x9f, 0x97,
            0xc8, 0xa7, 0x00, 0x4b, 0xe1, 0x0c);

DEFINE_DEVPROPKEY(DEVPKEY_Lupine_Endpoint, 0x9a6b5c1e, 0x2c41, 0x4a77, 0xb3,
                  0xa1, 0x41, 0xf5, 0xe8, 0xc3, 0x1b, 0x01, 2);
DEFINE_DEVPROPKEY(DEVPKEY_Lupine_Status, 0x9a6b5c1e, 0x2c41, 0x4a77, 0xb3, 0xa1,
                  0x41, 0xf5, 0xe8, 0xc3, 0x1b, 0x01, 3);
DEFINE_DEVPROPKEY(DEVPKEY_Lupine_GpuSummary, 0x9a6b5c1e, 0x2c41, 0x4a77, 0xb3,
                  0xa1, 0x41, 0xf5, 0xe8, 0xc3, 0x1b, 0x01, 4);

struct SwCreateContext {
  HANDLE event = nullptr;
  HRESULT hr = E_FAIL;
  std::wstring created_instance_id;

  ~SwCreateContext() {
    if (event != nullptr) {
      CloseHandle(event);
    }
  }
};

VOID WINAPI sw_device_create_callback(HSWDEVICE, HRESULT create_result,
                                      PVOID context,
                                      PCWSTR device_instance_id) {
  auto *ctx = static_cast<SwCreateContext *>(context);
  if (ctx == nullptr) {
    return;
  }
  ctx->hr = create_result;
  if (device_instance_id != nullptr) {
    ctx->created_instance_id = device_instance_id;
  }
  if (ctx->event != nullptr) {
    SetEvent(ctx->event);
  }
}

std::string strip_swd_prefix(const std::string &id) {
  const std::string prefix = "swd\\lupinecompute\\";
  if (to_lower_ascii(id).rfind(prefix, 0) == 0) {
    return id.substr(prefix.size());
  }
  return id;
}

std::wstring full_pnp_instance_id(const std::string &id) {
  std::string lower = to_lower_ascii(id);
  if (lower.rfind("swd\\lupinecompute\\", 0) == 0) {
    return utf8_to_wide(id);
  }
  return L"SWD\\LupineCompute\\" + utf8_to_wide(id);
}

} // namespace

struct Win32SwDeviceBackend::Impl {
  // Keyed by lowercase short instance ID.
  std::map<std::string, HSWDEVICE> handles;
  std::map<std::string, std::string> canonical_ids;
};

Win32SwDeviceBackend::Win32SwDeviceBackend()
    : impl_(std::make_unique<Impl>()) {}

Win32SwDeviceBackend::~Win32SwDeviceBackend() {
  for (auto &[_, handle] : impl_->handles) {
    if (handle != nullptr) {
      SwDeviceClose(handle);
    }
  }
  impl_->handles.clear();
}

bool Win32SwDeviceBackend::has_live_handle(const std::string &instance_id) {
  std::string key = to_lower_ascii(strip_swd_prefix(instance_id));
  auto it = impl_->handles.find(key);
  return it != impl_->handles.end() && it->second != nullptr;
}

std::vector<std::string> Win32SwDeviceBackend::list_lupine_instances() {
  std::vector<std::string> out;
  auto add_unique = [&](const std::string &short_id) {
    for (const auto &existing : out) {
      if (equals_ci(existing, short_id)) {
        return;
      }
    }
    if (!short_id.empty()) {
      out.push_back(short_id);
    }
  };
  for (const auto &[key, handle] : impl_->handles) {
    if (handle != nullptr) {
      auto it = impl_->canonical_ids.find(key);
      add_unique(it != impl_->canonical_ids.end() ? it->second : key);
    }
  }
  ULONG chars = 0;
  if (CM_Get_Device_ID_List_SizeW(&chars, L"SWD\\LupineCompute",
                                  CM_GETIDLIST_FILTER_ENUMERATOR) ==
          CR_SUCCESS &&
      chars > 1) {
    std::vector<wchar_t> buf(chars, L'\0');
    if (CM_Get_Device_ID_ListW(L"SWD\\LupineCompute", buf.data(), chars,
                               CM_GETIDLIST_FILTER_ENUMERATOR) == CR_SUCCESS) {
      const wchar_t *p = buf.data();
      while (*p != L'\0') {
        std::wstring entry(p);
        p += entry.size() + 1;
        add_unique(strip_swd_prefix(wide_to_utf8(entry)));
      }
    }
  }
  return out;
}

bool Win32SwDeviceBackend::register_instance(const DeviceProperties &props,
                                             std::string *out_created_id,
                                             std::string *out_error) {
  std::string short_id = strip_swd_prefix(props.instance_id);
  std::string key = to_lower_ascii(short_id);
  if (has_live_handle(short_id)) {
    if (out_created_id != nullptr) {
      *out_created_id = impl_->canonical_ids[key];
    }
    return update_properties(props, out_error);
  }

  std::wstring inst = utf8_to_wide(short_id);
  std::wstring friendly = utf8_to_wide(props.friendly_name);
  std::wstring desc = utf8_to_wide(props.description);
  std::wstring mfg = utf8_to_wide(props.manufacturer);

  const wchar_t kHwIds[] = L"LUPINE\\REMOTE_CUDA_COMPUTE\0";
  const wchar_t kCompatIds[] = L"LUPINE\\COMPUTE_ACCELERATOR\0";

  SW_DEVICE_CREATE_INFO info = {};
  info.cbSize = sizeof(info);
  info.pszInstanceId = inst.c_str();
  info.pszzHardwareIds = kHwIds;
  info.pszzCompatibleIds = kCompatIds;
  info.CapabilityFlags =
      SWDeviceCapabilitiesRemovable | SWDeviceCapabilitiesSilentInstall;
  info.pszDeviceDescription = desc.c_str();

  DEVPROPERTY init_props[3] = {};
  init_props[0].CompKey.Key = DEVPKEY_Device_ClassGuid;
  init_props[0].CompKey.Store = DEVPROP_STORE_SYSTEM;
  init_props[0].Type = DEVPROP_TYPE_GUID;
  init_props[0].BufferSize = sizeof(GUID);
  init_props[0].Buffer = const_cast<GUID *>(&kLupineComputeClassGuid);

  init_props[1].CompKey.Key = DEVPKEY_Device_FriendlyName;
  init_props[1].CompKey.Store = DEVPROP_STORE_SYSTEM;
  init_props[1].Type = DEVPROP_TYPE_STRING;
  init_props[1].BufferSize =
      static_cast<ULONG>((friendly.size() + 1) * sizeof(wchar_t));
  init_props[1].Buffer = const_cast<wchar_t *>(friendly.c_str());

  init_props[2].CompKey.Key = DEVPKEY_Device_Manufacturer;
  init_props[2].CompKey.Store = DEVPROP_STORE_SYSTEM;
  init_props[2].Type = DEVPROP_TYPE_STRING;
  init_props[2].BufferSize =
      static_cast<ULONG>((mfg.size() + 1) * sizeof(wchar_t));
  init_props[2].Buffer = const_cast<wchar_t *>(mfg.c_str());

  SwCreateContext ctx;
  ctx.event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  if (ctx.event == nullptr) {
    if (out_error != nullptr) {
      *out_error = "Failed to create SwDeviceCreate event";
    }
    return false;
  }

  HSWDEVICE handle = nullptr;
  HRESULT hr =
      SwDeviceCreate(L"LupineCompute", L"HTREE\\ROOT\\0", &info, 3, init_props,
                     sw_device_create_callback, &ctx, &handle);
  if (FAILED(hr)) {
    if (out_error != nullptr) {
      *out_error = "SwDeviceCreate failed (HRESULT 0x" +
                   std::to_string(static_cast<unsigned long>(hr)) + ")";
    }
    return false;
  }

  DWORD wait_rc = WaitForSingleObject(ctx.event, 5000);
  if (wait_rc != WAIT_OBJECT_0 || FAILED(ctx.hr)) {
    // Always call SwDeviceClose BEFORE ctx.event is destroyed
    // (~SwCreateContext) so no async callback can signal a closed handle (P1
    // #9).
    SwDeviceClose(handle);
    if (out_error != nullptr) {
      *out_error = wait_rc != WAIT_OBJECT_0
                       ? "Timed out waiting for SwDeviceCreate callback"
                       : "SwDeviceCreate callback failed";
    }
    return false;
  }

  std::string actual_short =
      ctx.created_instance_id.empty()
          ? short_id
          : strip_swd_prefix(wide_to_utf8(ctx.created_instance_id));
  std::string actual_key = to_lower_ascii(actual_short);
  impl_->handles[actual_key] = handle;
  impl_->canonical_ids[actual_key] = actual_short;
  if (out_created_id != nullptr) {
    *out_created_id = actual_short;
  }
  DeviceProperties updated = props;
  updated.instance_id = actual_short;
  return update_properties(updated, out_error);
}

bool Win32SwDeviceBackend::update_properties(const DeviceProperties &props,
                                             std::string *out_error) {
  std::string key = to_lower_ascii(strip_swd_prefix(props.instance_id));
  auto it = impl_->handles.find(key);
  if (it == impl_->handles.end() || it->second == nullptr) {
    return true;
  }
  std::wstring friendly = utf8_to_wide(props.friendly_name);
  std::wstring endpoint = utf8_to_wide(props.endpoint);
  std::wstring status = utf8_to_wide(props.status);
  std::wstring summary = utf8_to_wide(props.remote_gpu_summary);
  std::wstring location = utf8_to_wide(
      "Lupine Server: " +
      (props.endpoint.empty() ? std::string("unconfigured") : props.endpoint) +
      " [" + props.status + "]");

  DEVPROPERTY dev_props[5] = {};
  auto set_str = [&](int idx, const DEVPROPKEY &k, std::wstring &val) {
    dev_props[idx].CompKey.Key = k;
    dev_props[idx].CompKey.Store = DEVPROP_STORE_SYSTEM;
    dev_props[idx].Type = DEVPROP_TYPE_STRING;
    dev_props[idx].BufferSize =
        static_cast<ULONG>((val.size() + 1) * sizeof(wchar_t));
    dev_props[idx].Buffer = const_cast<wchar_t *>(val.c_str());
  };
  set_str(0, DEVPKEY_Device_FriendlyName, friendly);
  set_str(1, DEVPKEY_Device_LocationInfo, location);
  set_str(2, DEVPKEY_Lupine_Endpoint, endpoint);
  set_str(3, DEVPKEY_Lupine_Status, status);
  set_str(4, DEVPKEY_Lupine_GpuSummary, summary);

  HRESULT hr = SwDevicePropertySet(it->second, 5, dev_props);
  if (FAILED(hr) && out_error != nullptr) {
    *out_error = "SwDevicePropertySet failed";
  }
  return SUCCEEDED(hr);
}

bool Win32SwDeviceBackend::remove_instance(const std::string &instance_id,
                                           std::string *) {
  std::string key = to_lower_ascii(strip_swd_prefix(instance_id));
  auto it = impl_->handles.find(key);
  if (it != impl_->handles.end()) {
    if (it->second != nullptr) {
      SwDeviceClose(it->second);
    }
    impl_->handles.erase(it);
    impl_->canonical_ids.erase(key);
  }
  DEVINST devinst = 0;
  std::wstring full_id = full_pnp_instance_id(instance_id);
  if (CM_Locate_DevNodeW(&devinst, const_cast<DEVINSTID_W>(full_id.c_str()),
                         CM_LOCATE_DEVNODE_PHANTOM) == CR_SUCCESS) {
    CM_Uninstall_DevNode(devinst, 0);
  }
  return true;
}

bool Win32SwDeviceBackend::is_instance_disabled_in_pnp(
    const std::string &instance_id) {
  DEVINST devinst = 0;
  std::wstring full_id = full_pnp_instance_id(instance_id);
  if (CM_Locate_DevNodeW(&devinst, const_cast<DEVINSTID_W>(full_id.c_str()),
                         CM_LOCATE_DEVNODE_NORMAL) != CR_SUCCESS) {
    return false;
  }
  ULONG status = 0, problem = 0;
  if (CM_Get_DevNode_Status(&status, &problem, devinst, 0) != CR_SUCCESS) {
    return false;
  }
  return (status & DN_HAS_PROBLEM) != 0 && problem == CM_PROB_DISABLED;
}

bool Win32SwDeviceBackend::set_pnp_devnode_enabled(
    const std::string &instance_id, bool enabled, std::string *out_error) {
  DEVINST devinst = 0;
  std::wstring full_id = full_pnp_instance_id(instance_id);
  CONFIGRET cr =
      CM_Locate_DevNodeW(&devinst, const_cast<DEVINSTID_W>(full_id.c_str()),
                         CM_LOCATE_DEVNODE_NORMAL);
  if (cr != CR_SUCCESS) {
    if (out_error != nullptr) {
      *out_error = "PnP devnode not found: " + instance_id;
    }
    return false;
  }
  cr = enabled ? CM_Enable_DevNode(devinst, 0) : CM_Disable_DevNode(devinst, 0);
  if (cr != CR_SUCCESS && out_error != nullptr) {
    *out_error =
        "CM devnode toggle failed (CONFIGRET=" + std::to_string(cr) + ")";
  }
  return cr == CR_SUCCESS;
}

bool install_or_update_windriver_service(
    const std::filesystem::path &service_exe, std::string *out_error) {
  SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS);
  if (scm == nullptr) {
    if (out_error != nullptr) {
      *out_error = "OpenSCManagerW failed (Administrator privileges required)";
    }
    return false;
  }
  std::wstring bin_path = L"\"" + service_exe.wstring() + L"\"";
  SC_HANDLE svc = OpenServiceW(scm, kWinDriverServiceName, SERVICE_ALL_ACCESS);
  if (svc == nullptr) {
    svc = CreateServiceW(scm, kWinDriverServiceName,
                         kWinDriverServiceDisplayName, SERVICE_ALL_ACCESS,
                         SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START,
                         SERVICE_ERROR_NORMAL, bin_path.c_str(), nullptr,
                         nullptr, nullptr, nullptr, nullptr);
    if (svc == nullptr) {
      DWORD err = GetLastError();
      CloseServiceHandle(scm);
      if (out_error != nullptr) {
        *out_error =
            "CreateServiceW failed (Win32 error " + std::to_string(err) + ")";
      }
      return false;
    }
  } else if (!ChangeServiceConfigW(
                 svc, SERVICE_WIN32_OWN_PROCESS, SERVICE_AUTO_START,
                 SERVICE_ERROR_NORMAL, bin_path.c_str(), nullptr, nullptr,
                 nullptr, nullptr, nullptr, kWinDriverServiceDisplayName)) {
    DWORD err = GetLastError();
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    if (out_error != nullptr) {
      *out_error = "ChangeServiceConfigW failed (Win32 error " +
                   std::to_string(err) + ")";
    }
    return false;
  }
  SERVICE_DESCRIPTIONW desc = {};
  desc.lpDescription = const_cast<LPWSTR>(
      L"Exposes the Lupine Remote CUDA compute device in Device Manager and "
      L"synchronizes device enable/disable policy with the CUDA client.");
  ChangeServiceConfig2W(svc, SERVICE_CONFIG_DESCRIPTION, &desc);
  CloseServiceHandle(svc);
  CloseServiceHandle(scm);
  return true;
}

bool start_windriver_service(std::string *out_error) {
  SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
  if (scm == nullptr) {
    if (out_error != nullptr) {
      *out_error = "OpenSCManagerW failed";
    }
    return false;
  }
  SC_HANDLE svc = OpenServiceW(scm, kWinDriverServiceName,
                               SERVICE_START | SERVICE_QUERY_STATUS);
  if (svc == nullptr) {
    CloseServiceHandle(scm);
    if (out_error != nullptr) {
      *out_error = "LupineWinDriverSvc is not installed";
    }
    return false;
  }
  BOOL ok = StartServiceW(svc, 0, nullptr);
  DWORD err = GetLastError();
  CloseServiceHandle(svc);
  CloseServiceHandle(scm);
  if (!ok && err != ERROR_SERVICE_ALREADY_RUNNING) {
    if (out_error != nullptr) {
      *out_error =
          "StartServiceW failed (Win32 error " + std::to_string(err) + ")";
    }
    return false;
  }
  return true;
}

bool stop_windriver_service(std::string *out_error) {
  SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
  if (scm == nullptr) {
    if (out_error != nullptr) {
      *out_error = "OpenSCManagerW failed";
    }
    return false;
  }
  SC_HANDLE svc = OpenServiceW(scm, kWinDriverServiceName,
                               SERVICE_STOP | SERVICE_QUERY_STATUS);
  if (svc == nullptr) {
    CloseServiceHandle(scm);
    return true;
  }
  SERVICE_STATUS status = {};
  if (QueryServiceStatus(svc, &status) &&
      status.dwCurrentState == SERVICE_STOPPED) {
    CloseServiceHandle(svc);
    CloseServiceHandle(scm);
    return true;
  }
  ControlService(svc, SERVICE_CONTROL_STOP, &status);
  bool stopped = false;
  for (int i = 0; i < 150; ++i) {
    if (QueryServiceStatus(svc, &status) &&
        status.dwCurrentState == SERVICE_STOPPED) {
      stopped = true;
      break;
    }
    Sleep(100);
  }
  CloseServiceHandle(svc);
  CloseServiceHandle(scm);
  if (!stopped && out_error != nullptr) {
    *out_error = "Timed out waiting for LupineWinDriverSvc to stop";
  }
  return stopped;
}

bool uninstall_windriver_service(std::string *out_error) {
  if (!stop_windriver_service(out_error)) {
    return false;
  }
  SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_ALL_ACCESS);
  if (scm == nullptr) {
    if (out_error != nullptr) {
      *out_error = "OpenSCManagerW failed";
    }
    return false;
  }
  SC_HANDLE svc = OpenServiceW(scm, kWinDriverServiceName, DELETE);
  if (svc == nullptr) {
    CloseServiceHandle(scm);
    return true;
  }
  BOOL ok = DeleteService(svc);
  DWORD err = GetLastError();
  CloseServiceHandle(svc);
  CloseServiceHandle(scm);
  if (!ok && err != ERROR_SERVICE_MARKED_FOR_DELETE) {
    if (out_error != nullptr) {
      *out_error =
          "DeleteService failed (Win32 error " + std::to_string(err) + ")";
    }
    return false;
  }
  return true;
}

std::string query_windriver_service_state() {
  SC_HANDLE scm = OpenSCManagerW(nullptr, nullptr, SC_MANAGER_CONNECT);
  if (scm == nullptr) {
    return "unknown";
  }
  SC_HANDLE svc =
      OpenServiceW(scm, kWinDriverServiceName, SERVICE_QUERY_STATUS);
  if (svc == nullptr) {
    CloseServiceHandle(scm);
    return "not-installed";
  }
  SERVICE_STATUS status = {};
  std::string out = "unknown";
  if (QueryServiceStatus(svc, &status)) {
    switch (status.dwCurrentState) {
    case SERVICE_RUNNING:
      out = "running";
      break;
    case SERVICE_STOPPED:
      out = "stopped";
      break;
    case SERVICE_START_PENDING:
      out = "start-pending";
      break;
    case SERVICE_STOP_PENDING:
      out = "stop-pending";
      break;
    default:
      out = "other";
      break;
    }
  }
  CloseServiceHandle(svc);
  CloseServiceHandle(scm);
  return out;
}

#endif

} // namespace lupine::windriver
