#include "windriver/core/config.h"
#include "windriver/core/device_lifecycle.h"
#include "windriver/core/util.h"
#include "windriver/device/swdevice_backend.h"

#include <atomic>
#include <cstdio>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winsvc.h>

namespace {

using namespace lupine::windriver;

SERVICE_STATUS_HANDLE g_status_handle = nullptr;
SERVICE_STATUS g_service_status = {};
HANDLE g_stop_event = nullptr;
HANDLE g_wake_event = nullptr;
std::atomic<bool> g_stop_requested{false};
std::atomic<bool> g_pending_suspend{false};
std::atomic<bool> g_pending_resume{false};

void report_service_status(DWORD state, DWORD exit_code = NO_ERROR,
                           DWORD wait_hint_ms = 0) {
  if (g_status_handle == nullptr) {
    return;
  }
  g_service_status.dwCurrentState = state;
  g_service_status.dwWin32ExitCode = exit_code;
  g_service_status.dwWaitHint = wait_hint_ms;
  g_service_status.dwControlsAccepted =
      (state == SERVICE_RUNNING)
          ? (SERVICE_ACCEPT_STOP | SERVICE_ACCEPT_SHUTDOWN |
             SERVICE_ACCEPT_POWEREVENT)
          : 0;
  SetServiceStatus(g_status_handle, &g_service_status);
}

DWORD WINAPI service_ctrl_handler(DWORD control, DWORD event_type, LPVOID,
                                  LPVOID) {
  switch (control) {
  case SERVICE_CONTROL_STOP:
  case SERVICE_CONTROL_SHUTDOWN:
    report_service_status(SERVICE_STOP_PENDING, NO_ERROR, 3000);
    g_stop_requested.store(true);
    if (g_stop_event != nullptr) {
      SetEvent(g_stop_event);
    }
    return NO_ERROR;
  case SERVICE_CONTROL_POWEREVENT:
    if (event_type == PBT_APMSUSPEND) {
      g_pending_suspend.store(true);
      if (g_wake_event != nullptr) {
        SetEvent(g_wake_event);
      }
    } else if (event_type == PBT_APMRESUMEAUTOMATIC ||
               event_type == PBT_APMRESUMESUSPEND) {
      g_pending_resume.store(true);
      if (g_wake_event != nullptr) {
        SetEvent(g_wake_event);
      }
    }
    return NO_ERROR;
  case SERVICE_CONTROL_INTERROGATE:
    return NO_ERROR;
  default:
    return ERROR_CALL_NOT_IMPLEMENTED;
  }
}

PersistentConfig load_effective_config() {
  PersistentConfig cfg;
  load_registry_config(true, &cfg);
  return cfg;
}

void run_device_loop(bool as_service) {
  Win32SwDeviceBackend backend;
  TcpLupineServerProbe probe;
  PolicyStateStore store({}, true);
  DeviceLifecycleController controller(&backend, &probe, &store);

  PersistentConfig cfg = load_effective_config();
  std::string err;
  if (!controller.reconcile(cfg, now_epoch_ms(), &g_stop_requested, &err) &&
      !as_service) {
    std::fprintf(stderr, "lupine-windriver-svc: reconcile warning: %s\n",
                 err.c_str());
  }

  HANDLE handles[2] = {g_stop_event, g_wake_event};
  while (!g_stop_requested.load()) {
    DWORD wait_rc = WaitForMultipleObjects(2, handles, FALSE, 5000);
    if (wait_rc == WAIT_OBJECT_0 || g_stop_requested.load()) {
      break;
    }
    cfg = load_effective_config();
    if (g_pending_suspend.exchange(false)) {
      controller.on_suspend(now_epoch_ms());
      continue;
    }
    if (g_pending_resume.exchange(false)) {
      controller.on_resume(cfg, now_epoch_ms(), &g_stop_requested);
      continue;
    }
    controller.poll_once(cfg, now_epoch_ms(), &g_stop_requested);
  }

  controller.on_service_stop("Service stopped cleanly", now_epoch_ms());
}

VOID WINAPI service_main(DWORD, LPWSTR *) {
  g_service_status.dwServiceType = SERVICE_WIN32_OWN_PROCESS;
  g_status_handle = RegisterServiceCtrlHandlerExW(
      kWinDriverServiceName, service_ctrl_handler, nullptr);
  if (g_status_handle == nullptr) {
    return;
  }
  report_service_status(SERVICE_START_PENDING, NO_ERROR, 3000);
  g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
  g_wake_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
  report_service_status(SERVICE_RUNNING);

  run_device_loop(true);

  if (g_stop_event != nullptr) {
    CloseHandle(g_stop_event);
  }
  if (g_wake_event != nullptr) {
    CloseHandle(g_wake_event);
  }
  report_service_status(SERVICE_STOPPED);
}

BOOL WINAPI console_ctrl_handler(DWORD) {
  g_stop_requested.store(true);
  if (g_stop_event != nullptr) {
    SetEvent(g_stop_event);
  }
  return TRUE;
}

} // namespace

int main(int argc, char **argv) {
  bool console_mode = false;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--console") {
      console_mode = true;
    } else {
      std::fprintf(stderr, "Unknown option: %s\n", argv[i]);
      return 1;
    }
  }

  if (console_mode) {
    g_stop_event = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_wake_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    SetConsoleCtrlHandler(console_ctrl_handler, TRUE);
    std::printf(
        "lupine-windriver-svc running in console mode (Ctrl+C to stop)\n");
    run_device_loop(false);
    CloseHandle(g_stop_event);
    CloseHandle(g_wake_event);
    return 0;
  }

  SERVICE_TABLE_ENTRYW table[2] = {};
  table[0].lpServiceName = const_cast<LPWSTR>(kWinDriverServiceName);
  table[0].lpServiceProc = service_main;
  if (!StartServiceCtrlDispatcherW(table)) {
    if (GetLastError() == ERROR_FAILED_SERVICE_CONTROLLER_CONNECT) {
      std::fprintf(stderr,
                   "lupine-windriver-svc is a Windows service. Pass --console "
                   "to run interactively.\n");
    }
    return 1;
  }
  return 0;
}

#else

int main() {
  std::fprintf(stderr,
               "lupine-windriver-svc is a Windows-only service executable.\n");
  return 1;
}

#endif
