// lupine._backend._C: the device registration behind a handful of plain
// CPython calls. Built against the limited API so one artifact per torch
// release serves every Python; tensors never cross this boundary, so nothing
// from libtorch_python is needed.
#ifndef Py_LIMITED_API
#define Py_LIMITED_API 0x03090000
#endif
#include <Python.h>

#include "backend.h"

#include <c10/util/Exception.h>

#include <exception>

namespace {

PyObject *raise(const std::exception &e) {
  if (const auto *error = dynamic_cast<const c10::Error *>(&e)) {
    PyErr_SetString(PyExc_RuntimeError, error->what_without_backtrace());
  } else {
    PyErr_SetString(PyExc_RuntimeError, e.what());
  }
  return nullptr;
}

PyObject *py_register(PyObject *, PyObject *args) {
  int device_count = 0;
  unsigned long long addresses[lupine_torch::kEntryPoints];
  if (!PyArg_ParseTuple(args, "i(KKKKKKK)", &device_count, &addresses[0],
                        &addresses[1], &addresses[2], &addresses[3],
                        &addresses[4], &addresses[5], &addresses[6])) {
    return nullptr;
  }
  const void *entry_points[lupine_torch::kEntryPoints];
  for (int i = 0; i < lupine_torch::kEntryPoints; ++i) {
    entry_points[i] = reinterpret_cast<const void *>(addresses[i]);
  }
  try {
    lupine_torch::register_backend(device_count, entry_points);
  } catch (const std::exception &e) {
    return raise(e);
  }
  Py_RETURN_NONE;
}

PyObject *py_unregister(PyObject *, PyObject *) {
  lupine_torch::unregister();
  Py_RETURN_NONE;
}

PyObject *py_device_count(PyObject *, PyObject *) {
  return PyLong_FromLong(lupine_torch::device_count());
}

PyObject *py_current_device(PyObject *, PyObject *) {
  return PyLong_FromLong(lupine_torch::current_device());
}

PyObject *py_set_device(PyObject *, PyObject *args) {
  int index = 0;
  if (!PyArg_ParseTuple(args, "i", &index)) {
    return nullptr;
  }
  try {
    lupine_torch::set_device(index);
  } catch (const std::exception &e) {
    return raise(e);
  }
  Py_RETURN_NONE;
}

PyObject *py_exchange_device(PyObject *, PyObject *args) {
  int index = 0;
  if (!PyArg_ParseTuple(args, "i", &index)) {
    return nullptr;
  }
  try {
    return PyLong_FromLong(lupine_torch::exchange_device(index));
  } catch (const std::exception &e) {
    return raise(e);
  }
}

PyMethodDef methods[] = {
    {"register", py_register, METH_VARARGS,
     "register(device_count, entry_points): give torch the device"},
    {"unregister", py_unregister, METH_NOARGS, "stop using the entry points"},
    {"device_count", py_device_count, METH_NOARGS, nullptr},
    {"current_device", py_current_device, METH_NOARGS, nullptr},
    {"set_device", py_set_device, METH_VARARGS, nullptr},
    {"exchange_device", py_exchange_device, METH_VARARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

PyModuleDef module = {PyModuleDef_HEAD_INIT,
                      "_C",
                      nullptr,
                      -1,
                      methods,
                      nullptr,
                      nullptr,
                      nullptr,
                      nullptr};

} // namespace

PyMODINIT_FUNC PyInit__C() { return PyModule_Create(&module); }
