#include "hcr/hc_runtime.h"
#include <dlfcn.h>
#include <stdbool.h>
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdatomic.h>

// Raises a Python exception and returns false if code is not HC_SUCCESS.
static bool gpuAssert(hcError_t code, const char *file, int line) {
  if (code == hcSuccess)
    return true;

  const char *prefix = "Triton Error [HPCC]: ";
  const char *str = hcGetErrorString(code);
  char err[1024] = {0};
  strcat(err, prefix);
  strcat(err, str);
  PyGILState_STATE gil_state;
  gil_state = PyGILState_Ensure();
  PyErr_SetString(PyExc_RuntimeError, err);
  PyGILState_Release(gil_state);
  return false;
}

// To be used only *outside* a Py_{BEGIN,END}_ALLOW_THREADS block.
#define HPCC_CHECK_AND_RETURN_NULL(ans)                                        \
  do {                                                                         \
    if (!gpuAssert((ans), __FILE__, __LINE__))                                 \
      return NULL;                                                             \
  } while (0)

// To be used inside a Py_{BEGIN,END}_ALLOW_THREADS block.
#define HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(ans)                          \
  do {                                                                         \
    if (!gpuAssert((ans), __FILE__, __LINE__)) {                               \
      PyEval_RestoreThread(_save);                                             \
      return NULL;                                                             \
    }                                                                          \
  } while (0)

// Used to check if functions exist in old HPCC driver versions.
#define INITIALIZE_FUNCTION_POINTER_IF_NULL(funcPointer, initializerFunction)  \
  do {                                                                         \
    if ((funcPointer) == NULL) {                                               \
      (funcPointer) = (initializerFunction)();                                 \
      if ((funcPointer) == NULL) {                                             \
        return NULL;                                                           \
      }                                                                        \
    }                                                                          \
  } while (0)

static PyObject *getDeviceProperties(PyObject *self, PyObject *args) {
  int device_id;
  if (!PyArg_ParseTuple(args, "i", &device_id))
    return NULL;
  // Get device handle
  HCdevice device;
  hcDeviceGet(&device, device_id);

  // create a struct to hold device properties
  int max_shared_mem;
  int max_num_regs;
  int multiprocessor_count;
  int warp_size = 64;
  int sm_clock_rate;
  int mem_clock_rate;
  int mem_bus_width;
  HPCC_CHECK_AND_RETURN_NULL(hcDeviceGetAttribute(
      &max_shared_mem, hcDeviceAttributeMaxSharedMemoryPerBlockOptin, device));
  HPCC_CHECK_AND_RETURN_NULL(hcDeviceGetAttribute(
      &max_num_regs, hcDeviceAttributeMaxRegistersPerBlock, device));
  HPCC_CHECK_AND_RETURN_NULL(hcDeviceGetAttribute(
      &multiprocessor_count, hcDeviceAttributeMultiProcessorCount, device));
  HPCC_CHECK_AND_RETURN_NULL(
      hcDeviceGetAttribute(&sm_clock_rate, hcDeviceAttributeClockRate, device));
  HPCC_CHECK_AND_RETURN_NULL(hcDeviceGetAttribute(
      &mem_clock_rate, hcDeviceAttributeMemoryClockRate, device));
  HPCC_CHECK_AND_RETURN_NULL(hcDeviceGetAttribute(
      &mem_bus_width, hcDeviceAttributeMemoryBusWidth, device));

  return Py_BuildValue("{s:i, s:i, s:i, s:i, s:i, s:i, s:i}", "max_shared_mem",
                       max_shared_mem, "max_num_regs", max_num_regs,
                       "multiprocessor_count", multiprocessor_count, "warpSize",
                       warp_size, "sm_clock_rate", sm_clock_rate,
                       "mem_clock_rate", mem_clock_rate, "mem_bus_width",
                       mem_bus_width);
}

static PyObject *loadBinary(PyObject *self, PyObject *args) {
  const char *name;
  const char *data;
  Py_ssize_t data_size;
  int shared;
  int device;
  if (!PyArg_ParseTuple(args, "ss#ii", &name, &data, &data_size, &shared,
                        &device)) {
    return NULL;
  }
  hcFunction_t fun;
  hcModule_t mod;
  int32_t n_regs = 0;
  int32_t n_spills = 0;
  int n_max_threads = 0;
  // create driver handles
  HCcontext pctx = 0;

  Py_BEGIN_ALLOW_THREADS;
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcCtxGetCurrent(&pctx));
  if (!pctx) {
    HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
        hcDevicePrimaryCtxRetain(&pctx, device));
    HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcCtxSetCurrent(pctx));
  }
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcModuleLoadData(&mod, data));
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
      hcModuleGetFunction(&fun, mod, name));
  // get allocated registers and spilled registers from the function
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
      hcFuncGetAttribute(&n_regs, HC_FUNC_ATTRIBUTE_NUM_REGS, fun));
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
      hcFuncGetAttribute(&n_spills, HC_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fun));
  n_spills /= 4;
  // HC_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK
  // returns 512 by default to optimize the performance of the current device
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcFuncGetAttribute(
      &n_max_threads, HC_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fun));
  Py_END_ALLOW_THREADS;

  if (PyErr_Occurred()) {
    return NULL;
  }
  return Py_BuildValue("(KKiii)", (uint64_t)mod, (uint64_t)fun, n_regs,
                       n_spills, n_max_threads);
}

static PyObject *setPrintfFifoSize(PyObject *self, PyObject *args) {
  long size;
  if (!PyArg_ParseTuple(args, "l", &size)) {
    return NULL;
  }
  if (size < 0) {
    PyErr_SetString(PyExc_ValueError, "fifo size must be non-negative");
    return NULL;
  }

  Py_BEGIN_ALLOW_THREADS;

  // Ensure we have an active context.
  HCcontext ctx = NULL;
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcCtxGetCurrent(&ctx));
  if (!ctx) {
    HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
        hcDevicePrimaryCtxRetain(&ctx, /*device=*/0));
    HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(hcCtxSetCurrent(ctx));
  }

  // We can't set the fifo size after running a kernel that calls printf.  This
  // is true even if the set() call is a nop and the new size is the same as the
  // old size.
  //
  // This is unfriendly, so check if the old size matches the new size, and skip
  // the set() call if so.
  size_t oldSize = 0;
  HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
      hcCtxGetLimit(&oldSize, hcLimitPrintfFifoSize));
  if (oldSize != size) {
    HPCC_CHECK_AND_RETURN_NULL_ALLOW_THREADS(
        hcCtxSetLimit(hcLimitPrintfFifoSize, size));
  }

  Py_END_ALLOW_THREADS;
  Py_RETURN_NONE;
}

static PyMethodDef ModuleMethods[] = {
    {"load_binary", loadBinary, METH_VARARGS,
     "Load provided hcfatbin into HPCC driver"},
    {"get_device_properties", getDeviceProperties, METH_VARARGS,
     "Get the properties for a given device"},
    {"set_printf_fifo_size", setPrintfFifoSize, METH_VARARGS,
     "Python interface for hcCtxSetLimit(hcLimitPrintfFifoSize, x), which "
     "controls how many bytes can be streamed from kernels before data starts "
     "being dropped.  This inherits all the limitations of this call; in "
     "particular it's an error to change this value after launching any kernel "
     "that calls printf()."},
    {NULL, NULL, 0, NULL} // sentinel
};

static struct PyModuleDef ModuleDef = {PyModuleDef_HEAD_INIT, "hpcc_utils",
                                       NULL, // documentation
                                       -1,   // size
                                       ModuleMethods};

PyMODINIT_FUNC PyInit_hpcc_utils(void) {
  PyObject *m = PyModule_Create(&ModuleDef);
  if (m == NULL) {
    return NULL;
  }

  PyModule_AddFunctions(m, ModuleMethods);

  return m;
}
