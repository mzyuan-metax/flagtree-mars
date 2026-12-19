#include "TritonMarsGPUToLLVM/Passes.h"
#include "TritonMarsGPUTransforms/Passes.h"
#include "mlir/Dialect/LLVMIR/HPCCDialect.h"
#include "mlir/Pass/PassManager.h"
#include "passes.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/Support/FileUtilities.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include <fstream>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

namespace py = pybind11;

void init_triton_mars_passes_ttgpuir(py::module &&m) {
  using namespace mlir::triton;
  m.def("add_to_llvmir", [](mlir::PassManager &pm, int32_t capability) {
    pm.addPass(
        mlir::triton::MARS::createConvertTritonGPUToLLVMPass(capability));
  });
  m.def("add_builtin_func_to_llvmir", [](mlir::PassManager &pm) {
    pm.addPass(mlir::triton::MARS::createConvertBuiltinFuncToLLVMPass());
  });
  ADD_PASS_WRAPPER_4("add_accelerate_matmul",
                     mlir::createTritonMarsGPUAccelerateMatmulPass, int, bool,
                     bool, int);
  ADD_PASS_WRAPPER_4("add_pipeline_hpcc",
                     mlir::createTritonMarsGPUPipelineHPCCPass, int, int, bool,
                     bool);
  ADD_PASS_WRAPPER_3("add_pipeline_async_base",
                     mlir::createTritonMarsGPUPipelineAsyncBasePass, int, bool,
                     bool);
  ADD_PASS_WRAPPER_3("add_pipeline_async_tn",
                     mlir::createTritonMarsGPUPipelineAsyncTNPass, int, int,
                     int);
  ADD_PASS_WRAPPER_1("add_pipeline_async_tt",
                     mlir::createTritonMarsGPUPipelineAsyncTTPass, int);
  ADD_PASS_WRAPPER_0("add_tritonmarsgpu_change_layout_from_repn_to_elemn_pass",
                     mlir::createTritonMarsGPUChangeLayoutFromRepNToElemNPass);
  ADD_PASS_WRAPPER_1("add_tritonmarsgpu_optimize_cstore_pass",
                     mlir::createTritonMarsGPUOptimizeCStorePass, int);
  ADD_PASS_WRAPPER_2("add_tritonmarsgpu_change_layout_for_int8_pass",
                     mlir::createTritonMarsGPUChangeLayoutForInt8Pass, int,
                     const std::string);
  ADD_PASS_WRAPPER_0(
      "add_tritonmarsgpu_change_layout_for_constancy_load_layout",
      mlir::createTritonMarsGPUChangeLayoutForConstancyLoadPass);
  ADD_PASS_WRAPPER_0("add_tritonmarsgpu_change_transop_graph_pass",
                     mlir::createTritonMarsGPUChangeTransOpGraphPass);
  ADD_PASS_WRAPPER_3("add_tritonmarsgpu_addptr_opt_pass",
                     mlir::createTritonMarsGPUAddPtrOptPass, int, bool, bool);
  ADD_PASS_WRAPPER_1("add_tritonmarsgpu_optimize_smem_usage",
                     mlir::createTritonMarsGPUOptimizeSmemUsage, bool);
}

void init_triton_mars(py::module &&m) {
  auto passes = m.def_submodule("passes");
  init_triton_mars_passes_ttgpuir(passes.def_submodule("ttgpuir"));

  // load dialects
  m.def("load_dialects", [](mlir::MLIRContext &context) {
    mlir::DialectRegistry registry;
    registry.insert<mlir::HPCC::HPCCDialect>();
    context.appendDialectRegistry(registry);
    context.loadAllAvailableDialects();
  });

  m.def(
      "mlir_opt",
      [](const std::string mlir_src, std::string mlir_opt) -> py::object {
        llvm::SmallString<64> fsrc;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-src", "ll", fsrc);
        const char *_fsrc = fsrc.c_str();
        llvm::FileRemover srcRemover(fsrc);

        std::ofstream ofs(_fsrc);
        ofs << mlir_src << std::endl;
        ofs.close();

        llvm::SmallString<64> flog;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-log", "", flog);
        const char *_flog = flog.c_str();
        llvm::FileRemover logRemover(flog);

        llvm::SmallString<64> fdst;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-dst", "", fdst);
        const char *_fdst = fdst.c_str();
        llvm::FileRemover dstRemover(fdst);
        std::string mlir_opt_options =
            " -split-input-file -allow-unregistered-dialect -eliminate-empty-tensors \
                              --convert-scf-to-cf --convert-cf-to-llvm --buffer-hoisting --buffer-loop-hoisting --buffer-results-to-out-params  \
                              --drop-equivalent-buffer-results --promote-buffers-to-stack --convert-linalg-to-parallel-loops ";

        std::string cmd = mlir_opt + mlir_opt_options + _fsrc + " -o " + _fdst +
                          " 2> " + _flog;
        if (std::getenv("TRITON_PRINT_COMPILE_OPTIONS")) {
          llvm::outs() << "mlir_opt compile options:" << cmd << "\n";
          srcRemover.releaseFile(); // don't remove src file for debug
        }
        int err;
        err = system(cmd.c_str());
        if (err != 0) {
          std::ifstream _log(_flog);
          std::string log(std::istreambuf_iterator<char>(_log), {});
          throw std::runtime_error("Internal Triton mlir opt error: \n" + log);
        }

        std::ifstream _fdst_stream(_fdst);
        std::string result(std::istreambuf_iterator<char>(_fdst_stream), {});
        _fdst_stream.close();
        py::str result_py(result);
        return std::move(result_py);
      });

  m.def(
      "translate_mlir_to_llir",
      [](const std::string mlir_src, std::string mlir_translate) -> py::object {
        llvm::SmallString<64> fsrc;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-src", "ll", fsrc);
        const char *_fsrc = fsrc.c_str();
        llvm::FileRemover srcRemover(fsrc);

        std::ofstream ofs(_fsrc);
        ofs << mlir_src << std::endl;
        ofs.close();

        llvm::SmallString<64> flog;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-log", "", flog);
        const char *_flog = flog.c_str();
        llvm::FileRemover logRemover(flog);

        llvm::SmallString<64> fdst;
        llvm::sys::fs::createTemporaryFile("compile-hpcc-dst", "", fdst);
        const char *_fdst = fdst.c_str();
        llvm::FileRemover dstRemover(fdst);

        std::string cmd =
            mlir_translate +
            " -mlir-to-llvmir -split-input-file -verify-diagnostics " + _fsrc +
            " -o " + _fdst + " 2> " + _flog;
        if (std::getenv("TRITON_PRINT_COMPILE_OPTIONS")) {
          llvm::outs() << "mlir_translate compile options:" << cmd << "\n";
          srcRemover.releaseFile(); // don't remove src file for debug
        }
        int err;
        err = system(cmd.c_str());
        if (err != 0) {
          std::ifstream _log(_flog);
          std::string log(std::istreambuf_iterator<char>(_log), {});
          throw std::runtime_error(
              "Internal Triton translate mlir to llir error: \n" + log);
        }

        std::ifstream _fdst_stream(_fdst);
        std::string result(std::istreambuf_iterator<char>(_fdst_stream), {});
        _fdst_stream.close();
        py::str result_py(result);
        return std::move(result_py);
      });

  m.def("translate_llvmir_to_hcfatbin",
         [](const std::string llvmIR, std::string htcc_arch,
            std::string hpcc_path, std::string extra_option) -> py::object {
          // compile llvmir with htcc
          llvm::SmallString<64> fsrc;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-src", "ll", fsrc);
          const char *_fsrc = fsrc.c_str();
          llvm::FileRemover srcRemover(fsrc);

          llvm::SmallString<64> flog;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-log", "", flog);
          const char *_flog = flog.c_str();
          llvm::FileRemover logRemover(flog);

          llvm::SmallString<64> fbin;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-dst", "fatbin",
                                             fbin);
          const char *_fbin = fbin.c_str();
          llvm::FileRemover binRemover(fbin);

          std::ofstream ofs(_fsrc);
          ofs << llvmIR << std::endl;
          ofs.close();

          std::string cmd;
          std::string dump_str;
          std::string opt_str;
          // NOTE: htcc does not support '--keep'; intermediate sources are
          // kept for debugging via TRITON_PRINT_COMPILE_OPTIONS instead.
          dump_str = " --fatbin ";
          if (std::getenv("TRITON_ENABLE_COMPILER_OPT")) {
            opt_str = " -mllvm -marsgpu-sched-regpressure=false -mllvm "
                      "-marsgpu-PostRA-Scheduler=false -mllvm "
                      "-marsgpu-mma-sched=true ";
          } else {
            opt_str = "";
          }

          if (std::getenv("TRITON_DISABLE_BSM_OFFSET_0") != nullptr) {
            cmd = htcc_arch + dump_str + _fsrc + extra_option + opt_str +
                  " -hpcc-link -mllvm -marsgpu-disable-bsm-offset=0 "
                  "-input-is-device --hpcc-path " +
                  hpcc_path + " -mllvm -inputFuncBC=" + hpcc_path +
                  "/lib/hpcc_kernellib.bc" + " -o " + _fbin + " 2> " + _flog;
          } else {
            cmd = htcc_arch + dump_str + _fsrc + extra_option + opt_str +
                  " -hpcc-link -mllvm -marsgpu-disable-bsm-offset=1 "
                  "-input-is-device --hpcc-path " +
                  hpcc_path + " -mllvm -inputFuncBC=" + hpcc_path +
                  "/lib/hpcc_kernellib.bc" + " -o " + _fbin + " 2> " + _flog;
          }
          if (std::getenv("TRITON_PRINT_COMPILE_OPTIONS")) {
            llvm::outs() << "htcc compile options:" << cmd << "\n";
            srcRemover.releaseFile(); // don't remove src file for debug
          }
          int err;
          {
            // Release the GIL only around the (slow) compiler invocation;
            // Python objects must only be created while the GIL is held.
            py::gil_scoped_release allow_threads;
            err = system(cmd.c_str());
          }
          if (err != 0) {
            std::ifstream _log(_flog);
            std::string log(std::istreambuf_iterator<char>(_log), {});
            throw std::runtime_error("Internal Triton llir codegen error: \n" +
                                     log);
          }
          std::ifstream _fatbin(_fbin, std::ios::binary);
          std::string fatbin(std::istreambuf_iterator<char>(_fatbin), {});
          _fatbin.close();
          py::bytes bytes(fatbin);
          return std::move(bytes);
        });

  m.def("link_extern_libs",
        [](const std::string llvmIR, const std::vector<std::string> &paths,
           const std::string hpcc_path) -> py::object {
          std::string path;
          for (auto p : paths) {
            path += p + " ";
          }

          llvm::SmallString<64> fsrc;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-src", "ll", fsrc);
          const char *_fsrc = fsrc.c_str();
          llvm::FileRemover srcRemover(fsrc);

          std::ofstream ofs(_fsrc);
          ofs << llvmIR << std::endl;
          ofs.close();

          llvm::SmallString<64> flog;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-log", "", flog);
          const char *_flog = flog.c_str();
          llvm::FileRemover logRemover(flog);

          llvm::SmallString<64> fbc;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-bc", "bc", fbc);
          const char *_fbc = fbc.c_str();
          llvm::FileRemover bcRemover(fbc);

          llvm::SmallString<64> fdst;
          llvm::sys::fs::createTemporaryFile("compile-hpcc-dst", "ll", fdst);
          const char *_fdst = fdst.c_str();
          llvm::FileRemover dstRemover(fdst);

          std::string link = hpcc_path + "/htgpu_llvm/bin/llvm-link ";
          std::string dis = hpcc_path + "/htgpu_llvm/bin/llvm-dis ";

          // link as bc
          std::string link_cmd = link + _fsrc + " " + path +
                                 " --only-needed -o " + _fbc + " 2> " + _flog;
          int err;
          err = system(link_cmd.c_str());
          if (err != 0) {
            std::ifstream _log(_flog);
            std::string log(std::istreambuf_iterator<char>(_log), {});
            throw std::runtime_error("Internal Triton link error: \n" + log);
          }

          // dis as llir
          std::string dis_cmd = dis + _fbc + " -o " + _fdst + " 2> " + _flog;
          err = system(dis_cmd.c_str());
          if (err != 0) {
            std::ifstream _log(_flog);
            std::string log(std::istreambuf_iterator<char>(_log), {});
            throw std::runtime_error("Internal Triton dis error: \n" + log);
          }

          std::ifstream _fdst_stream(_fdst);
          std::string result(std::istreambuf_iterator<char>(_fdst_stream), {});
          _fdst_stream.close();
          py::str result_py(result);
          return std::move(result_py);
        });
}
