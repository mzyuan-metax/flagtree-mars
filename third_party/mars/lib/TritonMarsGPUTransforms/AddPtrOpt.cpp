
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "triton/Analysis/AxisInfo.h"
#include "triton/Analysis/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Passes.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "llvm/ADT/MapVector.h"
#ifdef USE_HPCC
#include "TritonMarsGPUTransforms/HPCCCommon.h"
#include "TritonMarsGPUTransforms/Passes.h"
#endif

using llvm::MapVector;
using namespace mlir;
namespace ttg = triton::gpu;
namespace tt = mlir::triton;

#define GEN_PASS_CLASSES
#include "TritonMarsGPUTransforms/Passes.h.inc"
struct TritonMarsGPUAddPtrOptPass
    : public TritonMarsGPUAddPtrOptPassBase<TritonMarsGPUAddPtrOptPass> {
  TritonMarsGPUAddPtrOptPass() = default;
  TritonMarsGPUAddPtrOptPass(int numStages, bool isFullStage, bool mixed) {
    this->numStages = numStages;
    this->isFullStage = isFullStage;
    this->mixed = mixed;
  }
  void runOnOperation() override { return; }
};

std::unique_ptr<Pass> mlir::createTritonMarsGPUAddPtrOptPass(int numStages,
                                                              bool isFullStage,
                                                              bool mixed) {
  return std::make_unique<TritonMarsGPUAddPtrOptPass>(numStages, isFullStage,
                                                       mixed);
}
