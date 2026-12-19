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
using ::mlir::triton::gpu::BlockedEncodingAttr;
using ::mlir::triton::gpu::HPCCMmaEncodingAttr;
namespace ttg = triton::gpu;
namespace tt = triton;

#define int_attr(num) builder.getI64IntegerAttr(num)

#define GEN_PASS_CLASSES
#include "TritonMarsGPUTransforms/Passes.h.inc"

struct TritonMarsGPUPipelineAsyncTTPass
    : public TritonMarsGPUPipelineAsyncTTBase<
          TritonMarsGPUPipelineAsyncTTPass> {
  TritonMarsGPUPipelineAsyncTTPass() = default;
  TritonMarsGPUPipelineAsyncTTPass(int numStages) {
    this->numStages = numStages;
  }

  void runOnOperation() override { return; }
};

std::unique_ptr<Pass>
mlir::createTritonMarsGPUPipelineAsyncTTPass(int numStages) {
  return std::make_unique<TritonMarsGPUPipelineAsyncTTPass>(numStages);
}
