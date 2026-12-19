#ifndef TRITON_DIALECT_TRITONMarsGPU_TRANSFORMS_PASSES_H_
#define TRITON_DIALECT_TRITONMarsGPU_TRANSFORMS_PASSES_H_

#include "mlir/Pass/Pass.h"

namespace mlir {

std::unique_ptr<Pass> createTritonMarsGPUAccelerateMatmulPass(
    int numStages = 2, bool disablePrefetch = false, bool storeCoalesce = false,
    int computeCapability = 80);

std::unique_ptr<Pass> createTritonMarsGPUPipelineHPCCPass(
    int numStages = 2, int pipelineLoadNum = -1, bool isFullStage = false,
    bool isSingleShm = false);

std::unique_ptr<Pass> createTritonMarsGPUPipelineAsyncBasePass(
    int numStages = 2, bool isFullStage = false, bool mixed = false);
std::unique_ptr<Pass>
createTritonMarsGPUPipelineAsyncTNPass(int numStages = 2, int innerStageM = 0,
                                        int innerStageN = 0);
std::unique_ptr<Pass>
createTritonMarsGPUPipelineAsyncTTPass(int numStages = 2);
std::unique_ptr<Pass>
createTritonMarsGPUAddPtrOptPass(int numStages = 2, bool isFullStage = false,
                                  bool mixed = false);

std::unique_ptr<Pass> createTritonMarsGPUChangeTransOpGraphPass();

std::unique_ptr<Pass> createTritonMarsGPUChangeLayoutFromRepNToElemNPass();

std::unique_ptr<Pass> createTritonMarsGPUChangeLayoutForConstancyLoadPass();

std::unique_ptr<Pass> createTritonMarsGPUOptimizeCStorePass(int numStages = 2);

std::unique_ptr<Pass> createTritonMarsGPUChangeLayoutForInt8Pass(
    int numStages = 2, std::string pipeline = std::string());

std::unique_ptr<Pass>
createTritonMarsGPUOptimizeSmemUsage(bool forceNoVectorize = false);

/// Generate the code for registering passes.
#define GEN_PASS_REGISTRATION
#include "TritonMarsGPUTransforms/Passes.h.inc"

} // namespace mlir
#endif
