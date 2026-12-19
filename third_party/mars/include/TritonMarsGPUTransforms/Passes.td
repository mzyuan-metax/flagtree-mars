#ifndef TRITONGPU_PASSES
#define TRITONGPU_PASSES

include "mlir/Pass/PassBase.td"

def TritonMarsGPUAccelerateMatmul : Pass<"tritonmarsgpu-accelerate-matmul", "mlir::ModuleOp"> {
  let summary = "accelerate matmul";

  let description = [{
    Optimize the input/output layout of `dot` instruction to make them compatible hardware accelerators
    (e.g., MARS matrix cores)
  }];

  let constructor = "mlir::createTritonMarsGPUAccelerateMatmulPass()";

  let dependentDialects = [];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"disablePrefetch", "disable-prefetch",
           "bool", /*default*/"false",
           "disablePrefetch">,
    Option<"storeCoalesce", "store-coalesce",
           "bool", /*default*/"false",
           "storeCoalesce">,
    Option<"computeCapability", "compute-capability",
           "int32_t", /*default*/"80",
           "computeCapability">
    ];
}


def TritonMarsGPUPipelineHPCC : Pass<"tritonmarsgpu-pipeline-hpcc", "mlir::ModuleOp"> {
  let summary = "pipeline-hpcc";

  let description = [{
  }];

  let constructor = "mlir::createTritonMarsGPUPipelineHPCCPass()";

  let dependentDialects = [];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"pipelineLoadNum", "pipeline-load-num",
           "int32_t", /*default*/"-1",
           "number of pipeline load">,
    Option<"isFullStage", "is-full-stage",
           "bool", /*default*/"false",
           "enable full stages">,
    Option<"isSingleShm", "is-single-shm",
           "bool", /*default*/"false",
           "enable single shared memory">
  ];
}

def TritonMarsGPUPipelineAsyncNT : Pass<"tritonmarsgpu-pipeline-async-nt", "mlir::ModuleOp"> {
  let summary = "pipeline-async-nt";

  let description = [{
    The pipeline which supports InsertSliceAsyncOp, recommanded order of A, B input matrix is NT.
  }];

  let constructor = "mlir::createTritonMarsGPUPipelineAsyncBasePass()";

  let dependentDialects = [];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"isFullStage", "is-full-stage",
           "bool", /*default*/"false",
           "enable full stages">,
    Option<"mixed", "mixed",
           "bool", /*default*/"false",
           "do reg pipeline">,
  ];
}

def TritonMarsGPUPipelineAsyncTN : Pass<"tritonmarsgpu-pipeline-async-tn", "mlir::ModuleOp"> {
  let summary = "pipeline-async-tn";

  let description = [{
    The pipeline which supports InsertSliceAsyncOp, this pipeline requires that the order of
    A, B input matrix is TN.
  }];

  let constructor = "mlir::createTritonMarsGPUPipelineAsyncTNPass()";

  let dependentDialects = [];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"innerStageM", "inner-stage-M",
           "int32_t", /*default*/"0",
           "number of pipeline inner stage of M">,
    Option<"innerStageN", "inner-stage-N",
           "int32_t", /*default*/"0",
           "number of pipeline inner stage of N">
  ];
}

def TritonMarsGPUPipelineAsyncTT : Pass<"tritonmarsgpu-pipeline-async-tt", "mlir::ModuleOp"> {
  let summary = "pipeline-async-tt";

  let description = [{
    The pipeline which supports InsertSliceAsyncOp, this pipeline requires that the order of
    A, B input matrix is TT.
  }];

  let constructor = "mlir::createTritonMarsGPUPipelineAsyncTTPass()";

  let dependentDialects = [];

  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
  ];
}

def TritonMarsGPUChangeLayoutFromRepNToElemN: Pass<"tritonmarsgpu-change-layout-from-elemn-to-repn", "mlir::ModuleOp"> {
  let summary = "change layout from repN to elemN";

  let description = "Change Blockedlayout from repN to elemN";

  let constructor = "mlir::createTritonMarsGPUChangeLayoutFromRepNToElemNPass()";

  let dependentDialects = [];
}

def TritonMarsGPUChangeLayoutForConstancyLoad: Pass<"tritonmarsgpu-change-layout-for-constancy-load", "mlir::ModuleOp"> {
  let summary = "find and change to globally optimal layout for loadOp with constancy along contiguous dimension";

  let description = "find and change to globally optimal layout for loadOp with constancy along contiguous dimension";

  let constructor = "mlir::createTritonMarsGPUChangeLayoutForConstancyLoadPass()";

  let dependentDialects = [];
}

def TritonMarsGPUOptimizeCStorePass: Pass<"tritonmarsgpu-optimize-cstore-pass", "mlir::ModuleOp"> {
  let summary = "eliminate convertlayout for optimize cstore";

  let description = "Eliminate convertlayout for optimize cstore";

  let constructor = "mlir::createTritonMarsGPUOptimizeCStorePass()";

  let dependentDialects = [];
  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
  ];
}

def TritonMarsGPUOptimizeSmemUsage: Pass<"tritonmarsgpu-optimize-smem-usage", "mlir::ModuleOp"> {
  let summary = "Reduce convertlayout swizzle smem cost";

  let description = "Reduce convertlayout swizzle smem cost";

  let constructor = "mlir::createTritonMarsGPUOptimizeSmemUsage()";

  let dependentDialects = [];
  let options = [
    Option<"forceNoVectorize", "force-no-vectorize",
           "bool", /*default*/"false",
           "force lds/sts vec size to be 1 in specific convertLayout case">,
  ];
}

def TritonMarsGPUChangeLayoutForInt8: Pass<"tritonmarsgpu-change-layout-for-int8", "mlir::ModuleOp"> {
  let summary = "change convertlayout for int8";

  let description = "Change convertlayout for int8";

  let constructor = "mlir::createTritonMarsGPUChangeLayoutForInt8Pass()";

  let dependentDialects = [];
  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"pipeline", "pipeline",
           "std::string", /*default=*/"std::string{}",
           "name of pipeline.">,
  ];
}

def TritonMarsGPUAddPtrOptPass: Pass<"tritonmarsgpu-addptr-opt-pass", "mlir::ModuleOp"> {
  let summary = "optimize addptr for pipeline";

  let description = "Optimize addptr for pipeline";

  let constructor = "mlir::createTritonMarsGPUAddPtrOptPass()";

  let dependentDialects = [];
  let options = [
    Option<"numStages", "num-stages",
           "int32_t", /*default*/"2",
           "number of pipeline stages">,
    Option<"isFullStage", "is-full-stage",
           "bool", /*default*/"false",
           "enable full stages">,
    Option<"mixed", "mixed",
           "bool", /*default*/"false",
           "do reg pipeline">,
  ];
}

def TritonMarsGPUChangeTransOpGraph: Pass<"tritonmarsgpu-change-transop-graph", "mlir::ModuleOp"> {
  let summary = "Change TransOp graph";

  let description = "Change TransOp graph";

  let constructor = "mlir::createTritonMarsGPUChangeTransOpGraphPass()";

  let dependentDialects = [];
}

#endif
