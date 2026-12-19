
add_triton_library(TritonMarsGPUTransforms
  AccelerateMARSMatmul.cpp
  HPCCCommon.cpp
  PipelineHPCCBasic.cpp
  PipelineAsyncBase.cpp
  PipelineAsyncTN.cpp
  PipelineAsyncTT.cpp
  ChangeLayoutFromRepNToElemN.cpp
  OptimizeCStorePass.cpp
  OptimizeSmemUsage.cpp
  ChangeLayoutForInt8.cpp
  ChangeLayoutForConstancyLoad.cpp
  AddPtrOpt.cpp
  ChangeTransOpGraph.cpp

  DEPENDS
  TritonMarsGPUTransformsIncGen
  TritonGPUIR
)

target_include_directories(TritonMarsGPUTransforms PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../../include)
target_include_directories(TritonMarsGPUTransforms PUBLIC ${CMAKE_CURRENT_BINARY_DIR}/../../include)
