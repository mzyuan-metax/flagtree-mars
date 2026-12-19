add_triton_library(TritonMarsGPUToLLVM
    ConvertLayoutOpToLLVM.cpp
    DotOpToLLVM/MMAHPCC.cpp
    DotOpToLLVM.cpp
    ElementwiseOpToLLVM.cpp
    LoadStoreOpToLLVM.cpp
    BarrierOpToLLVM.cpp
    TritonGPUToLLVM.cpp
    HistogramOpToLLVM.cpp
    SPMDOpToLLVM.cpp
    ScanOpToLLVM.cpp
    ReduceOpToLLVM.cpp
    TensorPtrOpsToLLVM.cpp
    Utility.cpp
    TargetInfo.cpp
    ViewOpToLLVM.cpp
    MemoryOpToLLVM.cpp
    Fp4ToFpScaledOpToLLVM.cpp
    BuiltinFuncToLLVMExt.cpp

    DEPENDS
    TritonMarsGPUTransformsIncGen
    TritonMarsGPUConversionPassIncGen

    LINK_LIBS PUBLIC
    TritonGPUToLLVM
)
