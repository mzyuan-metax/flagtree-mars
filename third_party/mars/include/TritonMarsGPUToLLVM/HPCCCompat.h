#ifndef TRITON_MARS_GPULLVM_HPCC_COMPAT_H
#define TRITON_MARS_GPULLVM_HPCC_COMPAT_H

// Compatibility helpers for the Mars backend lowering: bf16 <-> fp32
// conversions implemented with standard LLVM dialect integer/bitcast ops
// (portable across targets; exact widening, round-to-nearest-even narrowing).

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"

namespace mlir::LLVM::MARS {

/// Widen bf16 to fp32 (exact: bf16 is the top 16 bits of fp32).
inline Value convertBf16ToFp32(Location loc, OpBuilder &rewriter, Value v) {
  MLIRContext *ctx = loc.getContext();
  auto i16Ty = IntegerType::get(ctx, 16);
  auto i32Ty = IntegerType::get(ctx, 32);
  Value bits = rewriter.create<LLVM::BitcastOp>(loc, i16Ty, v);
  Value ext = rewriter.create<LLVM::ZExtOp>(loc, i32Ty, bits);
  Value shifted = rewriter.create<LLVM::ShlOp>(
      loc, i32Ty, ext,
      rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                        rewriter.getI32IntegerAttr(16)));
  return rewriter.create<LLVM::BitcastOp>(loc, Float32Type::get(ctx), shifted);
}

/// Narrow fp32 to bf16 with round-to-nearest-even (integer-op based).
inline Value convertFp32ToBf16Impl(Location loc, OpBuilder &rewriter, Value v) {
  MLIRContext *ctx = loc.getContext();
  auto i16Ty = IntegerType::get(ctx, 16);
  auto i32Ty = IntegerType::get(ctx, 32);
  Value asInt = rewriter.create<LLVM::BitcastOp>(loc, i32Ty, v);
  Value high16 = rewriter.create<LLVM::LShrOp>(
      loc, i32Ty, asInt,
      rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                        rewriter.getI32IntegerAttr(16)));
  Value sticky = rewriter.create<LLVM::AndOp>(
      loc, i32Ty, high16,
      rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                        rewriter.getI32IntegerAttr(1)));
  Value rounded = rewriter.create<LLVM::AddOp>(
      loc, i32Ty, asInt,
      rewriter.create<LLVM::AddOp>(
          loc, i32Ty,
          rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                            rewriter.getI32IntegerAttr(32767)),
          sticky));
  Value high = rewriter.create<LLVM::LShrOp>(
      loc, i32Ty, rounded,
      rewriter.create<LLVM::ConstantOp>(loc, i32Ty,
                                        rewriter.getI32IntegerAttr(16)));
  Value bits = rewriter.create<LLVM::TruncOp>(loc, i16Ty, high);
  return rewriter.create<LLVM::BitcastOp>(loc, BFloat16Type::get(ctx), bits);
}

inline Value convertFp32ToBf16(Location loc, Operation *op,
                               OpBuilder &rewriter, Value v) {
  (void)op;
  return convertFp32ToBf16Impl(loc, rewriter, v);
}

/// Overload accepting an explicit rounding mode. The integer-op path above
/// implements round-to-nearest-even; the mode argument is currently ignored.
template <typename RoundingT>
inline Value convertFp32ToBf16(Location loc, Operation *op,
                               OpBuilder &rewriter, Value v, RoundingT rounding) {
  (void)op;
  (void)rounding;
  return convertFp32ToBf16Impl(loc, rewriter, v);
}

} // namespace mlir::LLVM::MARS

#endif // TRITON_MARS_GPULLVM_HPCC_COMPAT_H
