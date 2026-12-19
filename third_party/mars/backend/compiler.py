from triton.backends.compiler import BaseBackend, GPUTarget, Language
from triton._C.libtriton import ir, passes, llvm, mars
try:
    from triton._C.libtriton import hctle
    enable_hctle = True
except ImportError:
    enable_hctle = False
try:
    from triton._C.libtriton import distributed
    enable_dist = True
except ImportError:
    enable_dist = False
from triton import knobs

from dataclasses import dataclass, field
import functools
from typing import Any, Dict, Tuple, Optional
from types import ModuleType
import hashlib
import re
import tempfile
import signal
import os
import subprocess
from pathlib import Path


def min_dot_size(target: GPUTarget):

    def check_dot_compatibility(lhs_type, rhs_type) -> Tuple[int, int, int]:  # [m, n, k]
        lhs_bitwidth = lhs_type.scalar.primitive_bitwidth
        rhs_bitwidth = rhs_type.scalar.primitive_bitwidth
        assert lhs_bitwidth == rhs_bitwidth, "lhs and rhs bitwidth must be the same"
        # For small M/N the input we can still use tensorcores with padding.
        if lhs_bitwidth == 8:
            return (1, 1, 32)
        else:
            return (1, 1, 16)

    return check_dot_compatibility


@functools.lru_cache()
def _path_to_binary(binary: str):
    paths = [
        os.environ.get(f"TRITON_{binary.upper()}_PATH", ""),
        os.path.join(os.path.dirname(__file__), "bin", binary),
    ]

    for bin in paths:
        if os.path.exists(bin) and os.path.isfile(bin):
            result = subprocess.check_output([bin, "--version"], stderr=subprocess.STDOUT)
            if result is not None:
                version = re.search(r".*release (\d+\.\d+).*", result.decode("utf-8"), flags=re.MULTILINE)
                if version is not None:
                    return bin, version.group(1)
    raise RuntimeError(f"Cannot find {binary}")


@functools.lru_cache()
def get_ptxas_version():
    version = subprocess.check_output([_path_to_binary("ptxas")[0], "--version"]).decode("utf-8")
    return version


@functools.lru_cache()
def ptx_get_version(cuda_version) -> int:
    '''
    Get the highest PTX version supported by the current CUDA driver.
    '''
    assert isinstance(cuda_version, str)
    major, minor = map(int, cuda_version.split('.'))
    if major == 12:
        return 80 + minor
    if major == 11:
        return 70 + minor
    if major == 10:
        return 63 + minor
    raise RuntimeError("Triton only support CUDA 10.0 or higher")


@functools.lru_cache(None)
def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def hpcc_get_kernel_name(src: str) -> str:
    '''
    Get kernel name from llvm ir.
    This Kernel name is required when launching the kernel.
    '''
    assert src
    import re
    for line in src.split('\n'):
        line = line.strip()
        if line.startswith('define marsgpu_kernel void @'):
            return re.match(r"define marsgpu_kernel void @(.+?)\(", line).groups()[0]


def parse_option(string):
    return [item for item in string.split(';') if item]


def get_lld_version():
    hpcc_path = os.environ.get('HPCC_PATH')
    assert hpcc_path, "Not found HPCC_PATH"
    lld_path = hpcc_path + "/htgpu_llvm/bin/ld.lld"
    try:
        result = subprocess.run([lld_path, '--version'], capture_output=True, text=True, timeout=10)
        version_output = result.stdout

        version_match = re.search(r'LLD\s+(\d+)\.\d+\.\d+', version_output)
        if not version_match:
            version_match = re.search(r'lld\s+(\d+)\.\d+\.\d+', version_output, re.IGNORECASE)

        if version_match:
            major_version = int(version_match.group(1))
            return major_version
        else:
            return 0

    except FileNotFoundError:
        return 0
    except subprocess.TimeoutExpired:
        return 0
    except Exception:
        return 0


@dataclass(frozen=True)
class HPCCOptions:
    num_warps: int = 4
    num_ctas: int = 1
    num_stages: int = 3
    warp_size: int = 64
    # maxnreg corresponds to the ptx parameter .maxnreg, which controls the
    # maximum number of 32-bit registers used by one thread.
    maxnreg: Optional[int] = None
    cluster_dims: tuple = (1, 1, 1)
    ptx_version: int = None
    ir_override: Optional[str] = None  # filename of a user-defined IR (*.{ttir|ttgir|llir|ptx})
    enable_fp_fusion: bool = True
    supported_fp8_dtypes: Tuple[str] = ("fp8e5", "fp8e4b15", "fp8e4nv")
    deprecated_fp8_dot_operand_dtypes: Tuple[str] = ()
    default_dot_input_precision: str = "tf32"
    allowed_dot_input_precisions: Tuple[str] = ("tf32", "tf32x3", "ieee", 'bf16x3', 'bf16x6')
    launch_cooperative_grid: bool = False
    launch_pdl: bool = False
    max_num_imprecise_acc_default: bool = None
    extern_libs: dict = None
    debug: bool = False
    backend_name: str = 'hpcc'
    sanitize_overflow: bool = True
    arch: str = None
    instrumentation_mode: str = ""
    # HPCC: new args
    pipeline: str = "basic"
    scenario: str = ""
    extra_options: str = ""
    pipeline_load_num: int = -1
    inner_stages: Tuple[int, int] = field(default_factory=lambda: (0, 0))

    def __post_init__(self):
        default_libdir = os.getenv("HPCC_PATH") + '/lib'
        ext_default_libdir = Path(__file__).parent / 'lib'
        extern_libs = {} if self.extern_libs is None else dict(self.extern_libs)
        if not extern_libs.get('libdevice', None):
            # ext_hpcc_mathlib.bc
            env_ext_libdevice_path = os.getenv("TRITON_EXT_LIBDEVICE_PATH", None)
            ext_libdevice_path = env_ext_libdevice_path if env_ext_libdevice_path is not None else str(
                ext_default_libdir) + '/ext_hpcc_mathlib.bc'
            assert os.path.exists(ext_libdevice_path), "ext_hpcc_mathlib.bc do not exit, please check!"
            extern_libs['ext_libdevice'] = ext_libdevice_path
            # hpcc_kernellib.bc
            env_kernel_libdevice_path = os.getenv("TRITON_KERNEL_LIBDEVICE_PATH", None)
            kernel_libdevice_path = env_kernel_libdevice_path if env_kernel_libdevice_path is not None else default_libdir + '/hpcc_kernellib.bc'
            extern_libs['kernel_libdevice'] = kernel_libdevice_path
            # hpcc_mathlib.bc
            env_libdevice_path = os.getenv("TRITON_LIBDEVICE_PATH", None)
            libdevice_path = env_libdevice_path if env_libdevice_path is not None else default_libdir + '/hpcc_mathlib.bc'
            extern_libs['libdevice'] = libdevice_path
        object.__setattr__(self, 'extern_libs', tuple(extern_libs.items()))
        assert self.num_warps > 0 and (self.num_warps & (self.num_warps - 1)) == 0, \
               "num_warps must be a power of 2"

    def hash(self):
        hash_dict = dict(self.__dict__)
        # hash_dict["extern_libs"] = tuple((k, file_hash(v)) for k, v in sorted(hash_dict["extern_libs"]))
        key = "_".join([f"{name}-{val}" for name, val in sorted(hash_dict.items())])
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


class HPCCBackend(BaseBackend):

    @staticmethod
    def supports_target(target: GPUTarget):
        return target.backend == 'hpcc'

    def _parse_arch(self, arch):
        pattern = r"^sm(\d+)$"
        match = re.fullmatch(pattern, arch)
        if not match:
            raise ValueError(f"TRITON_OVERRIDE_ARCH must have the form {pattern}")
        capability = int(match.group(1))
        capability = 89 if (capability == 87 or capability == 89) else capability
        return capability

    def get_target_name(self, options) -> str:
        capability = self._parse_arch(options.arch)
        return f"cuda:{capability}"

    def __init__(self, target: GPUTarget) -> None:
        super().__init__(target)
        self.capability = target.arch
        assert isinstance(self.capability, int)
        self.binary_ext = "hcfatbin"

    def parse_options(self, opts) -> Any:
        args = {'arch': knobs.runtime.override_arch or f"sm{self.target.arch}"}
        args.update({k: opts[k] for k in HPCCOptions.__dataclass_fields__.keys() if k in opts})
        args["max_num_imprecise_acc_default"] = 2**30 if self.capability == 90 else 0
        return HPCCOptions(**args)

    def pack_metadata(self, metadata):
        return (
            metadata.num_warps,
            metadata.num_ctas,
            metadata.shared,
            metadata.cluster_dims[0],
            metadata.cluster_dims[1],
            metadata.cluster_dims[2],
        )

    def get_codegen_implementation(self, options):
        import triton.language.extra.cuda as cuda
        capability = int(self._parse_arch(options.arch))
        codegen_fns = {"min_dot_size": min_dot_size(self.target)}
        return codegen_fns

    def get_module_map(self) -> Dict[str, ModuleType]:
        from triton.language.extra.cuda import libdevice
        return {"triton.language.extra.libdevice": libdevice}

    def load_dialects(self, ctx):
        mars.load_dialects(ctx)
        if enable_dist:
            distributed.ir.load_dialects(ctx)

    @staticmethod
    def make_ttir(mod, metadata, opt):
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        passes.common.add_inliner(pm)
        passes.ttir.add_rewrite_tensor_pointer(pm)
        # if capability // 10 < 9:
        #     passes.ttir.add_rewrite_tensor_descriptor_to_pointer(pm)
        passes.ttir.add_combine(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_reorder_broadcast(pm)
        passes.common.add_cse(pm)
        passes.common.add_licm(pm)
        passes.common.add_symbol_dce(pm)
        passes.ttir.add_loop_unroll(pm)
        pm.run(mod, 'make_ttir')
        return mod

    @staticmethod
    def make_ttgir(mod, metadata, opt, capability):
        assert opt.pipeline_load_num >= -1, "invalid pipeline_load_num value!"
        scenarios = parse_option(opt.scenario)
        disable_prefetch = "unprefetch" in scenarios
        fullstage = "fullstage" in scenarios
        store_coalesce = "storeCoalesce" in scenarios
        reduce_smem_usage = "reduceSmemUsage" in scenarios
        inner_stages = opt.inner_stages
        if len(inner_stages) != 2:
            assert False, "len(inner_stages) must be equal to 2, please check config."
        use_opt_hpcc_mma = True
        use_opt_hpcc_mma = (opt.pipeline != "" and not os.getenv("TRITON_DISABLE_HPCC_OPT_MMA"))
        # TTIR -> TTGIR
        pm = ir.pass_manager(mod.context)
        dump_enabled = pm.enable_debug()
        emuTF32 = False
        passes.ttir.add_convert_to_ttgpuir(pm, f"cuda:{capability}", opt.num_warps, 64, opt.num_ctas)
        # optimize TTGIR
        passes.ttgpuir.add_coalesce(pm)
        passes.ttgpuir.add_f32_dot_tc(pm, emuTF32)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_thread_locality(pm)
        if enable_hctle:
            hctle.passes.add_reject_dot_op(pm)
            hctle.passes.add_early_assign_memory_space(pm)
            hctle.passes.add_select_encodings(pm)
            hctle.passes.add_insert_local_pointer_barriers(pm)
            hctle.passes.add_optimize_local_pointer_loads(pm)
            hctle.passes.add_optimize_local_pointer_stores(pm)
        if opt.pipeline == "cpasync" or opt.pipeline == "cpasync-mixed":
            disable_prefetch = True
            mars.passes.ttgpuir.add_tritonmarsgpu_change_layout_for_int8_pass(pm, opt.num_stages, opt.pipeline)
        mars.passes.ttgpuir.add_accelerate_matmul(pm, opt.num_stages, disable_prefetch, store_coalesce, capability)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        if not os.getenv("TRITON_DISABLE_CONSTANCY_LOAD_LAYOUT_OPT"):
            mars.passes.ttgpuir.add_tritonmarsgpu_change_layout_for_constancy_load_layout(pm)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        if store_coalesce:
            mars.passes.ttgpuir.add_tritonmarsgpu_change_layout_from_repn_to_elemn_pass(pm)
            mars.passes.ttgpuir.add_tritonmarsgpu_optimize_cstore_pass(pm, opt.num_stages)
            passes.ttgpuir.add_remove_layout_conversions(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.common.add_cse(pm)
        passes.ttgpuir.add_fuse_nested_loops(pm)
        passes.common.add_canonicalizer(pm)
        passes.ttir.add_triton_licm(pm)
        passes.common.add_canonicalizer(pm)
        if capability // 10 >= 8:
            passes.ttgpuir.add_combine_tensor_select_and_if(pm)
            if use_opt_hpcc_mma:
                if opt.pipeline == "basic":
                    mars.passes.ttgpuir.add_pipeline_hpcc(pm, opt.num_stages, opt.pipeline_load_num, fullstage, False)
                else:
                    mixed = True if 'mixed' in opt.pipeline else False
                    mars.passes.ttgpuir.add_tritonmarsgpu_addptr_opt_pass(pm, opt.num_stages, fullstage, mixed)
                    passes.ttgpuir.add_remove_layout_conversions(pm)
                    mars.passes.ttgpuir.add_pipeline_async_tn(pm, opt.num_stages, inner_stages[0], inner_stages[1])
                    mars.passes.ttgpuir.add_pipeline_async_tt(pm, opt.num_stages)
                    mars.passes.ttgpuir.add_pipeline_async_base(pm, opt.num_stages, fullstage, mixed)
            else:
                passes.ttgpuir.add_pipeline(pm, opt.num_stages, dump_enabled)
        passes.ttgpuir.add_prefetch(pm)
        passes.ttgpuir.add_optimize_dot_operands(pm, capability >= 80)
        passes.ttgpuir.add_remove_layout_conversions(pm)
        mars.passes.ttgpuir.add_tritonmarsgpu_optimize_smem_usage(pm, reduce_smem_usage)
        passes.ttgpuir.add_reduce_data_duplication(pm)
        passes.ttgpuir.add_reorder_instructions(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        passes.common.add_canonicalizer(pm)
        pm.run(mod, 'make_ttgir')
        return mod

    def gluon_to_ttgir(self, src, metadata, options, capability):
        mod = src
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()

        passes.gluon.add_inliner(pm)
        passes.gluon.add_resolve_auto_encodings(pm)
        passes.common.add_sccp(pm)
        passes.ttir.add_loop_aware_cse(pm)
        passes.gluon.add_canonicalizer(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)

        pm.run(mod, 'gluon_to_ttgir')
        metadata["tensordesc_meta"] = mod.get_tensordesc_metadata()
        return mod

    @staticmethod
    def make_mlir(src, metadata, options, capability):
        # warp-specialization mutates num_warps
        num_warp_groups = src.get_int_attr("triton_gpu.num-warp-groups-per-cta")
        if num_warp_groups is not None:
            metadata["num_warps"] *= num_warp_groups
        mod = src

        # TritonGPU -> LLVM-IR (MLIR)
        pm = ir.pass_manager(mod.context)
        pm.enable_debug()
        # mars.passes.ttgpuir.add_decompose_unsupported_conversions(pm)
        passes.ttgpuir.add_combine_tensor_select_and_if(pm)
        passes.convert.add_scf_to_cf(pm)
        passes.convert.add_index_to_llvmir(pm)
        passes.ttgpuir.add_allocate_shared_memory(pm)
        passes.ttgpuir.add_allocate_global_scratch_memory(pm)
        mars.passes.ttgpuir.add_to_llvmir(pm, capability)
        if enable_dist:
            distributed.passes.ttgpuir.mars.add_distributed_to_llvm(pm, capability)
            mars.passes.ttgpuir.add_builtin_func_to_llvmir(pm)
        passes.convert.add_arith_to_llvmir(pm)
        passes.common.add_canonicalizer(pm)
        passes.common.add_cse(pm)
        passes.common.add_symbol_dce(pm)
        if os.environ.get("TRITON_DISABLE_LINE_INFO", "0") == "0":
            passes.llvmir.add_di_scope(pm)
        pm.run(mod, "make_mlir")

        # Get some metadata
        metadata["shared"] = src.get_int_attr("ttg.shared")
        metadata["global_scratch_size"] = src.get_int_attr("ttg.global_scratch_memory_size")
        metadata["global_scratch_align"] = src.get_int_attr("ttg.global_scratch_memory_alignment")
        metadata["profile_scratch_size"] = src.get_int_attr("ttg.profile_scratch_memory_size") or 0
        metadata["profile_scratch_align"] = src.get_int_attr("ttg.profile_scratch_memory_alignment") or 1

        ret = str(mod)
        return ret

    @staticmethod
    def make_llir(src, metadata, options, capability):
        mlir_opt_path = knobs.mars.mlir_opt_path
        opted_mlir = mars.mlir_opt(src, mlir_opt_path)
        mlir_translate_path = knobs.mars.mlir_translate_path
        llir = mars.translate_mlir_to_llir(opted_mlir, mlir_translate_path)
        if options.extern_libs:
            paths = [path for (name, path) in options.extern_libs]
            hpcc_path = os.environ.get('HPCC_PATH')
            assert hpcc_path, "Not found HPCC_PATH"
            llir = mars.link_extern_libs(llir, paths, hpcc_path)
        metadata["name"] = hpcc_get_kernel_name(llir)
        return llir

    @staticmethod
    def make_hcfatbin(src, metadata, opt, capability):
        htcc_arch = knobs.mars.htcc_path
        scenarios = parse_option(opt.scenario)
        opt_htcc = os.environ.get("TRITON_COMPILER_OPT_PATH")
        htcc_arch = os.environ.get('HPCC_PATH') + "/htgpu_llvm/bin/htcc"
        if opt_htcc:
            htcc_arch = opt_htcc + "/htgpu_llvm/bin/htcc"
        if htcc_arch is None:
            raise RuntimeError('htcc_arch is None (not specified)')
        compile_options = ""
        if (opt.pipeline == "basic" or opt.pipeline == "basic-prefetch") and "mla" not in scenarios:
            compile_options = " -mllvm -marsgpu-sched-regpressure=false "
            if "fullstage" in scenarios:
                compile_options += " -mllvm -marsgpu-vectorize-slp=true -mllvm -marsgpu-igroup "
            else:
                compile_options += " -mllvm -marsgpu-vectorize-slp=true -mllvm -marsgpu-sched-mma-maxnum=3 "
            if "roll" not in scenarios:
                compile_options += " -mllvm -marsgpu-mma-unroll-count=" + str(opt.num_stages) + " "
        elif (opt.pipeline == "cpasync" or opt.pipeline == "cpasync-mixed") and "mla" not in scenarios:
            compile_options = " -mllvm -marsgpu-sched-regpressure=true "
            compile_options += " -mllvm -marsgpu-sinkload=false -mllvm -marsgpu-vectorize-slp=true -mllvm -marsgpu-igroup -mllvm -marsgpu-aggressive-4g-addr-opt=true \
                                -mllvm -marsgpu-shl-add-combine=false -mllvm -misched-postra=true -mllvm -enable-post-misched=true "

            disable_int8_opt = ("disable_int8_opt" in scenarios) or (os.getenv("TRITON_DISABLE_HPCC_COMPILER_INT8_OPT"))
            if not disable_int8_opt:
                compile_options += " -mllvm -marsgpu-slp-vectorize-i8=true"

            if "unroll" in scenarios:
                if opt.pipeline == "cpasync-mixed":
                    compile_options += " -mllvm -marsgpu-mma-unroll-count=" + str(opt.num_stages + 1) + " "
                else:
                    compile_options += " -mllvm -marsgpu-mma-unroll-count=" + str(opt.num_stages) + " "
            if "outerStage2" in scenarios:
                compile_options += " -mllvm -marsgpu-sched-select=marsgpu-minreg "

        if "flashattn-fwd" in scenarios:
            compile_options = " -mllvm -marsgpu-mma-sched=true -mllvm -marsgpu-sched-select=marsgpu-minreg -mllvm -map-use-pk-fma=1 "
        elif "flashattn-bwd" in scenarios:
            compile_options = " -mllvm -marsgpu-sched-regpressure=true "
            compile_options += " -mllvm -marsgpu-sinkload=false -mllvm -marsgpu-vectorize-slp=true "
        if "mla" in scenarios:
            # maybe will change the compile options in mla later
            if opt.num_stages == 2:
                if opt.pipeline == "cpasync":
                    compile_options = " -mllvm -marsgpu-sched-regpressure=true "
                    compile_options += " -mllvm -marsgpu-sinkload=false -mllvm -marsgpu-vectorize-slp=true -mllvm -marsgpu-igroup -mllvm -marsgpu-aggressive-4g-addr-opt=true \
                                        -mllvm -marsgpu-shl-add-combine=false -mllvm -misched-postra=true -mllvm -enable-post-misched=true "

                    if "unroll" in scenarios:
                        compile_options += " -mllvm -marsgpu-mma-unroll-count=" + str(opt.num_stages) + " "
                elif opt.pipeline == "basic" or opt.pipeline == "mixed":
                    compile_options = " -mllvm -marsgpu-mma-sched=true -mllvm -map-use-pk-fma=1 -mllvm -marsgpu-split-regalloc=true -mllvm -marsgpu-aggressive-fold=true \
                                        -mllvm -marsgpu-disable-licm=true "

                else:
                    assert False, "Please set pipeline for mla!"
            else:
                compile_options = " -mllvm -marsgpu-mma-sched=true -mllvm -map-use-pk-fma=1 -mllvm -marsgpu-split-regalloc=true -mllvm -marsgpu-aggressive-fold=true "
        if capability == 86:
            compile_options += " --offload-arch=htcore1500 "
            compile_options += " -mllvm -marsgpu-mma-unroll-policy=false "
        if capability == 89:
            compile_options += " --offload-arch=htcore1600 "
            compile_options += " -mllvm -marsgpu-mma-unroll-policy=false "
        # llvm19 workaround
        llvm_version = get_lld_version()
        if llvm_version == 19:
            compile_options += " -mllvm -marsgpu-merge-copy-postra=false"
            compile_options += " -mllvm --vectorize-slp=false"
            if "disable-live-range-split" in scenarios:
                compile_options += " -mllvm -marsgpu-live-range-split=false"  # TODO(HPCC): workaround for indvarsimplify, use this option to keep same as llvm12.
        # TODO: remove llvm19 workaround for aggressive-4g-addr-opt
        if ("noaddropt" in scenarios) or (os.getenv("TRITON_DISABLE_HPCC_COMPILER_4G_ADDR_OPT")) or capability > 80:
            compile_options = compile_options.replace("-mllvm -marsgpu-aggressive-4g-addr-opt=true ", "")
        compile_options += os.getenv("TRITON_HPCC_COMPILE_EXTRA_OPTIONS", opt.extra_options)
        return mars.translate_llvmir_to_hcfatbin(src, htcc_arch, os.environ.get('HPCC_PATH'), compile_options)

    def add_stages(self, stages, options, language):
        capability = self._parse_arch(options.arch)
        if language == Language.TRITON:
            stages["ttir"] = lambda src, metadata: self.make_ttir(src, metadata, options)
            stages["ttgir"] = lambda src, metadata: self.make_ttgir(src, metadata, options, capability)
        elif language == Language.GLUON:
            stages["ttgir"] = lambda src, metadata: self.gluon_to_ttgir(src, metadata, options, capability)
        stages["mlir"] = lambda src, metadata: self.make_mlir(src, metadata, options, capability)
        stages["llir"] = lambda src, metadata: self.make_llir(src, metadata, options, capability)
        stages["hcfatbin"] = lambda src, metadata: self.make_hcfatbin(src, metadata, options, capability)

    @functools.lru_cache()
    def hash(self):
        htcc_arch = knobs.mars.htcc_path
        if htcc_arch is None:
            raise RuntimeError('htcc_arch is None (not specified)')
        version = subprocess.check_output([htcc_arch, "--version"]).decode("utf-8").split('\n', 1)[0]
        return f'{version}-{self.capability}'
