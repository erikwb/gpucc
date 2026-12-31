CC := gcc
HOST_ARCH := $(shell uname -m)
AURORA_HIP ?= $(if $(shell command -v nvcc 2>/dev/null),0,1)

ifeq ($(HOST_ARCH),x86_64)
HOST_XCOMPILER := -Xcompiler -O3,-mavx2
else
HOST_XCOMPILER := -Xcompiler -O3
endif

ifeq ($(AURORA_HIP),1)
HIPCC ?= $(firstword $(wildcard $(AURORA_HIP_DIR)/tools/hipcc ../aurora-hip/tools/hipcc) hipcc)
NVCC := AURORA_HIP_CLANG_SPV=1 $(HIPCC)
GPU_ARCH_FLAG :=
else
NVCC := nvcc
GPU_ARCH ?= $(shell nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '.' | sed 's/^/sm_/' | grep -E '^sm_[0-9]+$$' || echo sm_75)
GPU_ARCH_FLAG := -arch=$(GPU_ARCH)
endif
NVCC_FLAGS := -O2 --ptxas-options=-O1 $(GPU_ARCH_FLAG) -std=c++17

OBJS := build/frontend.o build/arch_abc.o build/arch_d.o build/main.o

all: build/gpucc build/gpucc-client

build:
	mkdir -p build

build/gpucc-client: src/gpucc_client.c | build
	$(CC) -O2 -Wall -Wextra $< -o $@

build/frontend.o: src/frontend.cu src/common.cuh src/compiler_api.hpp src/gpu_preprocess.cuh src/gpu_lexer.cuh src/gpu_struct_index.cuh src/gpu_cxx.cuh src/gpu_a64_mangle.cuh src/gpu_rust.cuh src/rust_cfg.hpp | build
	$(NVCC) -O3 --ptxas-options=-O3 $(GPU_ARCH_FLAG) -std=c++17 -c $< -o $@

build/arch_abc.o: src/arch_abc.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_elf.cuh src/gpu_elf_format.cuh src/gpu_a64_dwarf.cuh src/gpu_a64_module_asm.cuh | build
	$(NVCC) $(NVCC_FLAGS) -c $< -o $@

build/arch_d.o: src/arch_d.cu src/common.cuh src/compiler_api.hpp src/gpu_x86_enc.cuh src/gpu_types.cuh src/gpu_decl_pass.cuh src/gpu_func_codegen.cuh src/gpu_ir.cuh src/gpu_aarch64.cuh $(wildcard src/gpu_a64_*.cuh) src/gpu_parse_lean.cuh src/gpu_elf.cuh src/gpu_elf_format.cuh src/host_asm_emit.hpp src/host_mini_x86_asm.hpp src/host_elf_merge.hpp | build
	$(NVCC) -O3 $(HOST_XCOMPILER) --ptxas-options=-O2 $(GPU_ARCH_FLAG) -std=c++17 -c $< -o $@

build/main.o: src/main.cu src/arm64_cxx_dirs.hpp src/rust_cfg.hpp src/common.cuh src/compiler_api.hpp src/host_vfs.hpp src/gpu_elf_format.cuh src/gpu_a64_data_asm.cuh src/gpu_a64_text_asm.cuh | build
	$(NVCC) -O3 $(HOST_XCOMPILER) --ptxas-options=-O1 $(GPU_ARCH_FLAG) -std=c++17 -c $< -o $@

build/gpucc: $(OBJS)
	$(NVCC) $(NVCC_FLAGS) $(OBJS) -o $@

test: all
	./tests/preprocess-stringify.sh
	./tests/expression-depth.sh
	@echo "==> Running C99 torture suite (Arch D)..."
	./build/gpucc tests/c99_torture.c -lm -o build/test_c99_torture && ./build/test_c99_torture
	@echo "==> Running kernel features test suite..."
	./build/gpucc -D__GNUC__=13 -funsigned-char tests/kernel_features_test.c -o build/test_kernel_features && ./build/test_kernel_features
	@echo "==> Running inline asm torture suite..."
	./build/gpucc tests/asm_torture.c -o build/test_asm_torture && ./build/test_asm_torture
	@echo "==> All test suites passed!"

clean:
	rm -rf build/*.o build/gpucc build/gpucc-client build/test_* build/native-a64-bin

.PHONY: all test clean native-a64-shims

native-a64-shims: | build
ifeq ($(HOST_ARCH),aarch64)
	@sh scripts/native-a64-shims.sh build/native-a64-bin
endif

ifeq ($(HOST_ARCH),aarch64)
TEST_A64_PATH := $(CURDIR)/build/native-a64-bin:$(PATH)
else
TEST_A64_PATH := $(PATH)
endif

.PHONY: test-aarch64
test-aarch64: all native-a64-shims
	@set -e; export PATH="$(TEST_A64_PATH)"; \
	./tests/expression-depth.sh aarch64; \
	./tests/aarch64/run.sh; \
	./tests/aarch64/debug.sh; \
	./tests/aarch64/diagnostics.sh; \
	./tests/aarch64/format-level.sh; \
	./tests/aarch64/attributes.sh; \
	./tests/aarch64/noreturn.sh; \
	./tests/aarch64/fields.sh; \
	./tests/aarch64/large-switch.sh; \
	./tests/aarch64/ratio.sh; \
	./tests/aarch64/enum-bits.sh; \
	./tests/aarch64/small-memory.sh; \
	./tests/aarch64/zero-aggregate.sh; \
	./tests/aarch64/short-circuit.sh; \
	./tests/aarch64/prototype-linkage.sh; \
	./tests/aarch64/tls.sh; \
	./tests/aarch64/data-asm.sh; \
	./tests/aarch64/module-asm.sh; \
	./tests/aarch64/cxx.sh; \
	./tests/aarch64/rust.sh ./build/gpucc; \
	./tests/aarch64/literals.sh; \
	./tests/aarch64/compound.sh; \
	./tests/aarch64/nested-abi.sh; \
	./tests/aarch64/empty-abi.sh; \
	./tests/aarch64/many-args.sh; \
	./tests/aarch64/alternatives.sh; \
	./tests/aarch64/linux-kernel-asm.sh; \
	./tests/aarch64/parallel-parse-canon.sh; \
	./tests/aarch64/aurora-linux-compat.sh; \
	./tests/aarch64/aurora-linux-wave4.sh; \
	./tests/aarch64/aurora-linux-wave5.sh; \
	./tests/aarch64/aurora-linux-wave6.sh; \
	./tests/aarch64/sysreg-asm.sh; \
	./tests/aarch64/generic-call.sh; \
	./tests/aarch64/maytrap.sh; \
	./tests/aarch64/neon32.sh; \
	./tests/aarch64/neon-widen.sh
