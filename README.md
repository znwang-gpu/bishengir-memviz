# bishengir-memviz

Lightweight memory layout visualizer and CPU-only IR extractor for **AscendNPU-IR (BiShengIR)** `PlanMemory` dumps (`memory_info*.json`), with built-in on-chip scratchpad specs for **Ascend 950 (`dav-c310`)** and **Ascend 910B**.

![Demo UB Layout](assets/rmsnorm_8192_light.png)

## Features

- **2D Liveness x Physical Offset Plot** (`light` & `dark` themes) with a right-side **Buffer Inspector** showing SSA names, shapes, exact byte offsets, and liveness intervals.
- **Built-in Ascend Scratchpad Limits** (from `NPUTargetSpec.td`):
  - `950-simd`: `248 KB` UB / `256 KB` L0C
  - `950-mix` (`vf_mode<MIX>`, minus `32 KB` SIMT D-Cache): `216 KB` UB
  - `910b` (A2/A3): `192 KB` UB / `128 KB` L0C
- **Compiler Metrics**: Peak Usage, 32B-Aligned Naive Sum, **Memory Reuse Ratio**, and **Packing Efficiency**.
- **Multi-Buffer Visualization**: Slot 0 (Ping) solid vs Slot >= 1 (Pong) hatched (`///`).
- **Interactive HTML Viewer**: Zero-dependency standalone SVG+HTML (`--html`) with hover tooltips.
- **One-Shot Extractor (`extract_meminfo.py`)**: Extracts `memory_info*.json` directly from Triton-Ascend `*.ttadapter` / `*.bcmlir` on CPU, with automatic **LLVM 20+ -> LLVM 19** `bufferization.to_tensor` syntax normalization.

## Quick Start

### 1. Try Immediately (No Ascend Hardware Required)

```bash
pip install -r requirements.txt

# Light PNG + interactive HTML using the bundled Fused Add+RMSNorm (N=8192) dump
python3 memviz.py examples/memory_info_aiv.json \
  --arch 950-simd --theme light \
  -o rmsnorm_8192_light.png \
  --html rmsnorm_8192.html

# Dark PNG with full 248 KB hardware scale
python3 memviz.py examples/memory_info_aiv.json \
  --arch 950-simd --theme dark --show-limit always \
  -o rmsnorm_8192_dark.png
```

### 2. Extract & Visualize from Triton-Ascend IR (CPU-Only)

Requires a local CPU build of [AscendNPU-IR](https://gitcode.com/Ascend/ascendnpu-ir):

```bash
export BISHENGIR_BIN_DIR=/path/to/AscendNPU-IR/build/install/bin

# One-shot: ttadapter / bcmlir -> pre-PlanMemory IR -> memory_info_aiv.json -> PNG + HTML
python3 extract_meminfo.py path/to/fused_add_rmsnorm_kernel.ttadapter \
  --target Ascend950PR_9579 \
  --out-dir out_rmsnorm \
  --plot --arch 950-simd --theme light --html
```

Or run directly on an `AscendNPU-IR` HIVM `.mlir` test file:

```bash
python3 extract_meminfo.py /path/to/AscendNPU-IR/bishengir/test/Dialect/HIVM/PlanMemory/plan-memory-print.mlir \
  --from-hivm --target Ascend950PR_950z \
  --out-dir out_lit \
  --plot --arch 950-simd --theme dark --html
```

### 3. Dump Real Kernel IR on Ascend 950PR

See `examples/fused_add_rmsnorm_demo.py` (LLM `bf16` I/O + `fp32` compute dual-output kernel):

```bash
TRITON_ALWAYS_COMPILE=1 TRITON_KERNEL_DUMP=1 TRITON_DUMP_DIR=./dump_rmsnorm \
  python3 examples/fused_add_rmsnorm_demo.py --rows 512 --cols 8192 --dtype bf16
```

## CLI Options (`memviz.py`)

| Flag | Default | Description |
|---|---|---|
| `--scope` | `ub` | Memory scope (`ub`, `l1`, `l0a`, `l0b`, `l0c`, etc.) |
| `--arch` | `950-simd` | Preset: `950-simd` (248KB), `950-mix` (216KB), `910b` (192KB) |
| `--limit-kb` | preset | Custom hardware capacity limit in KB |
| `--show-limit` | `auto` | `auto`, `always`, or `never` |
| `--theme` | `light` | `light` or `dark` |
| `--html` | `None` | Export standalone interactive HTML+SVG viewer |
| `--kernel` | last | Kernel index or `KernelName` (for multi-kernel JSON) |
| `--list-scopes` | `False` | List kernels and memory scopes in JSON |

## Related Work

- **Deep-Dive Series (Zhihu / Chinese)**: *From GPU to Ascend 950: Triton-Ascend Memory Compilation* - [Episode 0](https://zhuanlan.zhihu.com/p/2114720733654013378)
- **AMD RDNA3 Kernels**: [hip-rdna](https://github.com/znwang-gpu/hip-rdna)
- **Upstream Triton PRs**: [triton#12967](https://github.com/triton-lang/triton/pull/12967) | [triton-ascend#3842](https://github.com/triton-lang/triton-ascend/pull/3842)

## License

MIT