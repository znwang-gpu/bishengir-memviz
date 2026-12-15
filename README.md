# bishengir-memviz

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Targets](https://img.shields.io/badge/Ascend-950%20(dav--c310)%20%7C%20910B-orange.svg)](#)

A lightweight, publication-ready memory layout visualizer and CPU-only IR extractor for **AscendNPU-IR (BiShengIR)** `PlanMemory` dumps (`memory_info*.json`), built for dissecting **Ascend 950 (`dav-c310`)** and **Ascend 910B** on-chip scratchpads.

## Showcase: How 96 Bytes Flip the Compiler Into a Completely Different Regime

The exact same Llama-70B `Fused Residual-Add + RMSNorm` (`N=8192, bf16/fp32, Multi-Buffer=2`) compiled through `AscendNPU-IR` `PlanMemory`:

### 1. Ascend 950 (`248 KB` UB) -> Tier-1 `PlanBuffersWithoutReuse` (`192.09 KB`)
Stays under `248 KB` -> zero cross-buffer reuse, mirrored Ping (`0-96 KB`) / Pong (`96-192 KB`) staircases for maximum pipeline concurrency:

![Ascend 950 UB Layout](assets/demo_rmsnorm_8192_950.png)

### 2. Ascend 910B (`192 KB` UB) -> Tier-2/3 Reuse + `OptMemPlanForDma` Reorder (`160.04 KB`)
Exceeding `192.00 KB` by just **96 bytes** forces `PlanMemory` out of Tier-1:
- `%alloc_17` (red) drops into `%alloc_2`'s dead `0-32 KB` hole (`192.09 -> 160.04 KB`, reuse `1.33x -> 1.60x`)
- Long-lived 4B scalar `%alloc` is evicted from `0 B` to the top (`160 KB`) by DMA-priority reordering
- Ping/Pong switches from mirrored halves to tightly paired adjacent slots

![Ascend 910B UB Layout](assets/demo_rmsnorm_8192_910b.png)

## Features

- **2D Liveness x Physical Offset Plot** (`light` & `dark` themes) + right-side **Buffer Inspector** panel (exact SSA names, shapes, byte offsets, liveness intervals)
- **Built-in Ascend Scratchpad Limits** (from `NPUTargetSpec.td`):
  - `950-simd`: `248 KB` UB / `256 KB` L0C
  - `950-mix` (`vf_mode<MIX>`, minus `32 KB` SIMT D-Cache): `216 KB` UB
  - `910b` (A2/A3): `192 KB` UB / `128 KB` L0C
- **Compiler Metrics**: Peak Usage, 32B-Aligned Naive Sum, **Memory Reuse Ratio**, and **Packing Efficiency**
- **Multi-Buffer Ping/Pong Hatching**: Slot 0 solid vs Slot >= 1 hatched (`///`)
- **Zero-Dependency Interactive HTML** (`--html`): Standalone SVG viewer with hover tooltips
- **One-Shot CPU Extractor (`extract_meminfo.py`)**: Extracts `memory_info_aiv/aic.json` directly from Triton-Ascend `*.ttadapter` / `*.bcmlir` with real `triton-ascend` multi-buffer defaults and automatic **LLVM 20+ -> LLVM 19** `bufferization.to_tensor` syntax normalization

## Quick Start

### 1. Reproduce Both Showcase Charts in 10 Seconds (No NPU Needed)

```bash
pip install -r requirements.txt

# Ascend 950 (248 KB UB, dark theme + interactive HTML)
python3 memviz.py examples/rmsnorm_8192_950_aiv.json \
  --arch 950-simd --theme dark -o demo_rmsnorm_8192_950.png --html demo_950.html

# Ascend 910B (192 KB UB, light theme)
python3 memviz.py examples/rmsnorm_8192_910b_aiv.json \
  --arch 910b --theme light -o demo_rmsnorm_8192_910b.png
```

### 2. End-to-End Extraction from Triton-Ascend IR (CPU-Only)

Requires a local CPU build of [AscendNPU-IR](https://gitcode.com/Ascend/ascendnpu-ir):

```bash
export BISHENGIR_BIN_DIR=/path/to/AscendNPU-IR/build/install/bin

# Matches cloud triton-ascend auto multi-buffer defaults
python3 extract_meminfo.py path/to/kernel.mlir \
  --target Ascend950PR_9579 \
  --out-dir out_950_mb \
  --plot --arch 950-simd --theme dark --html

# Add --no-triton-multi-buffer for clean single-buffer baseline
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
| `--kernel` | last | Kernel index or `KernelName` for multi-kernel JSON |
| `--list-scopes` | `False` | List kernels and memory scopes in JSON |

## Upstream Contributions & Deep-Dive Series

Building this tool uncovered real compiler bugs upstream:
- **AscendNPU-IR**: Fixed duplicate multi-buffer entries & missing root inplace buffers in `MemoryDisplay.cpp` *(PR submitted)*
- **Triton-Ascend**: [PR #3842](https://github.com/triton-lang/triton-ascend/pull/3842) - Propagate `eviction_policy` in `TritonToLinalg` for Ascend 950 L2 cache hints
- **Upstream Triton**: [PR #12967](https://github.com/triton-lang/triton/pull/12967) - Fix silently dropped `eviction_policy` on AMD targets
- **AMD RDNA3 Kernels**: [hip-rdna](https://github.com/znwang-gpu/hip-rdna) - Wave32 HIP kernels for RX 7900 XTX
- **Deep-Dive Blog Series (Chinese / Zhihu)**: *From GPU to Ascend 950: Triton-Ascend Memory Compilation* - [Episode 0](https://zhuanlan.zhihu.com/p/2114720733654013378)

## License

MIT