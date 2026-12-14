# bishengir-memviz

A lightweight, publication-ready memory layout visualizer for **AscendNPU-IR (BiShengIR)** `PlanMemory` dumps (`memory_info.json`), with built-in on-chip scratchpad specs for **Ascend 950 (`dav-c310`)** and **Ascend 910B**.

![Demo UB Layout](assets/demo_ub_layout.png)

## Why This Tool?

Unlike GPUs with hardware-managed L1/L2 caches, DaVinci NPUs rely on compiler-managed on-chip scratchpads (UB / L1 / L0). `PlanMemoryPass` in `AscendNPU-IR` statically assigns physical byte offsets, reuses dead buffers via liveness intervals, and expands multi-buffered ping-pong slots.

When debugging **UB overflow**, **fragmentation**, or **Multi-Buffer pressure** on Ascend 950 / 910B, raw `memory_info.json` and MLIR dumps are hard to read. `bishengir-memviz` turns `memory_info.json` into:
- **2D Liveness ?Physical Offset layouts** (light & dark themes)
- **Hardware capacity limit lines** for Ascend 950 SIMD (`248 KB UB`), Ascend 950 MIX (`216 KB UB`, minus `32 KB` SIMT D-Cache), and Ascend 910B (`192 KB UB`)
- **Compiler efficiency metrics**: Peak Usage, Naive Total Allocation, **Memory Reuse Ratio**, and **Packing Efficiency** (fragmentation check)
- **Multi-Buffer Ping/Pong hatching** (`slot 0` solid vs `slot >= 1` hatched)
- **Zero-dependency standalone interactive HTML viewer** (`--html`) with hover tooltips

## Quick Start

### 1. Export `memory_info.json` from `AscendNPU-IR`
```bash
bishengir-opt your_kernel.mlir \
  -hacc-append-device-spec=target=Ascend950PR_950z \
  -hivm-plan-memory=enable-memory-display=true \
  -split-input-file -o /dev/null
