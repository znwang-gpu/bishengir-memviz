#!/usr/bin/env python3
"""
extract_meminfo.py: Extract PlanMemory `memory_info.json` from a Triton-Ascend
`*.ttadapter` / `*.mlir` (or raw HIVM `.mlir`) using local AscendNPU-IR binaries.

Pipeline:
  1. Auto-normalize LLVM 20+ (Triton-Ascend 3.6) -> LLVM 19 (AscendNPU-IR) syntax drift
  2. Run `bishengir-compile --mlir-print-ir-before=hivm-plan-memory --mlir-print-ir-module-scope`
  3. Cleanly extract the target `PlanMemory` pre-pass MLIR module (preserving #map/#loc aliases)
  4. Run `bishengir-opt -hivm-plan-memory=enable-memory-display=true` -> `memory_info.json`
  5. Optionally invoke `memviz.py` to render PNG / interactive HTML in one shot

Author: znwang-gpu (https://github.com/znwang-gpu)
License: MIT
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional, Tuple


DUMP_HEADER_RE = re.compile(r"^// -----// IR Dump Before (.*?) //----- //\s*$", re.MULTILINE)
TOP_LEVEL_IR_RE = re.compile(r"^(\s*)(module|builtin\.module|func\.func)\b")
MLIR_ALIAS_RE = re.compile(r"^\s*[#!][A-Za-z0-9_$.-]+\s*=")


def resolve_binary(name: str, bin_dir: Optional[str]) -> str:
    """Locate bishengir-compile / bishengir-opt from --bishengir-dir, env, or PATH."""
    candidates: List[Path] = []
    if bin_dir:
        candidates.append(Path(bin_dir) / name)
    env_dir = os.environ.get("BISHENGIR_BIN_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / name)

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)

    found = shutil.which(name)
    if found:
        return found

    sys.exit(
        f"[ERROR] Cannot find executable '{name}'.\n"
        f"        Pass --bishengir-dir /path/to/AscendNPU-IR/build/install/bin,\n"
        f"        set BISHENGIR_BIN_DIR, or add it to PATH."
    )


def sanitize_llvm20_to_llvm19(mlir_text: str) -> Tuple[str, int]:
    """
    Normalize MLIR assembly syntax drift between Triton-Ascend 3.6 (LLVM 20+)
    and open-source AscendNPU-IR (LLVM 19.1.7):
      - `bufferization.to_tensor %x : memref<...> to tensor<...>` -> drop `to tensor<...>`
      - `bufferization.to_memref %x : tensor<...> to memref<...>` -> drop `tensor<...> to `
    """
    mlir_text, n1 = re.subn(
        r"(bufferization\.to_tensor\b[^\n]*?:\s*memref<[^\n]+>)\s+to\s+tensor<[^\n]+>(?=\s*(?:loc\(|$))",
        r"\1",
        mlir_text,
    )
    mlir_text, n2 = re.subn(
        r"(bufferization\.to_memref\b[^\n]*?:\s*)tensor<[^\n]+>\s+to\s+(memref<[^\n]+>)(?=\s*(?:loc\(|$))",
        r"\1\2",
        mlir_text,
    )
    return mlir_text, n1 + n2


def extract_clean_mlir_block(chunk: str) -> Optional[str]:
    """
    Strip compiler [INFO]/[WARNING] logs around an MLIR module/func dump
    while preserving leading `#map` / `!type` and trailing `#loc` aliases.
    """
    lines = chunk.splitlines()
    start_idx = None
    start_indent = 0
    for i, line in enumerate(lines):
        m = TOP_LEVEL_IR_RE.match(line)
        if m:
            start_idx = i
            start_indent = len(m.group(1))
            break
    if start_idx is None:
        return None

    # Keep any MLIR alias definitions (#map = ..., !type = ...) above module/func
    leading_aliases = [ln for ln in lines[:start_idx] if MLIR_ALIAS_RE.match(ln)]

    closing_prefix = " " * start_indent + "}"
    end_idx = None
    for j in range(start_idx + 1, len(lines)):
        if lines[j].rstrip() == closing_prefix:
            end_idx = j
            break

    if end_idx is None:
        body = lines[start_idx:]
        trailing_aliases = []
    else:
        body = lines[start_idx : end_idx + 1]
        trailing_aliases = []
        for ln in lines[end_idx + 1 :]:
            if not ln.strip():
                continue
            if MLIR_ALIAS_RE.match(ln):
                trailing_aliases.append(ln)
            else:
                break

    parts = leading_aliases + body + trailing_aliases
    return "\n".join(parts).strip() + "\n"


def parse_plan_memory_dumps(stderr_text: str) -> List[Tuple[str, str]]:
    """Return list of (pass_header, cleaned_mlir) for all PlanMemory pre-dumps."""
    matches = list(DUMP_HEADER_RE.finditer(stderr_text))
    dumps = []
    for i, m in enumerate(matches):
        header = m.group(1)
        if "PlanMemory" not in header and "hivm-plan-memory" not in header:
            continue
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(stderr_text)
        cleaned = extract_clean_mlir_block(stderr_text[start:end])
        if cleaned:
            dumps.append((header, cleaned))
    return dumps


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract BiShengIR PlanMemory memory_info.json from ttadapter/HIVM MLIR (CPU-only)."
    )
    parser.add_argument("input", help="Path to kernel.ttadapter[.mlir] (or pre-PlanMemory HIVM .mlir with --from-hivm)")
    parser.add_argument("--out-dir", "-o", default="out_meminfo", help="Output directory (default: out_meminfo)")
    parser.add_argument(
        "--target",
        default="Ascend950PR_9579",
        help="BiShengIR target spec (default: Ascend950PR_9579)",
    )
    parser.add_argument(
        "--bishengir-dir",
        default=None,
        help="Directory containing bishengir-compile and bishengir-opt (or set BISHENGIR_BIN_DIR)",
    )
    parser.add_argument(
        "--from-hivm",
        action="store_true",
        help="Input is already pre-PlanMemory HIVM MLIR (skip bishengir-compile step)",
    )
    parser.add_argument(
        "--no-llvm19-compat",
        action="store_true",
        help="Disable automatic LLVM 20+ -> LLVM 19 bufferization syntax normalization",
    )
    parser.add_argument(
        "--scope-marker",
        default="#hivm.address_space<ub>",
        help="Substring to select the right PlanMemory pass dump (default: #hivm.address_space<ub>)",
    )
    parser.add_argument(
        "--dump-index",
        type=int,
        default=None,
        help="Explicitly select which matched PlanMemory dump index to use (default: auto-pick dump with most UB allocs)",
    )
    parser.add_argument(
        "--extra-plan-opts",
        default="",
        help="Extra options appended to -hivm-plan-memory=... (e.g. 'mem-plan-mode=global-work-space-plan')",
    )
    parser.add_argument(
        "--no-triton-multi-buffer",
        action="store_true",
        help="Disable Triton-Ascend auto multi-buffer & blockify flags (single-buffer baseline)",
    )
    parser.add_argument("--keep-log", action="store_true", help="Save full bishengir-compile stderr log")

    # Optional one-shot plotting via memviz.py
    parser.add_argument("--plot", action="store_true", help="Automatically run memviz.py after extraction")
    parser.add_argument("--scope", default="ub", help="Memory scope for memviz.py (default: ub)")
    parser.add_argument("--arch", default="950-simd", choices=["950-simd", "950-mix", "910b"], help="Arch preset for memviz.py")
    parser.add_argument("--theme", default="light", choices=["light", "dark"], help="Plot theme for memviz.py")
    parser.add_argument("--show-limit", default="auto", choices=["auto", "always", "never"], help="Limit display mode")
    parser.add_argument("--html", action="store_true", help="Also generate interactive HTML via memviz.py")

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    if not input_path.is_file():
        sys.exit(f"[ERROR] Input file not found: {input_path}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bishengir_opt = resolve_binary("bishengir-opt", args.bishengir_dir)
    pre_pm_mlir = out_dir / f"{input_path.stem}.before_planmem.mlir"

    if args.from_hivm:
        shutil.copy2(input_path, pre_pm_mlir)
        print(f"[1/2] Using HIVM input directly -> {pre_pm_mlir}")
    else:
        compile_input = input_path
        if not args.no_llvm19_compat:
            raw_text = input_path.read_text(encoding="utf-8")
            fixed_text, n_fixes = sanitize_llvm20_to_llvm19(raw_text)
            if n_fixes > 0:
                compile_input = out_dir / f"{input_path.stem}.llvm19_compat.mlir"
                compile_input.write_text(fixed_text, encoding="utf-8")
                print(f"[0/3] Auto-normalized {n_fixes} LLVM 20+ bufferization op(s) -> {compile_input.name}")

        bishengir_compile = resolve_binary("bishengir-compile", args.bishengir_dir)
        compile_cmd = [
            bishengir_compile,
            f"--target={args.target}",
            "--enable-hfusion-compile=true",
            "--enable-triton-kernel-compile=true",
            "--enable-lir-compile=false",
            "--mlir-disable-threading",
            "--mlir-print-ir-before=hivm-plan-memory",
            "--mlir-print-ir-module-scope",
        ]
        if not args.no_triton_multi_buffer:
            compile_cmd.extend([
                "--enable-auto-multi-buffer=true",
                "--limit-auto-multi-buffer-of-local-buffer=no-limit",
                "--enable-auto-blockify-loop",
                "--enable-auto-bind-sub-block=true",
                "--enable-optimized-metaop=true",
                "--disable-ffts",
                "--enable-vf-merge-level=1",
            ])
        compile_cmd.append(str(compile_input))
        print(f"[1/3] Running bishengir-compile ({args.target})...")
        proc = subprocess.run(compile_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)

        if args.keep_log or proc.returncode != 0:
            log_path = out_dir / "bishengir_compile.log"
            log_path.write_text(proc.stderr, encoding="utf-8")

        dumps = parse_plan_memory_dumps(proc.stderr)
        if not dumps:
            sys.exit(
                f"[ERROR] No 'IR Dump Before PlanMemory' captured (exit={proc.returncode}).\n"
                f"        Check {out_dir / 'bishengir_compile.log'} for details."
            )

        print(f"      Captured {len(dumps)} PlanMemory pass dump(s):")
        for idx, (hdr, ir_txt) in enumerate(dumps):
            n_alloc = ir_txt.count("memref.alloc(")
            has_marker = bool(args.scope_marker and args.scope_marker in ir_txt)
            print(f"        [{idx}] lines={len(ir_txt.splitlines()):4d}  memref.alloc={n_alloc:2d}  marker={has_marker}  | {hdr}")

        matched = [d for d in dumps if args.scope_marker in d[1]] if args.scope_marker else dumps
        if not matched:
            print(f"[WARN] No dump matched marker '{args.scope_marker}'; falling back to all {len(dumps)} dump(s).")
            matched = dumps

        if args.dump_index is not None:
            try:
                chosen_header, chosen_ir = matched[args.dump_index]
            except IndexError:
                sys.exit(f"[ERROR] --dump-index {args.dump_index} out of range (matched {len(matched)} dumps).")
        else:
            # Prefer the last matched dump that has the maximum number of memref.alloc ops
            best_i = max(range(len(matched)), key=lambda k: (matched[k][1].count("memref.alloc("), k))
            chosen_header, chosen_ir = matched[best_i]

        pre_pm_mlir.write_text(chosen_ir, encoding="utf-8")
        print(f"[2/3] Selected pre-PlanMemory IR ({chosen_header}, {len(chosen_ir.splitlines())} lines) -> {pre_pm_mlir}")

# Step: Run bishengir-opt -hivm-plan-memory=enable-memory-display=true inside out_dir
    json_candidates = ["memory_info_aiv.json", "memory_info_aic.json", "memory_info.json"]
    for name in json_candidates:
        p = out_dir / name
        if p.exists():
            p.unlink()

    pm_opt_str = "enable-memory-display=true"
    if args.extra_plan_opts:
        pm_opt_str += " " + args.extra_plan_opts.strip()

    opt_cmd = [bishengir_opt, str(pre_pm_mlir)]
    ir_preview = pre_pm_mlir.read_text(encoding="utf-8")
    if "hacc.target" not in ir_preview and "TargetDeviceSpec" not in ir_preview:
        opt_cmd.append(f"-hacc-append-device-spec=target={args.target}")
    opt_cmd.extend([f"-hivm-plan-memory={pm_opt_str}", "-o", os.devnull])

    step_label = "[2/2]" if args.from_hivm else "[3/3]"
    print(f"{step_label} Running bishengir-opt to export memory_info*.json...")
    opt_proc = subprocess.run(opt_cmd, cwd=str(out_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    exported_jsons = [out_dir / name for name in json_candidates if (out_dir / name).is_file()]
    if opt_proc.returncode != 0 or not exported_jsons:
        sys.exit(
            f"[ERROR] bishengir-opt failed (exit={opt_proc.returncode}) or no memory_info*.json was generated.\n"
            f"--- stderr ---\n{opt_proc.stderr}"
        )

    for meminfo_path in exported_jsons:
        try:
            j = json.loads(meminfo_path.read_text(encoding="utf-8"))
            kname = j.get("Header", {}).get("KernelName", "unknown")
            scopes = [(r.get("scope"), len(r.get("memory_info_array", []))) for r in j.get("Record", [])]
            print(f"[OK] Exported -> {meminfo_path} (KernelName={kname}, Records={scopes})")
        except Exception:
            print(f"[OK] Exported -> {meminfo_path}")

        if args.plot:
            memviz_script = Path(__file__).resolve().parent / "memviz.py"
            if not memviz_script.is_file():
                sys.exit(f"[ERROR] memviz.py not found next to extract_meminfo.py ({memviz_script})")
            core_tag = meminfo_path.stem.replace("memory_info", "").lstrip("_")
            suffix = f"_{core_tag}" if core_tag else ""
            png_out = out_dir / f"{input_path.stem}{suffix}_{args.scope}_{args.theme}.png"
            viz_cmd = [
                sys.executable,
                str(memviz_script),
                str(meminfo_path),
                "--scope", args.scope,
                "--arch", args.arch,
                "--theme", args.theme,
                "--show-limit", args.show_limit,
                "-o", str(png_out),
            ]
            if args.html:
                html_out = out_dir / f"{input_path.stem}{suffix}_{args.scope}.html"
                viz_cmd.extend(["--html", str(html_out)])
            print(f"[+] Invoking memviz.py for {meminfo_path.name}...")
            subprocess.run(viz_cmd, check=True)


if __name__ == "__main__":
    main()