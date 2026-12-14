import argparse
import torch
import torch_npu
import triton
import triton.language as tl


@triton.jit
def fused_add_rmsnorm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    stride_x,
    stride_res,
    stride_out,
    stride_res_out,
    n_cols,
    eps,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    # Stage 1: Load bf16 x & residual -> upcast fp32 -> residual add -> store updated residual
    x_bf16 = tl.load(x_ptr + row_idx * stride_x + col_offsets, mask=mask, other=0.0)
    res_bf16 = tl.load(res_ptr + row_idx * stride_res + col_offsets, mask=mask, other=0.0)
    h = x_bf16.to(tl.float32) + res_bf16.to(tl.float32)
    tl.store(
        res_out_ptr + row_idx * stride_res_out + col_offsets,
        h.to(res_out_ptr.dtype.element_ty),
        mask=mask,
    )

    # Stage 2: RMSNorm variance reduction in fp32 (h stays live; x/res buffers are dead -> reusable!)
    var = tl.sum(h * h, axis=0) / n_cols
    rstd = 1.0 / tl.sqrt(var + eps)

    # Stage 3: Load weight -> normalize & scale -> downcast & store norm_out
    w_bf16 = tl.load(w_ptr + col_offsets, mask=mask, other=0.0)
    y = h * rstd * w_bf16.to(tl.float32)
    tl.store(
        out_ptr + row_idx * stride_out + col_offsets,
        y.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def run_fused_add_rmsnorm(n_rows: int, n_cols: int, dtype_str: str = "bf16", eps: float = 1e-6):
    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[dtype_str]

    torch.manual_seed(0)
    x = torch.randn((n_rows, n_cols), device="npu", dtype=dtype)
    res = torch.randn((n_rows, n_cols), device="npu", dtype=dtype)
    w = torch.randn((n_cols,), device="npu", dtype=dtype)
    out = torch.empty_like(x)
    res_out = torch.empty_like(x)

    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    # n_rows=512 >> 56 vector cores on Ascend 950PR_9579
    fused_add_rmsnorm_kernel[(n_rows,)](
        x, res, w, out, res_out,
        x.stride(0), res.stride(0), out.stride(0), res_out.stride(0),
        n_cols, eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )

    # FP32 reference check
    h_ref = x.float() + res.float()
    res_out_ref = h_ref.to(dtype)
    rstd_ref = torch.rsqrt((h_ref * h_ref).mean(dim=-1, keepdim=True) + eps)
    out_ref = (h_ref * rstd_ref * w.float()).to(dtype)

    res_diff = torch.max(torch.abs(res_out.float() - res_out_ref.float())).item()
    out_diff = torch.max(torch.abs(out.float() - out_ref.float())).item()
    print(f"[rows={n_rows}, cols={n_cols}, dtype={dtype_str}, BLOCK={BLOCK_SIZE}] "
          f"res_max_diff={res_diff:.2e}, out_max_diff={out_diff:.2e}")

    tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-4)
    assert torch.allclose(res_out.float(), res_out_ref.float(), atol=tol, rtol=tol), f"res_out mismatch: {res_diff}"
    assert torch.allclose(out.float(), out_ref.float(), atol=tol, rtol=tol), f"out mismatch: {out_diff}"
    print("PASSED!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=512)
    parser.add_argument("--cols", type=int, default=4096)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    args = parser.parse_args()
    print("Device:", torch.npu.get_device_name(0))
    run_fused_add_rmsnorm(args.rows, args.cols, args.dtype)