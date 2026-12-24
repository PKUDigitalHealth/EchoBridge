# flagtree tle
"""Alternative Triton-TLE (Triton Language Extensions) implementation of APBC's
prototype scoring and frequency-adaptive angular-margin adjustment.

Built against FlagTree's TLE-Lite frontend (`triton.experimental.tle.language`),
fusing:
  1. Normalized shared-feature x prototype cosine similarity: u = z_unit @ proto_unit^T
  2. Positive-pair frequency-adaptive angular margin: cos(theta + y * m_c)
  3. Learnable positive logit-scale multiplication: logits = gamma * cos_adj

Provides full forward + backward support via `torch.autograd.Function`, plus a
bit-aligned PyTorch reference implementation for numerical verification.

Reference:
  FlagOS Community, "TLE-Lite, TLE-Struct, and TLE-Raw", FlagTree Documentation:
  https://docs.flagos.io/projects/FlagTree/en/latest/FlagTree_overview/compilation_architecture/features-tle.html
"""

from typing import Optional

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

try:
    import triton.experimental.tle.language as tle
    TLE_AVAILABLE = True
except ImportError:
    tle = None
    TLE_AVAILABLE = False

_COS_CLAMP_EPS = 1e-7


if TRITON_AVAILABLE and TLE_AVAILABLE:

    @triton.jit
    def _apbc_prototype_margin_fwd_tle_kernel(
        z_ptr,
        proto_ptr,
        labels_ptr,
        margins_ptr,
        cos_out_ptr,
        logits_out_ptr,
        B,
        C,
        D,
        stride_zb,
        stride_zd,
        stride_pc,
        stride_pd,
        stride_lb,
        stride_lc,
        stride_ob,
        stride_oc,
        logit_scale,
        APPLY_MARGIN: tl.constexpr,
        SAVE_COS: tl.constexpr,
        IS_ASYNC: tl.constexpr,
        COS_EPS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused APBC prototype scoring + angular-margin forward kernel in Triton-TLE (TLE-Lite)."""
        pid_b = tl.program_id(axis=0)
        pid_c = tl.program_id(axis=1)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_b = offs_b < B
        mask_c = offs_c < C
        mask_bc = mask_b[:, None] & mask_c[None, :]

        # 1. Tiled cosine similarity accumulation u_{i,c} = <z_unit[i], proto_unit[c]>
        cos_acc = tl.zeros((BLOCK_B, BLOCK_C), dtype=tl.float32)
        for d_start in range(0, D, BLOCK_D):
            offs_d = d_start + tl.arange(0, BLOCK_D)
            mask_d = offs_d < D

            z_ptrs = z_ptr + offs_b[:, None] * stride_zb + offs_d[None, :] * stride_zd
            p_ptrs = proto_ptr + offs_c[:, None] * stride_pc + offs_d[None, :] * stride_pd

            z_tile = tle.load(
                z_ptrs,
                mask=mask_b[:, None] & mask_d[None, :],
                other=0.0,
                is_async=IS_ASYNC,
            ).to(tl.float32)
            p_tile = tle.load(
                p_ptrs,
                mask=mask_c[:, None] & mask_d[None, :],
                other=0.0,
                is_async=IS_ASYNC,
            ).to(tl.float32)

            cos_acc += tl.dot(z_tile, tl.trans(p_tile), input_precision="ieee")

        if SAVE_COS:
            cos_ptrs = cos_out_ptr + offs_b[:, None] * stride_ob + offs_c[None, :] * stride_oc
            tl.store(cos_ptrs, cos_acc, mask=mask_bc)

        # 2. Positive-pair frequency-adaptive angular margin: cos(theta + m_c)
        if APPLY_MARGIN:
            label_ptrs = labels_ptr + offs_b[:, None] * stride_lb + offs_c[None, :] * stride_lc
            y_tile = tle.load(label_ptrs, mask=mask_bc, other=0.0, is_async=IS_ASYNC).to(tl.float32)
            m_vec = tle.load(margins_ptr + offs_c, mask=mask_c, other=0.0, is_async=IS_ASYNC).to(tl.float32)

            cos_clamped = tl.minimum(tl.maximum(cos_acc, -1.0 + COS_EPS), 1.0 - COS_EPS)
            sin_theta = tl.sqrt(tl.maximum(1.0 - cos_clamped * cos_clamped, 0.0))
            cos_m = tl.cos(m_vec)[None, :]
            sin_m = tl.sin(m_vec)[None, :]
            cos_adj = cos_clamped * cos_m - sin_theta * sin_m

            cos_final = tl.where(y_tile > 0.5, cos_adj, cos_acc)
        else:
            cos_final = cos_acc

        # 3. Scale into logits and write back
        logits = cos_final * logit_scale
        out_ptrs = logits_out_ptr + offs_b[:, None] * stride_ob + offs_c[None, :] * stride_oc
        tl.store(out_ptrs, logits, mask=mask_bc)

    @triton.jit
    def _apbc_margin_bwd_tle_kernel(
        grad_logits_ptr,
        cos_u_ptr,
        labels_ptr,
        margins_ptr,
        grad_cos_out_ptr,
        grad_scale_elem_ptr,
        B,
        C,
        stride_gb,
        stride_gc,
        stride_ub,
        stride_uc,
        stride_lb,
        stride_lc,
        logit_scale,
        APPLY_MARGIN: tl.constexpr,
        IS_ASYNC: tl.constexpr,
        COS_EPS: tl.constexpr,
        BLOCK_B: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused APBC angular-margin backward kernel in Triton-TLE (TLE-Lite)."""
        pid_b = tl.program_id(axis=0)
        pid_c = tl.program_id(axis=1)

        offs_b = pid_b * BLOCK_B + tl.arange(0, BLOCK_B)
        offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_b = offs_b < B
        mask_c = offs_c < C
        mask_bc = mask_b[:, None] & mask_c[None, :]

        g_ptrs = grad_logits_ptr + offs_b[:, None] * stride_gb + offs_c[None, :] * stride_gc
        u_ptrs = cos_u_ptr + offs_b[:, None] * stride_ub + offs_c[None, :] * stride_uc

        grad_logits = tle.load(g_ptrs, mask=mask_bc, other=0.0, is_async=IS_ASYNC).to(tl.float32)
        cos_u = tle.load(u_ptrs, mask=mask_bc, other=0.0, is_async=IS_ASYNC).to(tl.float32)

        if APPLY_MARGIN:
            l_ptrs = labels_ptr + offs_b[:, None] * stride_lb + offs_c[None, :] * stride_lc
            y_tile = tle.load(l_ptrs, mask=mask_bc, other=0.0, is_async=IS_ASYNC).to(tl.float32)
            m_vec = tle.load(margins_ptr + offs_c, mask=mask_c, other=0.0, is_async=IS_ASYNC).to(tl.float32)

            cos_clamped = tl.minimum(tl.maximum(cos_u, -1.0 + COS_EPS), 1.0 - COS_EPS)
            sin_theta = tl.sqrt(tl.maximum(1.0 - cos_clamped * cos_clamped, 0.0))
            cos_m = tl.cos(m_vec)[None, :]
            sin_m = tl.sin(m_vec)[None, :]
            cos_adj = cos_clamped * cos_m - sin_theta * sin_m

            is_pos = y_tile > 0.5
            cos_final = tl.where(is_pos, cos_adj, cos_u)

            # d/du [u * cos(m) - sqrt(1 - u^2) * sin(m)] = cos(m) + (u / sqrt(1 - u^2)) * sin(m)
            in_bounds = (cos_u > (-1.0 + COS_EPS)) & (cos_u < (1.0 - COS_EPS))
            d_adj_du = tl.where(
                in_bounds,
                cos_m + (cos_clamped / tl.maximum(sin_theta, 1e-12)) * sin_m,
                0.0,
            )
            d_final_du = tl.where(is_pos, d_adj_du, 1.0)
        else:
            cos_final = cos_u
            d_final_du = 1.0

        grad_cos = grad_logits * logit_scale * d_final_du
        grad_scale_elem = grad_logits * cos_final

        tl.store(grad_cos_out_ptr + offs_b[:, None] * stride_ub + offs_c[None, :] * stride_uc, grad_cos, mask=mask_bc)
        tl.store(
            grad_scale_elem_ptr + offs_b[:, None] * stride_ub + offs_c[None, :] * stride_uc,
            grad_scale_elem,
            mask=mask_bc,
        )


def _select_block_sizes(B: int, C: int, D: int):
    block_b = min(64, max(16, triton.next_power_of_2(B)))
    block_c = min(64, max(16, triton.next_power_of_2(C)))
    block_d = min(64, max(16, triton.next_power_of_2(D)))
    return block_b, block_c, block_d


class APBCPrototypeMarginTLEFunction(torch.autograd.Function):
    """Differentiable PyTorch autograd wrapper around the FlagTree Triton-TLE APBC kernels."""

    @staticmethod
    def forward(
        ctx,
        z_unit: torch.Tensor,
        proto_unit: torch.Tensor,
        logit_scale: torch.Tensor,
        margins: Optional[torch.Tensor],
        labels: Optional[torch.Tensor],
        apply_margin: bool,
        use_async_load: bool,
    ) -> torch.Tensor:
        if not (TRITON_AVAILABLE and TLE_AVAILABLE):
            raise RuntimeError(
                "FlagTree Triton-TLE (`triton.experimental.tle.language`) is not installed in this environment."
            )
        if z_unit.ndim != 2 or proto_unit.ndim != 2:
            raise ValueError(f"Expected 2D tensors, got z_unit={z_unit.shape}, proto_unit={proto_unit.shape}")
        if z_unit.shape[1] != proto_unit.shape[1]:
            raise ValueError(f"Feature dim mismatch: z_unit={z_unit.shape}, proto_unit={proto_unit.shape}")

        z_c = z_unit.contiguous()
        p_c = proto_unit.contiguous()
        B, D = z_c.shape
        C = p_c.shape[0]
        scale_val = float(logit_scale.detach().float().item())

        do_margin = bool(apply_margin and labels is not None and margins is not None)
        if do_margin:
            labels_c = labels.contiguous()
            margins_c = margins.contiguous()
            if labels_c.shape != (B, C):
                raise ValueError(f"labels shape {labels_c.shape} must match (B, C)={(B, C)}")
            if margins_c.shape != (C,):
                raise ValueError(f"margins shape {margins_c.shape} must match (C,)={(C,)}")
        else:
            # Dummy pointers (never dereferenced when APPLY_MARGIN=False)
            labels_c = z_c
            margins_c = p_c

        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1] or ctx.needs_input_grad[2]
        cos_out = torch.empty((B, C), device=z_c.device, dtype=torch.float32) if need_grad else torch.empty(
            (1, 1), device=z_c.device, dtype=torch.float32
        )
        logits_out = torch.empty((B, C), device=z_c.device, dtype=z_c.dtype)

        block_b, block_c, block_d = _select_block_sizes(B, C, D)
        grid = (triton.cdiv(B, block_b), triton.cdiv(C, block_c))

        _apbc_prototype_margin_fwd_tle_kernel[grid](
            z_c,
            p_c,
            labels_c,
            margins_c,
            cos_out,
            logits_out,
            B,
            C,
            D,
            z_c.stride(0),
            z_c.stride(1),
            p_c.stride(0),
            p_c.stride(1),
            labels_c.stride(0),
            labels_c.stride(1),
            logits_out.stride(0),
            logits_out.stride(1),
            scale_val,
            APPLY_MARGIN=do_margin,
            SAVE_COS=need_grad,
            IS_ASYNC=bool(use_async_load),
            COS_EPS=_COS_CLAMP_EPS,
            BLOCK_B=block_b,
            BLOCK_C=block_c,
            BLOCK_D=block_d,
        )

        ctx.save_for_backward(
            z_c,
            p_c,
            logit_scale,
            cos_out,
            margins_c if do_margin else torch.empty(0, device=z_c.device),
            labels_c if do_margin else torch.empty(0, device=z_c.device),
        )
        ctx.do_margin = do_margin
        ctx.use_async_load = bool(use_async_load)
        return logits_out

    @staticmethod
    def backward(ctx, grad_logits: torch.Tensor):
        z_c, p_c, logit_scale, cos_u, margins_c, labels_c = ctx.saved_tensors
        do_margin = ctx.do_margin
        use_async_load = ctx.use_async_load

        B, C = cos_u.shape
        g_c = grad_logits.contiguous()
        scale_val = float(logit_scale.detach().float().item())

        grad_cos = torch.empty((B, C), device=z_c.device, dtype=torch.float32)
        grad_scale_elem = torch.empty((B, C), device=z_c.device, dtype=torch.float32)

        l_ptr_tensor = labels_c if do_margin else cos_u
        m_ptr_tensor = margins_c if do_margin else cos_u

        block_b = min(64, max(16, triton.next_power_of_2(B)))
        block_c = min(64, max(16, triton.next_power_of_2(C)))
        grid = (triton.cdiv(B, block_b), triton.cdiv(C, block_c))

        _apbc_margin_bwd_tle_kernel[grid](
            g_c,
            cos_u,
            l_ptr_tensor,
            m_ptr_tensor,
            grad_cos,
            grad_scale_elem,
            B,
            C,
            g_c.stride(0),
            g_c.stride(1),
            cos_u.stride(0),
            cos_u.stride(1),
            l_ptr_tensor.stride(0),
            l_ptr_tensor.stride(1),
            scale_val,
            APPLY_MARGIN=do_margin,
            IS_ASYNC=use_async_load,
            COS_EPS=_COS_CLAMP_EPS,
            BLOCK_B=block_b,
            BLOCK_C=block_c,
        )

        grad_z = None
        grad_proto = None
        grad_scale = None

        if ctx.needs_input_grad[0]:
            grad_z = torch.matmul(grad_cos, p_c.float()).to(z_c.dtype)
        if ctx.needs_input_grad[1]:
            grad_proto = torch.matmul(grad_cos.transpose(0, 1), z_c.float()).to(p_c.dtype)
        if ctx.needs_input_grad[2]:
            grad_scale = grad_scale_elem.sum().to(logit_scale.dtype).reshape_as(logit_scale)

        return grad_z, grad_proto, grad_scale, None, None, None, None


def apbc_prototype_scoring_pytorch(
    z_unit: torch.Tensor,
    proto_unit: torch.Tensor,
    logit_scale: torch.Tensor,
    margins: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    apply_margin: bool = False,
) -> torch.Tensor:
    """Reference PyTorch implementation of APBC prototype scoring + angular-margin adjustment."""
    cos_u = F.linear(z_unit, proto_unit)
    if apply_margin and labels is not None and margins is not None:
        cos_t = cos_u.clamp(-1.0 + _COS_CLAMP_EPS, 1.0 - _COS_CLAMP_EPS)
        sin_t = torch.sqrt((1.0 - cos_t * cos_t).clamp(min=0.0))
        m_b = margins.unsqueeze(0)
        cos_act = cos_t * torch.cos(m_b) - sin_t * torch.sin(m_b)
        cos_u = torch.where(labels > 0.5, cos_act, cos_u)
    return logit_scale * cos_u


def apbc_prototype_scoring_tle(
    z_unit: torch.Tensor,
    proto_unit: torch.Tensor,
    logit_scale: torch.Tensor,
    margins: Optional[torch.Tensor] = None,
    labels: Optional[torch.Tensor] = None,
    apply_margin: bool = False,
    use_async_load: bool = True,
    allow_fallback: bool = True,
) -> torch.Tensor:
    """Compute APBC prototype logits using FlagTree Triton-TLE (with optional PyTorch fallback).

    Args:
        z_unit: [B, D] L2-normalized shared ECG or text representations.
        proto_unit: [C, D] L2-normalized learnable class prototypes.
        logit_scale: scalar positive scale gamma = exp(s).
        margins: [C] class-specific angular margins in radians (required if apply_margin=True).
        labels: [B, C] binary multi-label targets (required if apply_margin=True).
        apply_margin: whether to apply cos(theta + m_c) to positive sample-prototype pairs.
        use_async_load: pass `is_async=True` semantic hint to TLE-Lite `tle.load`.
        allow_fallback: fall back to PyTorch on CPU or when FlagTree Triton-TLE is unavailable.
    """
    can_run_tle = TRITON_AVAILABLE and TLE_AVAILABLE and (z_unit.device.type != "cpu")
    if can_run_tle:
        return APBCPrototypeMarginTLEFunction.apply(
            z_unit,
            proto_unit,
            logit_scale,
            margins,
            labels,
            apply_margin,
            use_async_load,
        )
    if not allow_fallback:
        raise RuntimeError(
            "Triton-TLE kernel requires FlagTree (`triton.experimental.tle.language`) and a non-CPU accelerator."
        )
    return apbc_prototype_scoring_pytorch(
        z_unit=z_unit,
        proto_unit=proto_unit,
        logit_scale=logit_scale,
        margins=margins,
        labels=labels,
        apply_margin=apply_margin,
    )


def _self_test():
    """Verify forward and backward numerical equivalence between Triton-TLE and PyTorch."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, C, D = 64, 7, 256

    z_ref = F.normalize(torch.randn(B, D, device=device), dim=-1).detach().requires_grad_(True)
    p_ref = F.normalize(torch.randn(C, D, device=device), dim=-1).detach().requires_grad_(True)
    s_ref = torch.tensor(14.2857, device=device, requires_grad=True)

    z_tle = z_ref.detach().clone().requires_grad_(True)
    p_tle = p_ref.detach().clone().requires_grad_(True)
    s_tle = s_ref.detach().clone().requires_grad_(True)

    margins = torch.linspace(0.05, 0.50, C, device=device)
    labels = (torch.rand(B, C, device=device) > 0.75).float()

    for apply_margin in (False, True):
        out_ref = apbc_prototype_scoring_pytorch(z_ref, p_ref, s_ref, margins, labels, apply_margin=apply_margin)
        out_tle = apbc_prototype_scoring_tle(
            z_tle, p_tle, s_tle, margins, labels, apply_margin=apply_margin, allow_fallback=True
        )

        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        out_tle.backward(grad_out)

        fwd_err = (out_ref - out_tle).abs().max().item()
        gz_err = (z_ref.grad - z_tle.grad).abs().max().item()
        gp_err = (p_ref.grad - p_tle.grad).abs().max().item()
        gs_err = (s_ref.grad - s_tle.grad).abs().max().item()

        backend = "Triton-TLE" if (TRITON_AVAILABLE and TLE_AVAILABLE and device.type != "cpu") else "PyTorch-fallback"
        print(
            f"[{backend}] apply_margin={apply_margin} | "
            f"max_err: fwd={fwd_err:.2e}, grad_z={gz_err:.2e}, grad_proto={gp_err:.2e}, grad_scale={gs_err:.2e}"
        )
        assert fwd_err < 1e-4 and gz_err < 1e-4 and gp_err < 1e-4 and gs_err < 1e-3

        z_ref.grad = p_ref.grad = s_ref.grad = None
        z_tle.grad = p_tle.grad = s_tle.grad = None

    print("APBC Triton-TLE numerical parity test passed!")


if __name__ == "__main__":
    _self_test()
