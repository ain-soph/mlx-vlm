# Copyright © 2026 Apple Inc.

"""Model-specific Metal TensorOps kernels and compiled ops for EmbeddingGemma 2."""

import os
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn

_METAL_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

METAL_FUNC float _gemma2_tanh_gelu(float x) {
    float x3 = x * x * x;
    return 0.5f * x * (1.0f + metal::precise::tanh(0.7978845608028654f * (x + 0.044715f * x3)));
}
"""

_BODY_GEGLU = """
const int M = x_shape[0], K = x_shape[1], N = wg_shape[0];
const int m_lo = int(threadgroup_position_in_grid.y) * BM;
const int n_lo = int(threadgroup_position_in_grid.x) * BN;
const int rows = min(BM, M - m_lo);
const int cols = min(BN, N - n_lo);
if (rows <= 0 || cols <= 0) return;

const device AT* ax = (const device AT*)x + size_t(m_lo) * K;
const device WT* bgp = (const device WT*)wg + size_t(n_lo) * K;
const device WT* bup = (const device WT*)wu + size_t(n_lo) * K;
device OT* yp = (device OT*)y + size_t(m_lo) * N + n_lo;

using extents_t = dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_tensor_t = tensor<device AT, extents_t, tensor_inline>;
using b_tensor_t = tensor<device WT, extents_t, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    BM, BN, BK, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

auto acc_g = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, float>();
auto acc_u = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, float>();
for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
}

const bool inside = (rows == BM) && (cols == BN);
if (inside && K % BK == 0) {
    a_tensor_t tA((device AT*)ax, extents_t(K, rows), strides_t{1, K});
    b_tensor_t tBg((device WT*)bgp, extents_t(K, cols), strides_t{1, K});
    b_tensor_t tBu((device WT*)bup, extents_t(K, cols), strides_t{1, K});
    for (int k = 0; k < K; k += BK) {
        auto lhs = tA.template slice<BK, BM>(k, 0);
        auto rhs_g = tBg.template slice<BK, BN>(k, 0);
        auto rhs_u = tBu.template slice<BK, BN>(k, 0);
        op.run(lhs, rhs_g, acc_g);
        op.run(lhs, rhs_u, acc_u);
    }
} else {
    for (int k = 0; k < K; k += BK) {
        const int kk = min(BK, K - k);
        a_tensor_t vA((device AT*)(ax + k), extents_t(kk, rows), strides_t{1, K});
        b_tensor_t vBg((device WT*)(bgp + k), extents_t(kk, cols), strides_t{1, K});
        b_tensor_t vBu((device WT*)(bup + k), extents_t(kk, cols), strides_t{1, K});
        op.run(vA, vBg, acc_g);
        op.run(vA, vBu, acc_u);
    }
}

if (inside) {
    auto out_t = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, OT>();
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        out_t[i] = static_cast<OT>(_gemma2_tanh_gelu(acc_g[i]) * acc_u[i]);
    }
    tensor<device OT, extents_t, tensor_inline> tC(yp, extents_t(cols, rows), strides_t{1, N});
    auto c_slice = tC.template slice<BN, BM>(0, 0);
    out_t.store(c_slice);
} else {
    for (unsigned short i = 0; i < acc_g.get_capacity(); ++i) {
        if (acc_g.is_valid_element(i)) {
            auto ids = acc_g.get_multidimensional_index(i);
            const int n = ids[0], m = ids[1];
            if (m < rows && n < cols) {
                yp[size_t(m) * N + n] = static_cast<OT>(_gemma2_tanh_gelu(acc_g[i]) * acc_u[i]);
            }
        }
    }
}
"""

_BODY_PLE_GEGLU = """
const int M = x_shape[0], K = x_shape[1], N = w_shape[0];
const int m_lo = int(threadgroup_position_in_grid.y) * BM;
const int n_lo = int(threadgroup_position_in_grid.x) * BN;
const int rows = min(BM, M - m_lo);
const int cols = min(BN, N - n_lo);
if (rows <= 0 || cols <= 0) return;

const device AT* ax = (const device AT*)x + size_t(m_lo) * K;
const device WT* bp = (const device WT*)w + size_t(n_lo) * K;
const device PT* pp = (const device PT*)ple + size_t(m_lo) * N + n_lo;
device OT* yp = (device OT*)y + size_t(m_lo) * N + n_lo;

using extents_t = dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_tensor_t = tensor<device AT, extents_t, tensor_inline>;
using b_tensor_t = tensor<device WT, extents_t, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    BM, BN, BK, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

auto acc = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, float>();
for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
}

const bool inside = (rows == BM) && (cols == BN);
if (inside && K % BK == 0) {
    a_tensor_t tA((device AT*)ax, extents_t(K, rows), strides_t{1, K});
    b_tensor_t tB((device WT*)bp, extents_t(K, cols), strides_t{1, K});
    for (int k = 0; k < K; k += BK) {
        auto lhs = tA.template slice<BK, BM>(k, 0);
        auto rhs = tB.template slice<BK, BN>(k, 0);
        op.run(lhs, rhs, acc);
    }
} else {
    for (int k = 0; k < K; k += BK) {
        const int kk = min(BK, K - k);
        a_tensor_t vA((device AT*)(ax + k), extents_t(kk, rows), strides_t{1, K});
        b_tensor_t vB((device WT*)(bp + k), extents_t(kk, cols), strides_t{1, K});
        op.run(vA, vB, acc);
    }
}

for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
        auto ids = acc.get_multidimensional_index(i);
        const int n = ids[0], m = ids[1];
        if (m < rows && n < cols) {
            const float pv = float(pp[size_t(m) * N + n]);
            yp[size_t(m) * N + n] = static_cast<OT>(_gemma2_tanh_gelu(acc[i]) * pv);
        }
    }
}
"""

_BODY_QKV = """
const int M = x_shape[0], K = x_shape[1];
const int Nq = wq_shape[0], Nk = wk_shape[0], Nv = wv_shape[0];
const int tq = (Nq + BN - 1) / BN;
const int tk = (Nk + BN - 1) / BN;
const int tx = int(threadgroup_position_in_grid.x);
const int m_lo = int(threadgroup_position_in_grid.y) * BM;
const int rows = min(BM, M - m_lo);
if (rows <= 0) return;

const device WT* wp = (const device WT*)wq;
device OT* yp = (device OT*)yq;
int N = Nq;
int n_lo = tx * BN;
if (tx >= tq + tk) {
    wp = (const device WT*)wv;
    yp = (device OT*)yv;
    N = Nv;
    n_lo = (tx - tq - tk) * BN;
} else if (tx >= tq) {
    wp = (const device WT*)wk;
    yp = (device OT*)yk;
    N = Nk;
    n_lo = (tx - tq) * BN;
}
const int cols = min(BN, N - n_lo);
if (cols <= 0) return;

const device AT* ax = (const device AT*)x + size_t(m_lo) * K;
wp += size_t(n_lo) * K;
yp += size_t(m_lo) * N + n_lo;

using extents_t = dextents<int32_t, 2>;
using strides_t = metal::array<int32_t, 2>;
using a_tensor_t = tensor<device AT, extents_t, tensor_inline>;
using b_tensor_t = tensor<device WT, extents_t, tensor_inline>;

constexpr auto desc = matmul2d_descriptor(
    BM, BN, BK, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate);
matmul2d<desc, execution_simdgroups<4>> op;

auto acc = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, float>();
for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
}

const bool inside = (rows == BM) && (cols == BN);
if (inside && K % BK == 0) {
    a_tensor_t tA((device AT*)ax, extents_t(K, rows), strides_t{1, K});
    b_tensor_t tB((device WT*)wp, extents_t(K, cols), strides_t{1, K});
    for (int k = 0; k < K; k += BK) {
        auto lhs = tA.template slice<BK, BM>(k, 0);
        auto rhs = tB.template slice<BK, BN>(k, 0);
        op.run(lhs, rhs, acc);
    }
} else {
    for (int k = 0; k < K; k += BK) {
        const int kk = min(BK, K - k);
        a_tensor_t vA((device AT*)(ax + k), extents_t(kk, rows), strides_t{1, K});
        b_tensor_t vB((device WT*)(wp + k), extents_t(kk, cols), strides_t{1, K});
        op.run(vA, vB, acc);
    }
}

if (inside) {
    auto out_t = op.template get_destination_cooperative_tensor<a_tensor_t, b_tensor_t, OT>();
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        out_t[i] = static_cast<OT>(acc[i]);
    }
    tensor<device OT, extents_t, tensor_inline> tC(yp, extents_t(cols, rows), strides_t{1, N});
    auto c_slice = tC.template slice<BN, BM>(0, 0);
    out_t.store(c_slice);
} else {
    for (unsigned short i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
            auto ids = acc.get_multidimensional_index(i);
            const int n = ids[0], m = ids[1];
            if (m < rows && n < cols) {
                yp[size_t(m) * N + n] = static_cast<OT>(acc[i]);
            }
        }
    }
}
"""

_SUPPORTED_PAIRS = {
    (mx.float32, mx.bfloat16): mx.float32,
    (mx.float32, mx.float16): mx.float32,
    (mx.bfloat16, mx.bfloat16): mx.bfloat16,
    (mx.float16, mx.float16): mx.float16,
}


def kernels_disabled() -> bool:
    """Return True when the explicit runtime kill-switch is set."""
    return os.environ.get("MLX_VLM_DISABLE_GEMMA2_KERNELS") == "1"


def _use_relaxed(x_dtype: mx.Dtype, w_dtype: mx.Dtype) -> bool:
    """Match MLX Steel matmul TF32 behavior for float32 mixed-precision inputs."""
    return (
        x_dtype == mx.float32 or w_dtype == mx.float32
    ) and os.environ.get("MLX_ENABLE_TF32", "1") != "0"


def on_gpu() -> bool:
    """Return True when executing on MLX Metal GPU."""
    return mx.metal.is_available() and mx.default_device().type == mx.DeviceType.gpu


@lru_cache(maxsize=1)
def _probe_tensor_ops() -> bool:
    """Probe MetalPerformancePrimitives tensor_ops availability once per process."""
    if not mx.metal.is_available():
        return False
    prev = mx.default_device()
    try:
        mx.set_default_device(mx.gpu)
        k = mx.fast.metal_kernel(
            name="embedding_gemma2_tensor_ops_probe",
            input_names=["a", "b"],
            output_names=["c"],
            header=_METAL_HEADER,
            source="""
            if (threadgroup_position_in_grid.x > 0) return;
            constexpr auto desc = matmul2d_descriptor(
                16, 16, 16, false, true, false, matmul2d_descriptor::mode::multiply);
            matmul2d<desc, execution_simdgroups<4>> op;
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)a, dextents<int32_t, 2>(16, 16));
            tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)b, dextents<int32_t, 2>(16, 16));
            auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
            op.run(tA, tB, acc);
            tensor<device float, dextents<int32_t, 2>, tensor_inline> tC((device float*)c, dextents<int32_t, 2>(16, 16));
            acc.store(tC);
            """,
        )
        out = k(
            inputs=[
                mx.zeros((16, 16), dtype=mx.bfloat16),
                mx.zeros((16, 16), dtype=mx.bfloat16),
            ],
            grid=(128, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(16, 16)],
            output_dtypes=[mx.float32],
        )[0]
        mx.eval(out)
        return True
    except Exception:
        return False
    finally:
        mx.set_default_device(prev)


def tensor_ops_available() -> bool:
    """Return True if Metal tensor_ops kernels are enabled and supported on this device."""
    return not kernels_disabled() and on_gpu() and _probe_tensor_ops()


@lru_cache(maxsize=1)
def _geglu_kernel():
    return mx.fast.metal_kernel(
        name="embedding_gemma2_geglu",
        input_names=["x", "wg", "wu"],
        output_names=["y"],
        header=_METAL_HEADER,
        source=_BODY_GEGLU,
    )


@lru_cache(maxsize=1)
def _ple_geglu_kernel():
    return mx.fast.metal_kernel(
        name="embedding_gemma2_ple_geglu",
        input_names=["x", "w", "ple"],
        output_names=["y"],
        header=_METAL_HEADER,
        source=_BODY_PLE_GEGLU,
    )


@lru_cache(maxsize=1)
def _qkv_kernel():
    return mx.fast.metal_kernel(
        name="embedding_gemma2_qkv",
        input_names=["x", "wq", "wk", "wv"],
        output_names=["yq", "yk", "yv"],
        header=_METAL_HEADER,
        source=_BODY_QKV,
    )


compiled_geglu = mx.compile(lambda a, b: nn.gelu_approx(a) * b)
compiled_norm_add = mx.compile(
    lambda residual, branch, w, eps: residual + mx.fast.rms_norm(branch, w, eps)
)
compiled_norm_add_scale = mx.compile(
    lambda residual, branch, w, scale, eps: (
        residual + mx.fast.rms_norm(branch, w, eps)
    )
    * scale
)


def _rope_rotate(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


compiled_rope = mx.compile(_rope_rotate)


def linear_weight(layer) -> mx.array | None:
    """Return the 2D weight matrix of an unbiased nn.Linear, else None."""
    if (
        isinstance(layer, nn.Linear)
        and not hasattr(layer, "scales")
        and getattr(layer, "bias", None) is None
        and getattr(layer, "weight", None) is not None
        and layer.weight.ndim == 2
    ):
        return layer.weight
    return None


def _can_run_matmul2d(x_2d: mx.array, w: mx.array, bn: int, bk: int) -> mx.Dtype | None:
    if not tensor_ops_available():
        return None
    out_dtype = _SUPPORTED_PAIRS.get((x_2d.dtype, w.dtype))
    if out_dtype is None:
        return None
    m, k = x_2d.shape
    n, wk = w.shape
    if m == 0 or k == 0 or n == 0 or wk != k:
        return None
    # Guard minimum tile alignment for fast TensorOps paths; smaller test shapes fall back cleanly.
    if k < 16 or n < 16:
        return None
    del bn, bk
    return out_dtype


def fused_geglu(x: mx.array, gate_proj, up_proj) -> mx.array:
    """Fused tanh_gelu(x @ gate.T) * (x @ up.T) in registers on M5 Metal."""
    wg = linear_weight(gate_proj)
    wu = linear_weight(up_proj)
    if wg is not None and wu is not None and wg.dtype == wu.dtype and wg.shape == wu.shape:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        bn, bk = 64, 32
        out_dtype = _can_run_matmul2d(x_2d, wg, bn, bk)
        if out_dtype is not None:
            m = x_2d.shape[0]
            n = wg.shape[0]
            bm = 16 if m < 64 else 64
            grid_x = ((n + bn - 1) // bn) * 128
            grid_y = (m + bm - 1) // bm
            relaxed = _use_relaxed(x_2d.dtype, wg.dtype)
            y = _geglu_kernel()(
                inputs=[x_2d, wg, wu],
                template=[
                    ("AT", x_2d.dtype),
                    ("WT", wg.dtype),
                    ("OT", out_dtype),
                    ("BM", bm),
                    ("BN", bn),
                    ("BK", bk),
                    ("RELAXED", relaxed),
                ],
                grid=(grid_x, grid_y, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m, n)],
                output_dtypes=[out_dtype],
            )[0]
            return y.reshape(*orig_shape[:-1], n)
    if kernels_disabled():
        return nn.gelu_approx(gate_proj(x)) * up_proj(x)
    return compiled_geglu(gate_proj(x), up_proj(x))


def fused_ple_geglu(x: mx.array, gate_proj, ple: mx.array) -> mx.array:
    """Fused tanh_gelu(x @ gate.T) * ple on M5 Metal."""
    w = linear_weight(gate_proj)
    if w is not None and ple.shape[:-1] == x.shape[:-1] and ple.shape[-1] == w.shape[0]:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        ple_2d = ple.reshape(-1, w.shape[0])
        bn, bk = 64, 32
        out_dtype = _can_run_matmul2d(x_2d, w, bn, bk)
        if out_dtype is not None and ple_2d.dtype in (mx.float32, mx.bfloat16, mx.float16):
            m = x_2d.shape[0]
            n = w.shape[0]
            bm = 16 if m < 64 else 64
            grid_x = ((n + bn - 1) // bn) * 128
            grid_y = (m + bm - 1) // bm
            relaxed = _use_relaxed(x_2d.dtype, w.dtype)
            y = _ple_geglu_kernel()(
                inputs=[x_2d, w, ple_2d],
                template=[
                    ("AT", x_2d.dtype),
                    ("WT", w.dtype),
                    ("PT", ple_2d.dtype),
                    ("OT", out_dtype),
                    ("BM", bm),
                    ("BN", bn),
                    ("BK", bk),
                    ("RELAXED", relaxed),
                ],
                grid=(grid_x, grid_y, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(m, n)],
                output_dtypes=[out_dtype],
            )[0]
            return y.reshape(*orig_shape[:-1], n)
    if kernels_disabled():
        return nn.gelu_approx(gate_proj(x)) * ple
    return compiled_geglu(gate_proj(x), ple)


def fused_qkv(x: mx.array, q_proj, k_proj, v_proj) -> tuple[mx.array, mx.array, mx.array]:
    """Single-launch 3-output QKV projection for small token counts (M < 64) on M5 Metal."""
    wq = linear_weight(q_proj)
    wk = linear_weight(k_proj)
    wv = linear_weight(v_proj)
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1])
    m = x_2d.shape[0]
    if (
        m < 64
        and wq is not None
        and wk is not None
        and wv is not None
        and wq.dtype == wk.dtype == wv.dtype
    ):
        bn, bk = 64, 32
        out_dtype = _can_run_matmul2d(x_2d, wq, bn, bk)
        if out_dtype is not None:
            nq, nk, nv = wq.shape[0], wk.shape[0], wv.shape[0]
            if nq >= 16 and nk >= 16 and nv >= 16 and nq % bn == 0 and nk % bn == 0 and nv % bn == 0:
                bm = 16
                tx = (nq // bn) + (nk // bn) + (nv // bn)
                grid_y = (m + bm - 1) // bm
                relaxed = _use_relaxed(x_2d.dtype, wq.dtype)
                yq, yk, yv = _qkv_kernel()(
                    inputs=[x_2d, wq, wk, wv],
                    template=[
                        ("AT", x_2d.dtype),
                        ("WT", wq.dtype),
                        ("OT", out_dtype),
                        ("BM", bm),
                        ("BN", bn),
                        ("BK", bk),
                        ("RELAXED", relaxed),
                    ],
                    grid=(tx * 128, grid_y, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(m, nq), (m, nk), (m, nv)],
                    output_dtypes=[out_dtype, out_dtype, out_dtype],
                )
                lead = orig_shape[:-1]
                return yq.reshape(*lead, nq), yk.reshape(*lead, nk), yv.reshape(*lead, nv)
    return q_proj(x), k_proj(x), v_proj(x)
