import os

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

if os.environ.get("DEVICE") == "cpu":
    mx.set_default_device(mx.cpu)

from mlx_vlm.models.embedding_gemma2 import Model, ModelConfig, TextConfig
from mlx_vlm.models.embedding_gemma2 import _kernels


def _cosine_min(a: mx.array, b: mx.array, mask: mx.array | None = None) -> float:
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    an = mx.sqrt(mx.sum(af * af, axis=-1))
    bn = mx.sqrt(mx.sum(bf * bf, axis=-1))
    cos = mx.sum(af * bf, axis=-1) / mx.maximum(an * bn, 1e-12)
    if mask is not None:
        cos = mx.where(mask.astype(mx.bool_), cos, 1.0)
    mx.eval(cos)
    return float(mx.min(cos).item())


def _make_model(
    *,
    num_layers: int = 4,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    sliding_window: int = 64,
    dtype: mx.Dtype = mx.bfloat16,
    seed: int = 7,
) -> Model:
    mx.random.seed(seed)
    layer_types = [
        "full_attention" if i == num_layers - 1 else "sliding_attention"
        for i in range(num_layers)
    ]
    per_layer_config = {
        f"{num_layers - 1:02d}": {"head_dim": 128, "num_key_value_heads": 1}
    }
    text_cfg = TextConfig(
        vocab_size=256,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        hidden_size_per_layer_input=128,
        embedding_dim=128,
        sliding_window=sliding_window,
        layer_types=layer_types,
        per_layer_config=per_layer_config,
    )
    model = Model(ModelConfig(text_config=text_cfg))
    for layer in model.language_model.layers:
        d = layer.self_attn.head_dim
        layer.self_attn.q_norm.weight = mx.full((d,), 0.25, dtype=dtype)
        layer.self_attn.k_norm.weight = mx.full((d,), 0.25, dtype=dtype)
    model.set_dtype(dtype)
    mx.eval(model.parameters())
    return model


def test_tensor_ops_probe_and_kill_switch(monkeypatch):
    monkeypatch.delenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", raising=False)
    assert not _kernels.kernels_disabled()
    if _kernels.on_gpu() and mx.metal.device_info().get("architecture", "").startswith(
        "applegpu_g17"
    ):
        # On M5+ GPUs, Metal TensorOps probe must succeed.
        assert _kernels.tensor_ops_available() is True
    # More generally, whenever M5 tensor_ops probe returns True, kill-switch must disable it.
    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    assert _kernels.kernels_disabled() is True
    assert _kernels.tensor_ops_available() is False


@pytest.mark.parametrize(
    "act_dtype,weight_dtype",
    [
        (mx.bfloat16, mx.bfloat16),
        (mx.float16, mx.float16),
        (mx.float32, mx.bfloat16),
        (mx.float32, mx.float16),
    ],
)
@pytest.mark.parametrize("shape", [(1, 1), (1, 16), (3, 37), (2, 70)])
def test_fused_kernel_primitives_parity(
    monkeypatch, act_dtype, weight_dtype, shape
):
    mx.random.seed(11)
    hidden, inter, ple_w = 128, 256, 128
    batch, seq = shape
    x = (mx.random.normal((batch, seq, hidden)) * 0.25).astype(act_dtype)
    gate = nn.Linear(hidden, inter, bias=False)
    up = nn.Linear(hidden, inter, bias=False)
    gate.set_dtype(weight_dtype)
    up.set_dtype(weight_dtype)

    ple_gate = nn.Linear(hidden, ple_w, bias=False)
    ple_gate.set_dtype(weight_dtype)
    ple_in = (mx.random.normal((batch, seq, ple_w)) * 0.25).astype(act_dtype)

    q_proj = nn.Linear(hidden, 256, bias=False)
    k_proj = nn.Linear(hidden, 128, bias=False)
    v_proj = nn.Linear(hidden, 128, bias=False)
    for mod in (q_proj, k_proj, v_proj):
        mod.set_dtype(weight_dtype)

    mx.eval(
        x,
        ple_in,
        gate.parameters(),
        up.parameters(),
        ple_gate.parameters(),
        q_proj.parameters(),
        k_proj.parameters(),
        v_proj.parameters(),
    )

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    base_geglu = _kernels.fused_geglu(x, gate, up)
    base_ple = _kernels.fused_ple_geglu(x, ple_gate, ple_in)
    base_q, base_k, base_v = _kernels.fused_qkv(x, q_proj, k_proj, v_proj)
    mx.eval(base_geglu, base_ple, base_q, base_k, base_v)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt_geglu = _kernels.fused_geglu(x, gate, up)
    opt_ple = _kernels.fused_ple_geglu(x, ple_gate, ple_in)
    opt_q, opt_k, opt_v = _kernels.fused_qkv(x, q_proj, k_proj, v_proj)
    mx.eval(opt_geglu, opt_ple, opt_q, opt_k, opt_v)

    tol = 2e-2 if weight_dtype in (mx.bfloat16, mx.float16) and act_dtype == weight_dtype else 2e-3
    assert _cosine_min(opt_geglu, base_geglu) >= 0.9999
    assert _cosine_min(opt_ple, base_ple) >= 0.9999
    assert _cosine_min(opt_q, base_q) >= 0.9999
    assert _cosine_min(opt_k, base_k) >= 0.9999
    assert _cosine_min(opt_v, base_v) >= 0.9999
    np.testing.assert_allclose(
        np.asarray(opt_geglu.astype(mx.float32)),
        np.asarray(base_geglu.astype(mx.float32)),
        rtol=tol,
        atol=tol,
    )
    np.testing.assert_allclose(
        np.asarray(opt_ple.astype(mx.float32)),
        np.asarray(base_ple.astype(mx.float32)),
        rtol=tol,
        atol=tol,
    )
    for o, r in ((opt_q, base_q), (opt_k, base_k), (opt_v, base_v)):
        np.testing.assert_allclose(
            np.asarray(o.astype(mx.float32)),
            np.asarray(r.astype(mx.float32)),
            rtol=tol,
            atol=tol,
        )


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize(
    "shape,use_padding",
    [
        ((1, 16), False),
        ((4, 37), True),
        ((2, 160), True),
    ],
)
def test_model_parity_across_dtypes_and_shapes(monkeypatch, dtype, shape, use_padding):
    model = _make_model(dtype=dtype, sliding_window=64)
    bsz, seq = shape
    mx.random.seed(23)
    input_ids = mx.random.randint(1, 250, (bsz, seq))
    if use_padding:
        lengths = [max(3, seq - i * (seq // max(bsz, 2) // 2)) for i in range(bsz)]
        mask = mx.array(
            [[1 if j < ln else 0 for j in range(seq)] for ln in lengths],
            dtype=mx.int32,
        )
    else:
        mask = None

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    ref = model(input_ids, attention_mask=mask)
    mx.eval(ref.text_embeds, ref.last_hidden_state)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt = model(input_ids, attention_mask=mask)
    mx.eval(opt.text_embeds, opt.last_hidden_state)

    embed_thr = 0.9999 if dtype == mx.bfloat16 else 0.99999
    hs_thr = 0.999 if dtype == mx.bfloat16 else 0.9999
    assert _cosine_min(opt.text_embeds, ref.text_embeds) >= embed_thr
    min_cos_hs = _cosine_min(
        opt.last_hidden_state, ref.last_hidden_state, mask=mask if use_padding else None
    )
    assert min_cos_hs >= hs_thr


def test_long_sequence_chunked_sdpa_parity(monkeypatch):
    model = _make_model(num_layers=2, sliding_window=256, dtype=mx.bfloat16, seed=31)
    mx.random.seed(37)
    input_ids = mx.random.randint(1, 250, (1, 2500))
    mask = mx.array([[1 if j < 2410 else 0 for j in range(2500)]], dtype=mx.int32)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    ref = model(input_ids, attention_mask=mask)
    mx.eval(ref.text_embeds)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt = model(input_ids, attention_mask=mask)
    mx.eval(opt.text_embeds)
    assert _cosine_min(opt.text_embeds, ref.text_embeds) >= 0.9999


def test_mixed_float32_activations_with_bfloat16_weights(monkeypatch):
    model = _make_model(num_layers=4, sliding_window=64, dtype=mx.bfloat16, seed=41)
    mx.random.seed(43)
    embeds = mx.random.normal((2, 32, 128)).astype(mx.float32) * 0.25
    mask = mx.ones((2, 32), dtype=mx.int32)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    ref = model.language_model(embeds, mask)
    mx.eval(ref)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt = model.language_model(embeds, mask, all_valid_mask=True)
    mx.eval(opt)

    assert _cosine_min(opt, ref) >= 0.99999


def test_explicit_position_ids_exact_match(monkeypatch):
    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    model = _make_model(num_layers=2, sliding_window=64, dtype=mx.bfloat16, seed=51)
    input_ids = mx.array([[1, 2, 3, 4, 5]])
    implicit = model(input_ids)
    explicit = model(input_ids, position_ids=mx.arange(input_ids.shape[1])[None])
    mx.eval(implicit.text_embeds, explicit.text_embeds, implicit.last_hidden_state, explicit.last_hidden_state)
    np.testing.assert_array_equal(
        np.asarray(explicit.text_embeds.astype(mx.float32)),
        np.asarray(implicit.text_embeds.astype(mx.float32)),
    )
    np.testing.assert_array_equal(
        np.asarray(explicit.last_hidden_state.astype(mx.float32)),
        np.asarray(implicit.last_hidden_state.astype(mx.float32)),
    )


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
def test_quantized_linear_fallback_parity(monkeypatch, dtype):
    model = _make_model(num_layers=2, sliding_window=64, dtype=dtype, seed=61)
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    assert model.language_model.ple.supports_per_layer() is False
    input_ids = mx.array([[5, 9, 13, 17, 21, 25], [2, 4, 6, 8, 10, 0]])
    mask = mx.array([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0]])

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    ref = model(input_ids, attention_mask=mask)
    mx.eval(ref.text_embeds)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt = model(input_ids, attention_mask=mask)
    mx.eval(opt.text_embeds)
    min_cos = 0.999999 if dtype == mx.float32 else 0.9995
    assert _cosine_min(opt.text_embeds, ref.text_embeds) >= min_cos


@pytest.mark.parametrize("tf32", ["0", "1"])
def test_tf32_relaxed_mode_parity(monkeypatch, tf32):
    monkeypatch.setenv("MLX_ENABLE_TF32", tf32)
    mx.random.seed(71)
    x = (mx.random.normal((2, 64, 128)) * 0.25).astype(mx.float32)
    gate = nn.Linear(128, 256, bias=False)
    up = nn.Linear(128, 256, bias=False)
    ple_gate = nn.Linear(128, 128, bias=False)
    q_proj = nn.Linear(128, 256, bias=False)
    k_proj = nn.Linear(128, 128, bias=False)
    v_proj = nn.Linear(128, 128, bias=False)
    for mod in (gate, up, ple_gate, q_proj, k_proj, v_proj):
        mod.set_dtype(mx.bfloat16)
    ple_in = (mx.random.normal((2, 64, 128)) * 0.25).astype(mx.float32)
    mx.eval(
        x,
        ple_in,
        gate.parameters(),
        up.parameters(),
        ple_gate.parameters(),
        q_proj.parameters(),
        k_proj.parameters(),
        v_proj.parameters(),
    )

    assert _kernels._use_relaxed(x.dtype, gate.weight.dtype) is (tf32 == "1")

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "1")
    ref_g = _kernels.fused_geglu(x, gate, up)
    ref_p = _kernels.fused_ple_geglu(x, ple_gate, ple_in)
    ref_q, ref_k, ref_v = _kernels.fused_qkv(x, q_proj, k_proj, v_proj)
    mx.eval(ref_g, ref_p, ref_q, ref_k, ref_v)

    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    opt_g = _kernels.fused_geglu(x, gate, up)
    opt_p = _kernels.fused_ple_geglu(x, ple_gate, ple_in)
    opt_q, opt_k, opt_v = _kernels.fused_qkv(x, q_proj, k_proj, v_proj)
    mx.eval(opt_g, opt_p, opt_q, opt_k, opt_v)

    for o, r in (
        (opt_g, ref_g),
        (opt_p, ref_p),
        (opt_q, ref_q),
        (opt_k, ref_k),
        (opt_v, ref_v),
    ):
        assert _cosine_min(o, r) >= 0.99999


def test_ple_per_layer_matches_project_layers(monkeypatch):
    monkeypatch.setenv("MLX_VLM_DISABLE_GEMMA2_KERNELS", "0")
    model = _make_model(num_layers=4, sliding_window=64, dtype=mx.bfloat16, seed=81)
    assert model.language_model.ple.supports_per_layer() is True
    mx.random.seed(82)
    x = (mx.random.normal((2, 32, 128)) * 0.25).astype(mx.bfloat16)
    mask = mx.ones((2, 32), dtype=mx.int32)
    mx.eval(x, mask)

    layered = model.language_model.ple.project_layers(x)
    per_layer = mx.stack(
        [model.language_model.ple.project_layer(x, i) for i in range(4)], axis=0
    )
    mx.eval(layered, per_layer)
    assert _cosine_min(per_layer, layered) >= 0.999999

    out_per_layer = model.language_model(x, mask, all_valid_mask=True)
    orig_supports = model.language_model.ple.supports_per_layer
    model.language_model.ple.supports_per_layer = lambda: False
    try:
        out_proj_layers = model.language_model(x, mask, all_valid_mask=True)
    finally:
        model.language_model.ple.supports_per_layer = orig_supports
    mx.eval(out_per_layer, out_proj_layers)
    assert _cosine_min(out_per_layer, out_proj_layers) >= 0.999999
