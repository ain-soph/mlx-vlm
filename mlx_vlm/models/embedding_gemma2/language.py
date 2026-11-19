import mlx.core as mx
import mlx.nn as nn

from ..gemma4.language import RMSNormNoScale
from ._kernels import (
    compiled_norm_add,
    compiled_norm_add_scale,
    compiled_rope,
    fused_geglu,
    fused_ple_geglu,
    fused_qkv,
    kernels_disabled,
)
from .config import TextConfig


class RotaryEmbedding(nn.Module):
    """Keep the reference's FP32 angles and activation-dtype cos/sin rounding."""

    def __init__(self, dims, base):
        super().__init__()
        self.dims = dims
        self.base = float(base)
        self._frequencies = 1.0 / (
            base ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        )

    def cos_sin(self, position_ids, dtype):
        angles = position_ids.astype(mx.float32)[..., None] * self._frequencies
        angles = angles[:, None]
        if kernels_disabled():
            angles = mx.concatenate([angles, angles], axis=-1)
        return mx.cos(angles).astype(dtype), mx.sin(angles).astype(dtype)

    def __call__(self, x, position_ids, rope_cache=None):
        if rope_cache is not None:
            key = (self.dims, self.base, x.dtype)
            pair = rope_cache.get(key)
            if pair is None:
                pair = self.cos_sin(position_ids, x.dtype)
                rope_cache[key] = pair
            cos, sin = pair
        else:
            cos, sin = self.cos_sin(position_ids, x.dtype)
        if kernels_disabled():
            half = x.shape[-1] // 2
            rotated = mx.concatenate([-x[..., half:], x[..., :half]], axis=-1)
            return x * cos + rotated * sin
        return compiled_rope(x, cos, sin)


class Attention(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        overrides = config.per_layer_config.get(f"{layer_idx:02d}", {})
        self.head_dim = overrides.get("head_dim", config.head_dim)
        self.num_heads = overrides.get(
            "num_attention_heads", config.num_attention_heads
        )
        self.num_kv_heads = overrides.get(
            "num_key_value_heads", config.num_key_value_heads
        )
        self.q_proj = nn.Linear(
            config.hidden_size,
            self.num_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=config.attention_bias,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.v_norm = RMSNormNoScale(self.head_dim, eps=config.rms_norm_eps)
        layer_type = config.layer_types[layer_idx]
        self.rope = RotaryEmbedding(
            self.head_dim,
            base=config.rope_parameters[layer_type]["rope_theta"],
        )

    def __call__(self, x, mask, position_ids, rope_cache=None):
        batch, length, _ = x.shape
        if kernels_disabled():
            q = self.q_proj(x)
            k = self.k_proj(x)
            v = self.v_proj(x)
        else:
            q, k, v = fused_qkv(x, self.q_proj, self.k_proj, self.v_proj)
        q = self.q_norm(q.reshape(batch, length, self.num_heads, -1))
        k = self.k_norm(k.reshape(batch, length, self.num_kv_heads, -1))
        v = self.v_norm(v.reshape(batch, length, self.num_kv_heads, -1))
        q = self.rope(q.transpose(0, 2, 1, 3), position_ids, rope_cache=rope_cache)
        k = self.rope(k.transpose(0, 2, 1, 3), position_ids, rope_cache=rope_cache)
        v = v.transpose(0, 2, 1, 3)
        if isinstance(mask, list):
            out = mx.concatenate(
                [
                    mx.fast.scaled_dot_product_attention(
                        q[:, :, qs:qe, :],
                        k[:, :, ks:ke, :],
                        v[:, :, ks:ke, :],
                        scale=1.0,
                        mask=cm,
                    )
                    for qs, qe, ks, ke, cm in mask
                ],
                axis=2,
            )
        else:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def __call__(self, x):
        if kernels_disabled():
            return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))
        return self.down_proj(fused_geglu(x, self.gate_proj, self.up_proj))


class PerLayerInputs(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_layers = config.num_hidden_layers
        self.width = config.hidden_size_per_layer_input
        self.scale = config.hidden_size**-0.5
        self.per_layer_model_projection = nn.Linear(
            config.hidden_size, self.num_layers * self.width, bias=False
        )
        self.per_layer_projection_norm = nn.RMSNorm(self.width, eps=config.rms_norm_eps)

    def __call__(self, x):
        projected = self.per_layer_model_projection(x) * self.scale
        projected = projected.reshape(*x.shape[:-1], self.num_layers, self.width)
        return self.per_layer_projection_norm(projected)

    def project_layers(self, x):
        """Return contiguous per-layer normalized inputs with shape (layers, ..., width)."""
        projected = self.per_layer_model_projection(x) * self.scale
        projected = projected.reshape(*x.shape[:-1], self.num_layers, self.width)
        layer_axis = projected.ndim - 2
        perm = [layer_axis, *range(layer_axis), projected.ndim - 1]
        return self.per_layer_projection_norm(projected.transpose(*perm))

    def supports_per_layer(self) -> bool:
        """Return True if per-layer slices can be projected without a full 24-layer buffer."""
        w = getattr(self.per_layer_model_projection, "weight", None)
        return (
            w is not None
            and not hasattr(self.per_layer_model_projection, "scales")
            and getattr(self.per_layer_model_projection, "bias", None) is None
        )

    def project_layer(self, x, layer_idx: int):
        """Project a single layer slice when per-layer projection is linear and unbiased."""
        if not self.supports_per_layer():
            return None
        w = self.per_layer_model_projection.weight
        lo = layer_idx * self.width
        projected = (x @ w[lo : lo + self.width].T) * self.scale
        return self.per_layer_projection_norm(projected)


class PerLayerBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.per_layer_input_gate = nn.Linear(
            config.hidden_size, config.hidden_size_per_layer_input, bias=False
        )
        self.per_layer_projection = nn.Linear(
            config.hidden_size_per_layer_input, config.hidden_size, bias=False
        )
        self.post_per_layer_input_norm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(self, x, per_layer_input, residual_scale=None):
        if kernels_disabled():
            gate = nn.gelu_approx(self.per_layer_input_gate(x)) * per_layer_input
            out = x + self.post_per_layer_input_norm(self.per_layer_projection(gate))
            return out if residual_scale is None else out * residual_scale
        gate = fused_ple_geglu(x, self.per_layer_input_gate, per_layer_input)
        proj = self.per_layer_projection(gate)
        norm = self.post_per_layer_input_norm
        if residual_scale is not None:
            return compiled_norm_add_scale(
                x, proj, norm.weight, residual_scale, norm.eps
            )
        return compiled_norm_add(x, proj, norm.weight, norm.eps)


class EncoderLayer(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.self_attn = Attention(config, layer_idx)
        self.mlp = MLP(config)
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_feedforward_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.ple_block = (
            PerLayerBlock(config) if config.hidden_size_per_layer_input else None
        )
        self.layer_scalar = mx.ones((1,))

    def __call__(
        self,
        x,
        mask,
        position_ids,
        per_layer_input=None,
        rope_cache=None,
    ):
        if kernels_disabled():
            x = x + self.post_attention_layernorm(
                self.self_attn(self.input_layernorm(x), mask, position_ids)
            )
            x = x + self.post_feedforward_layernorm(
                self.mlp(self.pre_feedforward_layernorm(x))
            )
            if self.ple_block is not None:
                x = self.ple_block(x, per_layer_input)
            return x * self.layer_scalar

        attn_out = self.self_attn(
            self.input_layernorm(x), mask, position_ids, rope_cache=rope_cache
        )
        x = compiled_norm_add(
            x,
            attn_out,
            self.post_attention_layernorm.weight,
            self.post_attention_layernorm.eps,
        )
        mlp_out = self.mlp(self.pre_feedforward_layernorm(x))
        if self.ple_block is None:
            return compiled_norm_add_scale(
                x,
                mlp_out,
                self.post_feedforward_layernorm.weight,
                self.layer_scalar,
                self.post_feedforward_layernorm.eps,
            )
        x = compiled_norm_add(
            x,
            mlp_out,
            self.post_feedforward_layernorm.weight,
            self.post_feedforward_layernorm.eps,
        )
        return self.ple_block(x, per_layer_input, residual_scale=self.layer_scalar)


class TextModel(nn.Module):
    def __init__(self, config: TextConfig):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.ple = (
            PerLayerInputs(config) if config.hidden_size_per_layer_input else None
        )
        self.layers = [EncoderLayer(config, i) for i in range(config.num_hidden_layers)]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embedding_projection = nn.Linear(
            config.hidden_size, config.embedding_dim, bias=False
        )

    def __call__(
        self,
        inputs_embeds,
        attention_mask,
        position_ids=None,
        all_valid_mask: bool = False,
    ):
        length = inputs_embeds.shape[1]
        positions = mx.arange(length)
        if position_ids is None:
            position_ids = positions[None]

        if kernels_disabled():
            full_mask = attention_mask[:, None, None, :].astype(mx.bool_)
            sliding_mask = full_mask & (
                mx.abs(positions[:, None] - positions[None, :])
                <= self.config.sliding_window
            )
            per_layer_inputs = self.ple(inputs_embeds) if self.ple is not None else None
            h = inputs_embeds
            for i, layer in enumerate(self.layers):
                mask = (
                    sliding_mask
                    if self.config.layer_types[i] == "sliding_attention"
                    else full_mask
                )
                h = layer(
                    h,
                    mask,
                    position_ids,
                    None if per_layer_inputs is None else per_layer_inputs[:, :, i],
                )
            return self.embedding_projection(self.norm(h))

        full_mask = (
            None
            if (all_valid_mask or attention_mask is None)
            else attention_mask[:, None, None, :].astype(mx.bool_)
        )
        sliding_mask = full_mask
        w = self.config.sliding_window
        if "sliding_attention" in self.config.layer_types and length > w + 1:
            if length > 2048:
                chunk = 1024
                sliding_mask = []
                for qs in range(0, length, chunk):
                    qe = min(qs + chunk, length)
                    ks = max(0, qs - w)
                    ke = min(length, qe + w)
                    band = (
                        mx.abs(positions[qs:qe, None] - positions[None, ks:ke]) <= w
                    )[None, None, :, :]
                    cm = (
                        band
                        if full_mask is None
                        else (full_mask[:, :, :, ks:ke] & band)
                    )
                    sliding_mask.append((qs, qe, ks, ke, cm))
            else:
                band = (
                    mx.abs(positions[:, None] - positions[None, :]) <= w
                )[None, None, :, :]
                sliding_mask = band if full_mask is None else (full_mask & band)

        use_per_layer_ple = self.ple is not None and self.ple.supports_per_layer()
        per_layer_inputs = (
            self.ple.project_layers(inputs_embeds)
            if (self.ple is not None and not use_per_layer_ple)
            else None
        )
        rope_cache = {}
        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            mask = (
                sliding_mask
                if self.config.layer_types[i] == "sliding_attention"
                else full_mask
            )
            ple_i = (
                None
                if self.ple is None
                else (
                    self.ple.project_layer(inputs_embeds, i)
                    if use_per_layer_ple
                    else per_layer_inputs[i]
                )
            )
            h = layer(
                h,
                mask,
                position_ids,
                ple_i,
                rope_cache=rope_cache,
            )
        return self.embedding_projection(self.norm(h))
