import math
from dataclasses import replace

import torch
import torch.distributed as dist
import torch.nn as nn
import triton
from einops import rearrange
from packaging import version
from torch.distributed._shard.sharded_tensor import ShardedTensor

from megatron.module import MegatronModule
from megatron.module.attention import norm_tpl
from megatron.module.linear import Linear, LinearConfig
from megatron.step_storage import get_step_storage

try:
    import fla
    from fla.modules import FusedRMSNormGated, ShortConvolution
    from fla.modules.convolution import causal_conv1d
    from fla.ops.kda import chunk_kda
except ImportError:
    import warnings

    warnings.warn(
        'KDA requires the `fla-core` package, which is not currently installed. '
        'Please run `pip install fla-core` or `pip install git+https://github.com/fla-org/flash-linear-attention.git`. '
        'Runtime errors will occur if you attempt to use KDA models.'
    )
    fla = None
    FusedRMSNormGated, ShortConvolution = None, None
    causal_conv1d = None
    chunk_kda = None


class KimiDeltaAttention(MegatronModule):

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        hidden_size: int,
        linear_config: LinearConfig,
        output_linear_config: LinearConfig,
        norm_config: norm_tpl,
        use_full_rank_gate: bool = False,
        log_perhead_decay: bool = False,
        reduce_activations=[],
        layer_number: int = 0,
        cp_group: dist.ProcessGroup | None = None,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.hidden_size = hidden_size
        self.reduce_activations = reduce_activations
        self.use_full_rank_gate = use_full_rank_gate
        self.log_perhead_decay = log_perhead_decay

        self.layer_number = layer_number
        self.cp_group = cp_group

        if fla is None or version.parse(fla.__version__) < version.parse("0.4.1"):
            raise RuntimeError("fla-core >= 0.4.1 is required for KDA")

        if self.cp_group is not None:
            self.cp_rank = dist.get_rank(self.cp_group)
            self.cp_world_size = dist.get_world_size(self.cp_group)
        else:
            self.cp_rank = 0
            self.cp_world_size = 1

        assert (hidden_size * num_heads) % 4 == 0, 'hidden_size * num_heads must be divisible by 4'

        projection_size = self.head_dim * self.num_heads

        self.q_proj = Linear(replace(linear_config, in_features=hidden_size, out_features=projection_size))
        self.k_proj = Linear(replace(linear_config, in_features=hidden_size, out_features=projection_size))
        self.v_proj = Linear(replace(linear_config, in_features=hidden_size, out_features=projection_size))

        self.q_conv1d = ShortConvolution(
            hidden_size=projection_size,
            kernel_size=4,
            activation='silu',
            dtype=torch.float32
        )
        self.k_conv1d = ShortConvolution(
            hidden_size=projection_size,
            kernel_size=4,
            activation='silu',
            dtype=torch.float32
        )
        self.v_conv1d = ShortConvolution(
            hidden_size=projection_size,
            kernel_size=4,
            activation='silu',
            dtype=torch.float32
        )

        self.b_proj = Linear(replace(linear_config, in_features=hidden_size, out_features=self.num_heads))

        self.f_proj = nn.Sequential(
            Linear(replace(linear_config, in_features=hidden_size, out_features=self.head_dim)),
            Linear(replace(linear_config, in_features=self.head_dim, out_features=projection_size)),
        )
        if self.use_full_rank_gate:
            self.g_proj = Linear(replace(linear_config, in_features=hidden_size, out_features=projection_size))
        else:
            self.g_proj = nn.Sequential(
                Linear(replace(linear_config, in_features=hidden_size, out_features=self.head_dim)),
                Linear(replace(linear_config, in_features=self.head_dim, out_features=projection_size)),
            )

        self.o_norm = FusedRMSNormGated(
            hidden_size=self.head_dim,
            activation='sigmoid',
            eps=norm_config.eps,
            device=torch.cuda.current_device(),
            dtype=torch.float32,
        )
        self.o_proj = Linear(replace(output_linear_config, in_features=projection_size, out_features=hidden_size))

        num_even_heads = triton.next_power_of_2(self.num_heads)
        with torch.no_grad():
            A_log = torch.log(torch.empty(num_even_heads, dtype=torch.float32).uniform_(1, 16))
            dt = torch.exp(torch.rand(projection_size) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)).clamp_(
                min=1e-4
            )
            # Inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
            dt_bias = dt + torch.log(-torch.expm1(-dt))

            # NOTE: Weight decay for `A_log` and `dt_bias` is disabled.
            # Since the `_no_weight_decay` attribute is unreliable in this context,
            # we explicitly disable it using an alternative mechanism.
            A_log._no_weight_decay = True
            dt_bias._no_weight_decay = True

            self.A_log = nn.Parameter(A_log)
            self.dt_bias = nn.Parameter(dt_bias)

    def forward(
        self,
        hidden_states,
        attention_mask,
        cu_seqlens=None,
        maxseqlen=None,
        encoder_output=None,
        inference_params=None,
        rotary_pos_emb=None,
    ):
        assert attention_mask is None  # must use varlen implementation
        assert encoder_output is None  # do not support cross attn
        assert cu_seqlens is not None and maxseqlen is not None  # must use varlen implementation

        hidden_states = rearrange(hidden_states, 't b d -> b t d').contiguous()
        # [batch_size, seq_len, *]
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)
        g = self.f_proj(hidden_states)
        beta = self.b_proj(hidden_states).float().sigmoid()

        A_log = self.A_log.view(-1)[:self.num_heads].contiguous()
        dt_bias = self.dt_bias

        o = kda_combined(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            q_conv1d_weight=self.q_conv1d.weight,
            k_conv1d_weight=self.k_conv1d.weight,
            v_conv1d_weight=self.v_conv1d.weight,
            conv1d_activation=self.q_conv1d.activation,
            cu_seqlens=cu_seqlens,
            cp_group=self.cp_group,
            cp_world_size=self.cp_world_size,
            cp_rank=self.cp_rank,
        )

        o = self.o_norm(o, rearrange(self.g_proj(hidden_states), '... (h d) -> ... h d', d=self.head_dim))
        o = rearrange(o, 'b t h d -> t b (h d)').contiguous()
        o = self.o_proj(o)

        if self.log_perhead_decay:
            self.store_perhead_decay(g)

        return o

    def sharded_state_dict(
        self,
        prefix: str = '',
    ) -> dict[str, ShardedTensor]:
        return super().sharded_state_dict(prefix)

    @torch.no_grad()
    def store_perhead_decay(self, g):
        storage = get_step_storage()
        if not storage.is_expensive_log_step:
            return

        from fla.ops.kda.gate import fused_kda_gate

        g = rearrange(g.detach(), '... (h d) -> ... h d', d=self.head_dim)
        g = rearrange(fused_kda_gate(g, self.A_log.view(-1), self.dt_bias).exp(), '... h d -> (... d) h')
        storage.kda_perhead_decay_min[self.layer_number - 1] = g.min(0)[0]
        storage.kda_perhead_decay_max[self.layer_number - 1] = g.max(0)[0]
        storage.kda_perhead_decay_mean[self.layer_number - 1] += g.mean(0)


def kda_combined(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    q_conv1d_weight: torch.Tensor,
    k_conv1d_weight: torch.Tensor,
    v_conv1d_weight: torch.Tensor,
    conv1d_activation: str,
    cu_seqlens: torch.Tensor,
    cp_group: dist.ProcessGroup | None = None,
    cp_world_size: int = 1,
    cp_rank: int = 0,
):
    batch_size, _, num_heads = beta.shape
    head_dim = q.shape[-1] // num_heads

    q_conv1d_weight, k_conv1d_weight, v_conv1d_weight = map(
        lambda x: rearrange(x, 'd 1 w -> d w'), (q_conv1d_weight, k_conv1d_weight, v_conv1d_weight)
    )
    if cp_world_size > 1:
        from megatron.core.comm_utils import all_to_all

        q, k, v, g, beta = map(lambda x: all_to_all(x, 2, 1, cp_group), (q, k, v, g, beta))
        q_conv1d_weight, k_conv1d_weight, v_conv1d_weight = map(
            lambda x: x.chunk(cp_world_size, dim=0)[cp_rank], (q_conv1d_weight, k_conv1d_weight, v_conv1d_weight)
        )

        num_heads_per_rank = num_heads // cp_world_size
        num_bias_per_rank = num_heads_per_rank * head_dim

        A_log = A_log[cp_rank * num_heads_per_rank:(cp_rank + 1) * num_heads_per_rank]
        dt_bias = dt_bias[cp_rank * num_bias_per_rank:(cp_rank + 1) * num_bias_per_rank]

    if batch_size > 1:
        q, k, v, g, beta = map(lambda x: rearrange(x, 'b t ... -> 1 (b t) ...'), (q, k, v, g, beta))

    q, _ = causal_conv1d(x=q, weight=q_conv1d_weight, activation=conv1d_activation, cu_seqlens=cu_seqlens)
    k, _ = causal_conv1d(x=k, weight=k_conv1d_weight, activation=conv1d_activation, cu_seqlens=cu_seqlens)
    v, _ = causal_conv1d(x=v, weight=v_conv1d_weight, activation=conv1d_activation, cu_seqlens=cu_seqlens)

    q, k, v, g = map(lambda x: rearrange(x, '... (h d) -> ... h d', d=head_dim), (q, k, v, g))
    o, _ = chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        A_log=A_log,
        dt_bias=dt_bias,
        use_qk_l2norm_in_kernel=True,
        use_gate_in_kernel=True,
        cu_seqlens=cu_seqlens,
    )

    if batch_size > 1:
        o = o.view(batch_size, -1, *o.shape[2:])

    if cp_world_size > 1:
        o = all_to_all(o, 1, 2, cp_group)

    return o
