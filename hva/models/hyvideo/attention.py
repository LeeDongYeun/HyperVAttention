import json
from typing import Optional, Tuple

import flashinfer
import torch
import torch.nn.functional as F
from diffusers.models.attention import Attention
from diffusers.models.embeddings import apply_rotary_emb
from flash_attn.flash_attn_interface import flash_attn_varlen_func

from ...kernels.triton.permute import apply_inverse_permutation_triton, permute_tensor_by_labels_triton
from ...clustering_utils import (
    density_calculation,
    density_calculation2,
    dynamic_block_sparse_fwd_flashinfer,
    identify_dynamic_map,
    local_window_clustering_triton,
    kmeans_subset,
    cluster_mask_merge
)
from ...logger import logger
from ...timer import time_logging_decorator
from ...utils.misc import Color


class HunyuanVideoAttnProcessor2_0_FlashAttention:
    """
    This is a custom attention processor that replaces the original attention implementation with flash attention.
    The original implementation is based on the FSDP + mask implementation, which is SLOW. We switch to flash attention + varlen for efficiency.
    """

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        # 1. QKV projections
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

        # 2. QK normalization
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        # 3. Rotational positional embeddings applied to latent stream
        if image_rotary_emb is not None:
            if attn.add_q_proj is None and encoder_hidden_states is not None:
                query = torch.cat(
                    [
                        apply_rotary_emb(query[:, :, : -encoder_hidden_states.shape[1]], image_rotary_emb),
                        query[:, :, -encoder_hidden_states.shape[1] :],
                    ],
                    dim=2,
                )
                key = torch.cat(
                    [
                        apply_rotary_emb(key[:, :, : -encoder_hidden_states.shape[1]], image_rotary_emb),
                        key[:, :, -encoder_hidden_states.shape[1] :],
                    ],
                    dim=2,
                )
            else:
                query = apply_rotary_emb(query, image_rotary_emb)
                key = apply_rotary_emb(key, image_rotary_emb)

        # 4. Encoder condition QKV projection and normalization
        if attn.add_q_proj is not None and encoder_hidden_states is not None:
            encoder_query = attn.add_q_proj(encoder_hidden_states)
            encoder_key = attn.add_k_proj(encoder_hidden_states)
            encoder_value = attn.add_v_proj(encoder_hidden_states)

            encoder_query = encoder_query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_key = encoder_key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_value = encoder_value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_query = attn.norm_added_q(encoder_query)
            if attn.norm_added_k is not None:
                encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([query, encoder_query], dim=2)
            key = torch.cat([key, encoder_key], dim=2)
            value = torch.cat([value, encoder_value], dim=2)

        # 5. Attention - We switch to flash attention for efficiency. That's the only difference from its original implementation.
        # hidden_states = F.scaled_dot_product_attention(
        #     query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        # )
        # query: (B * H, L, D)
        _query = query.permute(2, 0, 1, 3).flatten(1, 2)
        _key = key.permute(2, 0, 1, 3).flatten(1, 2)
        _value = value.permute(2, 0, 1, 3).flatten(1, 2)
        cu_seqlens_q = torch.tensor(
            [0, attention_mask.sum(), attention_mask.numel()], dtype=torch.int32, device=query.device
        )
        cu_seqlens_kv = torch.tensor(
            [0, attention_mask.sum(), attention_mask.numel()], dtype=torch.int32, device=query.device
        )
        max_seqlen_q = attention_mask.numel()
        max_seqlen_kv = attention_mask.numel()
        # _query: (L, B * H, D)
        hidden_states = flash_attn_varlen_func(
            _query, _key, _value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
        )
        hidden_states = hidden_states.permute(1, 0, 2).reshape(query.shape)

        # out: (B, L, H * D)
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # 6. Output projection
        if encoder_hidden_states is not None:
            hidden_states, encoder_hidden_states = (
                hidden_states[:, : -encoder_hidden_states.shape[1]],
                hidden_states[:, -encoder_hidden_states.shape[1] :],
            )

            if getattr(attn, "to_out", None) is not None:
                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)

            if getattr(attn, "to_add_out", None) is not None:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        return hidden_states, encoder_hidden_states


# Define the fast kernels
try:
    import sys

    sys.path.append("hva/kernels/build/")
    import _kernels

    def apply_qk_norm(attn_norm_q, attn_norm_k, query, key):
        """Fast RMSNorm.Input is (B, H, L, D)"""
        assert query.is_contiguous() and key.is_contiguous(), "Query and Key must be contiguous"

        _kernels.rms_norm_forward(query.view(-1, query.shape[-1]), attn_norm_q.weight, attn_norm_q.eps)
        _kernels.rms_norm_forward(key.view(-1, key.shape[-1]), attn_norm_k.weight, attn_norm_k.eps)

        return query, key

    def apply_qk_rope_single(query, key, freqs_cis, encoder_hidden_states):
        assert query.is_contiguous() and key.is_contiguous(), "Query and Key must be contiguous"

        txt_len = encoder_hidden_states.shape[1]
        cos, sin = freqs_cis[0], freqs_cis[1]
        _kernels.apply_qk_rope_inplace_cossin_txtlast(query, key, cos, sin, txt_len)

        return query, key

    def apply_qk_rope_double(query, key, freqs_cis):
        assert query.is_contiguous() and key.is_contiguous(), "Query and Key must be contiguous"

        # Apply RoPE if needed.
        if freqs_cis is not None:
            cos, sin = freqs_cis[0], freqs_cis[1]
            _kernels.apply_qk_rope_inplace_cossin_txtlast(query, key, cos, sin, 0)

        return query, key

    ENABLE_FAST_KERNEL = True

    logger.info(f"{Color.green}Using Fast CUDA and Triton Kernels{Color.reset}")


except ImportError:
    ENABLE_FAST_KERNEL = False

    def apply_qk_norm(attn_norm_q, attn_norm_k, query, key):
        if attn_norm_q is not None:
            query = attn_norm_q(query)
        if attn_norm_k is not None:
            key = attn_norm_k(key)
        return query, key

    def apply_qk_rope_single(query, key, image_rotary_emb, encoder_hidden_states):

        txt_len = encoder_hidden_states.shape[1]
        img_q, txt_q = query[:, :, :-txt_len], query[:, :, -txt_len:]
        img_k, txt_k = key[:, :, :-txt_len], key[:, :, -txt_len:]

        img_q = apply_rotary_emb(img_q, image_rotary_emb)
        img_k = apply_rotary_emb(img_k, image_rotary_emb)

        query = torch.cat([img_q, txt_q], dim=2)
        key = torch.cat([img_k, txt_k], dim=2)

        return query, key

    def apply_qk_rope_double(query, key, image_rotary_emb):

        query = apply_rotary_emb(query, image_rotary_emb)
        key = apply_rotary_emb(key, image_rotary_emb)
        return query, key

    logger.info(f"{Color.red}Disable Fast CUDA and Triton Kernels{Color.reset}")


class HunyuanVideoAttn_HVA_Processor2_0:
    first_layers_fp = 0
    first_times_fp = 0
    last_times_fp = 0
    logging_file = None

    prompt_length = 0
    context_length = 256
    num_frame = 33
    frame_size = 3600
    H = 0
    W = 0

    top_p = 0
    min_kc_ratio = 0

    centroids_init = False
    q_centroids = None
    k_centroids = None

    clustering_iter_init = 0
    clustering_iter_step = 0
    zero_step_clustering_init = False

    q_grid_size = (11, 5, 5)
    k_grid_size = (11, 3, 3)
    q_window_size = (3, 8, 8)
    k_window_size = (3, 8, 8)
    pattern = "HVA"
    
    num_subsets = 18432
    full_clustering_interval = 1

    q_cta_size = 128
    k_cta_size = 96
    merge_margin = 0
    merge_max_cluster_size = 3072

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("Hunyuan_SparseAttn requires PyTorch 2.0, please upgrade PyTorch.")

        kt = (self.num_frame + self.q_grid_size[0] - 1) // self.q_grid_size[0]
        kh = (self.H + self.q_grid_size[1] - 1) // self.q_grid_size[1]
        kw = (self.W + self.q_grid_size[2] - 1) // self.q_grid_size[2]

        num_grids = kt * kh * kw
        self.num_q_centroids = num_grids

        kt = (self.num_frame + self.k_grid_size[0] - 1) // self.k_grid_size[0]
        kh = (self.H + self.k_grid_size[1] - 1) // self.k_grid_size[1]
        kw = (self.W + self.k_grid_size[2] - 1) // self.k_grid_size[2]

        num_grids = kt * kh * kw
        self.num_k_centroids = num_grids

        self.centroids_init = False
        self.q_centroids = None
        self.k_centroids = None

        self.prev_timestep = -1
        self.step_counter = -1
        self.is_cfg_forward = False

        self.need_global_clustering_q = False
        self.need_global_clustering_k = False
    
    @time_logging_decorator("Level 2 - get_qkv")
    def get_qkv(self, attn, hidden_states):
        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        return query, key, value

    @time_logging_decorator("Level 2 - get_transpose_qkv")
    def get_transpose_qkv(self, attn, query, key, value):
        query = query.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()
        key = key.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()
        value = value.unflatten(2, (attn.heads, -1)).transpose(1, 2).contiguous()

        return query, key, value

    @time_logging_decorator("Level 2 - get_qk_norm")
    def get_qk_norm(self, attn, query, key):
        query, key = apply_qk_norm(attn.norm_q, attn.norm_k, query, key)
        return query, key

    @time_logging_decorator("Level 2 - get_rotary_emb")
    def get_rotary_emb(self, attn, query, key, image_rotary_emb, encoder_hidden_states):
        if image_rotary_emb is not None:
            if attn.add_q_proj is None and encoder_hidden_states is not None:
                # Triggered in Single Transformer Block
                query, key = apply_qk_rope_single(query, key, image_rotary_emb, encoder_hidden_states)
            else:
                # Triggered in Double Transformer Block
                query, key = apply_qk_rope_double(query, key, image_rotary_emb)

        return query, key

    @time_logging_decorator("Level 2 - get_encoder_condition_and_concat")
    def get_encoder_condition_and_concat(self, attn, query, key, value, encoder_hidden_states):
        # 4. Encoder condition QKV projection and normalization
        if attn.add_q_proj is not None and encoder_hidden_states is not None:
            encoder_query = attn.add_q_proj(encoder_hidden_states)
            encoder_key = attn.add_k_proj(encoder_hidden_states)
            encoder_value = attn.add_v_proj(encoder_hidden_states)

            encoder_query = encoder_query.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_key = encoder_key.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            encoder_value = encoder_value.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            if attn.norm_added_q is not None:
                encoder_query = attn.norm_added_q(encoder_query)
            if attn.norm_added_k is not None:
                encoder_key = attn.norm_added_k(encoder_key)

            query = torch.cat([query, encoder_query], dim=2)
            key = torch.cat([key, encoder_key], dim=2)
            value = torch.cat([value, encoder_value], dim=2)

        return query, key, value

    @time_logging_decorator("Level 2 - get_cu_max_seqlen")
    def get_cu_max_seqlen(self, attention_mask, device):
        cu_seqlens_q = torch.tensor([0, attention_mask.sum(), attention_mask.numel()], dtype=torch.int32, device=device)
        cu_seqlens_kv = torch.tensor(
            [0, attention_mask.sum(), attention_mask.numel()], dtype=torch.int32, device=device
        )
        max_seqlen_q = attention_mask.numel()
        max_seqlen_kv = attention_mask.numel()
        return cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv

    @time_logging_decorator("Level 2 - get_o")
    def get_o(self, attn, hidden_states, encoder_hidden_states):
        if encoder_hidden_states is not None:
            hidden_states, encoder_hidden_states = (
                hidden_states[:, : -encoder_hidden_states.shape[1]],
                hidden_states[:, -encoder_hidden_states.shape[1] :],
            )

            if getattr(attn, "to_out", None) is not None:
                hidden_states = attn.to_out[0](hidden_states)
                hidden_states = attn.to_out[1](hidden_states)

            if getattr(attn, "to_add_out", None) is not None:
                encoder_hidden_states = attn.to_add_out(encoder_hidden_states)

        return hidden_states, encoder_hidden_states

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        image_rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        if attn.add_q_proj is None and encoder_hidden_states is not None:
            hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        # 1. QKV projections
        query, key, value = self.get_qkv(attn, hidden_states)

        query, key, value = self.get_transpose_qkv(attn, query, key, value)

        # 2. QK normalization
        query, key = self.get_qk_norm(attn, query, key)

        # 3. Rotational positional embeddings applied to latent stream
        query, key = self.get_rotary_emb(attn, query, key, image_rotary_emb, encoder_hidden_states)

        # 4. Encoder condition QKV projection and normalization
        query, key, value = self.get_encoder_condition_and_concat(attn, query, key, value, encoder_hidden_states)

        # 5. Calculate the attention
        # ========================================================================
        cu_max_seqlens = self.get_cu_max_seqlen(attention_mask, query.device)
        hidden_states = self.attention_core_logic(query, key, value, timestep, self.layer_idx, cu_max_seqlens)
        # ========================================================================

        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)

        # 6. Output projection
        hidden_states, encoder_hidden_states = self.get_o(attn, hidden_states, encoder_hidden_states)

        return hidden_states, encoder_hidden_states

    @time_logging_decorator("Level 3 - Dense FlashInfer Attention")
    def flashinfer_attention(self, query, key, value, cu_max_seqlens):
        """
        VarlenFlashInfer Attention. Input is (B, H, L, D).
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens
        out = flashinfer_varlen_func(query, key, value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv)
        return out

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value, cu_max_seqlens):
        """
        Varlen FlashAttention. Input is (B, H, L, D). Need to be converted to (L, B * H, D) for FlashAttention.
        """
        cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv = cu_max_seqlens

        # query: (B * H, L, D)
        _query = query.permute(2, 0, 1, 3).flatten(1, 2)
        _key = key.permute(2, 0, 1, 3).flatten(1, 2)
        _value = value.permute(2, 0, 1, 3).flatten(1, 2)
        # _query: (L, B * H, D)
        hidden_states = flash_attn_varlen_func(
            _query, _key, _value, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
        )
        hidden_states = hidden_states.permute(1, 0, 2).reshape(query.shape)

        # hidden_states: (B, H, L, D)
        return hidden_states

    @time_logging_decorator("Level 3.7 - clustering init")
    def clustering_init(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        
        qlabels, qcentroids, qcluster_sizes, qcluster_sums, qlowe_ratios = local_window_clustering_triton(
            query.view(cfg * num_heads, seq_len, dim),
            (self.num_frame, self.H, self.W),
            self.q_grid_size,
            self.q_window_size,
            self.clustering_iter_init,
        )
        klabels, kcentroids, kcluster_sizes, kcluster_sums, klowe_ratios = local_window_clustering_triton(
            key.view(cfg * num_heads, seq_len, dim),
            (self.num_frame, self.H, self.W),
            self.k_grid_size,
            self.k_window_size,
            self.clustering_iter_init,
        )

        if not self.is_cfg_forward:
            self.q_labels = qlabels
            self.k_labels = klabels
            self.q_cluster_sizes = qcluster_sizes
            self.k_cluster_sizes = kcluster_sizes
            self.q_cluster_sums = qcluster_sums
            self.k_cluster_sums = kcluster_sums
            self.q_subset_indices = torch.topk(qlowe_ratios, self.num_subsets, sorted=False).indices
            self.k_subset_indices = torch.topk(klowe_ratios, self.num_subsets, sorted=False).indices

            self.q_centroids = qcentroids
            self.k_centroids = kcentroids
            
        qiter = self.clustering_iter_step
        kiter = self.clustering_iter_step

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3.7 - clustering step")
    def clustering_step(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()
        
        q_flat = query.view(cfg * num_heads, seq_len, dim)
        k_flat = key.view(cfg * num_heads, seq_len, dim)

        # Compute global clustering decision once per timestep (CFG forward reuses it)
        self.need_global_clustering_q = self.step_counter % self.full_clustering_interval == 0
        self.need_global_clustering_k = self.step_counter % self.full_clustering_interval == 0

        # ---- Q ----
        if self.need_global_clustering_q:
            qlabels, qcentroids, qcluster_sizes, qcluster_sums, qlowe_ratios = local_window_clustering_triton(
                q_flat,
                (self.num_frame, self.H, self.W),
                self.q_grid_size,
                self.q_window_size,
                self.clustering_iter_step,
                init_centroids=self.q_centroids,
            )
            if not self.is_cfg_forward:
                self.q_labels = qlabels
                self.q_cluster_sizes = qcluster_sizes
                self.q_cluster_sums = qcluster_sums
                self.q_subset_indices = torch.topk(qlowe_ratios, self.num_subsets, sorted=False).indices
                self.q_centroids = qcentroids
        else:
            qlabels, qcentroids, qcluster_sizes, qcluster_sums, q_dist = kmeans_subset(
                q_flat,
                self.q_labels,
                self.q_centroids,
                self.q_cluster_sizes,
                self.q_cluster_sums,
                self.q_subset_indices
            )
            if not self.is_cfg_forward:
                self.q_centroids = qcentroids

        # ---- K ----
        if self.need_global_clustering_k:
            klabels, kcentroids, kcluster_sizes, kcluster_sums, klowe_ratios = local_window_clustering_triton(
                k_flat,
                (self.num_frame, self.H, self.W),
                self.k_grid_size,
                self.k_window_size,
                self.clustering_iter_step,
                init_centroids=self.k_centroids,
            )
            if not self.is_cfg_forward:
                self.k_labels = klabels
                self.k_cluster_sizes = kcluster_sizes
                self.k_cluster_sums = kcluster_sums
                self.k_subset_indices = torch.topk(klowe_ratios, self.num_subsets, sorted=False).indices
                self.k_centroids = kcentroids
        else:
            klabels, kcentroids, kcluster_sizes, kcluster_sums, k_dist = kmeans_subset(
                k_flat,
                self.k_labels,
                self.k_centroids,
                self.k_cluster_sizes,
                self.k_cluster_sums,
                self.k_subset_indices
            )
            if not self.is_cfg_forward:
                self.k_centroids = kcentroids

        qiter = self.clustering_iter_step
        kiter = self.clustering_iter_step

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3.5 - token clustering")
    def token_clustering(self, query, key, layer_idx):
        if not self.centroids_init:
            qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.clustering_init(
                query, key, layer_idx
            )
            self.centroids_init = True
            print(f"Centroids initialized at layer {layer_idx}. Init step: {self.clustering_iter_init}")
        else:
            qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.clustering_step(
                query, key, layer_idx
            )

        return qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value, timestep, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()

        if self.is_cfg_forward:
            qlabels = self.q_labels_merged
            klabels = self.k_labels
            q_cluster_sizes = self.q_cluster_sizes_merged.view(cfg, num_heads, -1)
            k_cluster_sizes = self.k_cluster_sizes.view(cfg, num_heads, -1)
            dynamic_map = self.dynamic_map
        else:
            # 1. Token clustering
            qlabels, qcentroids, qcluster_sizes, qiter, klabels, kcentroids, kcluster_sizes, kiter = self.token_clustering(
                query, key, layer_idx
            )

            # 2. Identify dynamic map
            q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, -1)
            k_cluster_sizes = kcluster_sizes.view(cfg, num_heads, -1)

            dynamic_map = identify_dynamic_map(
                qcentroids.view(cfg, num_heads, -1, dim),
                kcentroids.view(cfg, num_heads, -1, dim),
                q_cluster_sizes,
                k_cluster_sizes,
                self.top_p,
                self.min_kc_ratio,
            )

            with time_logging_decorator("Level 3.6 - dynamic map merge"):
                dynamic_map, qlabels, qcluster_sizes = cluster_mask_merge(
                    dynamic_map, qlabels, qcluster_sizes, kcluster_sizes,
                    'q', 'or',
                    TQ=self.q_cta_size, TK=self.k_cta_size,
                    C_MAX=self.merge_max_cluster_size, num_iters=3, margin=self.merge_margin,
                )
                q_cluster_sizes = qcluster_sizes.view(cfg, num_heads, -1)
                self.q_cluster_sizes_merged = q_cluster_sizes
                self.q_labels_merged = qlabels

            self.dynamic_map = dynamic_map

        # 3. Permute the query, key, value
        q_permuted, q_sorted_indices = permute_tensor_by_labels_triton(query, qlabels, dim=2)
        k_permuted, k_sorted_indices = permute_tensor_by_labels_triton(key, klabels, dim=2)
        v_permuted, _ = permute_tensor_by_labels_triton(value, klabels, dim=2, sorted_indices=k_sorted_indices)

        return q_permuted, k_permuted, v_permuted, dynamic_map, q_cluster_sizes, k_cluster_sizes, q_sorted_indices

    @time_logging_decorator("Level 3 - dynamic map post processing")
    def dynamic_map_post_processing(
        self,
        q_perm,
        k_perm,
        v_perm,
        query,
        key,
        value,
        dyn_map,
        qc_sz_s,
        kc_sz_s,
        q_sorted_indices,
        video_length,
        context_length,
        prompt_length,
        unprompt_length,
    ):
        # Update the query, key, value
        query[:, :, :-context_length, :] = q_perm
        key[:, :, :-context_length, :] = k_perm
        value[:, :, :-context_length, :] = v_perm

        # Update the dynamic map
        dyn_map = F.pad(dyn_map, (0, 2, 0, 2), value=0)
        dyn_map[:, :, -2, :-1] = True
        dyn_map[:, :, :-1, -2] = True
        dyn_map[:, :, -1, -1] = True

        # Update the cluster sizes
        qc_sz_s = F.pad(qc_sz_s, (0, 2), value=0)
        qc_sz_s[:, :, -2] = prompt_length
        qc_sz_s[:, :, -1] = unprompt_length
        kc_sz_s = F.pad(kc_sz_s, (0, 2), value=0)
        kc_sz_s[:, :, -2] = prompt_length
        kc_sz_s[:, :, -1] = unprompt_length

        # Update the sorted indices
        q_sorted_indices = F.pad(q_sorted_indices, (0, context_length), value=0)
        q_sorted_indices[:, video_length:] = torch.arange(
            video_length, video_length + context_length, device=q_sorted_indices.device
        )

        q_sorted_indices = q_sorted_indices.unsqueeze(0)

        return query, key, value, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices

    @time_logging_decorator("Level 3 - prepare video part")
    def prepare_video_part(self, query, key, value):
        video_length = self.num_frame * self.frame_size
        query_video = query[:, :, :video_length, :].contiguous()
        key_video = key[:, :, :video_length, :].contiguous()
        value_video = value[:, :, :video_length, :].contiguous()

        attn_output = torch.zeros_like(query)
        return query_video, key_video, value_video, attn_output

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(self, query, key, value, timestep, layer_idx, cu_max_seqlens):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for clustered block sparse attention"

        prompt_length, context_length, num_frame, frame_size = (
            self.prompt_length,
            self.context_length,
            self.num_frame,
            self.frame_size,
        )

        assert (
            seq_len == context_length + num_frame * frame_size
        ), f"Query Shape: {seq_len} is not equivalent to {context_length} + {num_frame} * {frame_size}"

        # Determine if we use Full Attention to calculate
        full_attention_flag = False

        if self.layer_idx < self.first_layers_fp:
            full_attention_flag = True
        if timestep[0] > self.first_times_fp or timestep[0] < self.last_times_fp:
            full_attention_flag = True

        if timestep[0] != self.prev_timestep:
            self.step_counter += 1
            self.prev_timestep = timestep[0]
            self.is_cfg_forward = False
        else:
            self.is_cfg_forward = True

        if full_attention_flag:
            if self.zero_step_clustering_init:
                video_length = self.num_frame * self.frame_size
                query_video = query[:, :, :video_length, :].contiguous()
                key_video = key[:, :, :video_length, :].contiguous()
                self.token_clustering(query_video, key_video, layer_idx)

            output_hidden_states = self.flashinfer_attention(query, key, value, cu_max_seqlens)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)
        else:
            # Due to Hunyuan's design, we need to split the query, key, value into 1. video part, 2. prompt part, 3. Unused prompt part
            video_length = num_frame * frame_size
            unprompt_length = context_length - prompt_length

            # 1. Video part
            query_video, key_video, value_video, attn_output = self.prepare_video_part(query, key, value)

            # Core logic
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = self.semantic_aware_permutation(
                query_video, key_video, value_video, timestep, layer_idx
            )

            # Post-processing to make sure Part 1 and Part 2 can attend each other, while Part 3 is only attended by itself
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = self.dynamic_map_post_processing(
                q_perm,
                k_perm,
                v_perm,
                query,
                key,
                value,
                dyn_map,
                qc_sz_s,
                kc_sz_s,
                q_sorted_indices,
                video_length,
                context_length,
                prompt_length,
                unprompt_length,
            )

            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, is_cpu=False
            )

            attn_output = apply_inverse_permutation_triton(output_permuted, q_sorted_indices, dim=2)

            # Save time, layer, density information to logging file
            if self.logging_file is not None:
                with time_logging_decorator("Level 3 - density calculation and logging"):
                # Create log entry
                    densities = density_calculation(dyn_map, qc_sz_s, kc_sz_s)
                    block_densities = density_calculation2(
                        dyn_map, qc_sz_s, kc_sz_s, self.num_frame*self.H*self.W, self.q_cta_size, self.k_cta_size
                    )

                    avg_density = densities.mean().item()
                    avg_block_density = block_densities.mean().item()
                    log_entry = {
                        "timestep": timestep[0].item(),
                        "layer": layer_idx,
                        "avg_density": avg_density,
                        f"avg_block_density_Q{self.q_cta_size}K{self.k_cta_size}": avg_block_density,
                    }

                    # Append to log file
                    with open(self.logging_file, "a") as f:
                        f.write(json.dumps(log_entry) + "\n")

            return attn_output.reshape(cfg, num_heads, seq_len, dim)


def flashinfer_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv):
    """
    Launcher for the Flashinfer varlen kernel for HunyuanVideo.

    Args:
        q (torch.Tensor): Query tensor, shape [B, H, S, D].
        k (torch.Tensor): Key tensor, shape [B, H, S, D].
        v (torch.Tensor): Value tensor, shape [B, H, S, D].
        block_mask_map (torch.Tensor): Boolean mask, shape [B, H, qc_num, kc_num]. Currently must on CPU.
        block_row_sz (torch.Tensor): Query block sizes, shape [B, H, qc_num]. Currently must on CPU.
        block_col_sz (torch.Tensor): Key block sizes, shape [B, H, kc_num]. Currently must on CPU.
    """

    # Create block mask map
    B, H, S, D = q.shape
    block_row_sz = cu_seqlens_q[1:] - cu_seqlens_q[:-1]
    block_col_sz = cu_seqlens_kv[1:] - cu_seqlens_kv[:-1]
    block_mask_map = torch.tensor(
        [
            [
                True,
                False,
            ],
            [False, True],
        ],
        device=q.device,
        dtype=torch.bool,
    )

    # Expand dims
    block_row_sz = block_row_sz.repeat(B, H, 1)
    block_col_sz = block_col_sz.repeat(B, H, 1)
    block_mask_map = block_mask_map.repeat(B, H, 1, 1)

    # Input shape check
    qc_num = block_row_sz.shape[-1]
    kc_num = block_col_sz.shape[-1]
    assert block_mask_map.shape == (B, H, qc_num, kc_num)

    # Check if block_col_sz and block_row_sz are the same for each head
    assert torch.all(block_col_sz.sum(dim=2) == block_col_sz.sum(dim=2)[0, 0])
    assert torch.all(block_row_sz.sum(dim=2) == block_row_sz.sum(dim=2)[0, 0])

    # Prepare flashinfer wrapper
    float_workspace_buffer = torch.empty(128 * 1024 * 1024, device=q.device)
    wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(float_workspace_buffer, backend="auto")

    # Reshape inputs to (B * H, ...)
    q = q.reshape(B * H, S, D)
    k = k.reshape(B * H, S, D)
    v = v.reshape(B * H, S, D)
    block_mask_map = block_mask_map.reshape(B * H, qc_num, kc_num)
    block_row_sz = block_row_sz.reshape(B * H, qc_num)
    block_col_sz = block_col_sz.reshape(B * H, kc_num)

    wrapper.plan(
        block_mask_map=block_mask_map,
        block_row_sz=block_row_sz,
        block_col_sz=block_col_sz,
        num_qo_heads=B * H,
        num_kv_heads=B * H,
        head_dim=D,
        q_data_type=q.dtype,
        kv_data_type=k.dtype,
    )

    o = wrapper.run(q, k, v)  # [num_qo_heads, qo_len, head_dim]
    o = o.reshape(B, H, S, D)
    return o
