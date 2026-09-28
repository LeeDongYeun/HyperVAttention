import json
import sys
import warnings
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers.models.attention_processor import Attention

from ...kernels.triton.permute import apply_inverse_permutation_triton, permute_tensor_by_labels_triton
from ...kernels.triton.rmsnorm import triton_rmsnorm_forward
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

try:
    # raise ImportError  # TODO: Remove this
    sys.path.append("hva/kernels/build/")
    import _kernels
    # query: [B, H, N, D]
    def apply_rotary_emb(query: torch.Tensor, key: torch.Tensor, freqs: torch.Tensor):
        freqs_cos, freqs_sin = freqs # [[1, N, 1, D], [1, N, 1, D]]
        freqs_real = freqs_cos.squeeze(0).squeeze(1)[:, 0::2].contiguous().to(torch.float32) # [N, D/2]
        freqs_imag = freqs_sin.squeeze(0).squeeze(1)[:, 0::2].contiguous().to(torch.float32) # [N, D/2]

        _kernels.apply_qk_rope_inplace_cossin_complex(query, key, freqs_real, freqs_imag, 0)  # len_text_prompt = 0
        return query, key

    ENABLE_FAST_KERNEL = True

    logger.info(f"{Color.green}Using Fast CUDA and Triton Kernels{Color.reset}")


except ImportError:
    warnings.warn("Could not import RoPE / Norm kernels! Falling back to PyTorch implementation.")

    # query: [1, 32760, 40, 128] rotary emb [[1, 32760, 1, 128], [1, 32760, 1, 128]]
    def apply_rotary_emb(query: torch.Tensor, key: torch.Tensor, freqs: tuple):    
        def _apply_rotary_emb(hidden_states: torch.Tensor, freqs_cos: torch.Tensor, freqs_sin: torch.Tensor):
            x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
            cos = freqs_cos[..., 0::2]
            sin = freqs_sin[..., 1::2]
            out = torch.empty_like(hidden_states)
            out[..., 0::2] = x1 * cos - x2 * sin
            out[..., 1::2] = x1 * sin + x2 * cos
            return out.type_as(hidden_states)
        
        freqs_cos, freqs_sin = freqs
        query = _apply_rotary_emb(query, freqs_cos, freqs_sin)
        key = _apply_rotary_emb(key, freqs_cos, freqs_sin)
        return query, key

    ENABLE_FAST_KERNEL = False

    logger.info(f"{Color.red}Disable Fast CUDA and Triton Kernels{Color.reset}")


class WanAttn_HVA_Processor:
    first_layers_fp = 0
    first_times_fp = 0
    last_times_fp = 0
    logging_file = None

    context_length = 0
    num_frame = 0
    frame_size = 0
    H = 0
    W = 0

    num_layers = 0
    top_p = 0
    min_kc_ratio = 0

    clustering_iter_init = 0
    clustering_iter_step = 0
    zero_step_clustering_init = False

    q_grid_size = (7, 6, 6)
    k_grid_size = (6, 4, 4)
    q_window_size = (3, 8, 8)
    k_window_size = (3, 8, 8)
    pattern = "HVA"
    
    num_subsets = 12288
    full_clustering_interval = 1

    q_cta_size = 128
    k_cta_size = 96
    merge_margin = 0
    merge_max_cluster_size = 2048

    def __init__(self, layer_idx):
        self.layer_idx = layer_idx
        if not hasattr(F, "scaled_dot_product_attention"):
            raise ImportError("WanAttnProcessor2_0 requires PyTorch 2.0. To use it, please upgrade PyTorch to 2.0.")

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

        self.need_global_clustering_q = False              # cached decision (reused by CFG forward)
        self.need_global_clustering_k = False
    
    @time_logging_decorator("Level 2 - qkv")
    def get_qkv_projections(self, attn, hidden_states, encoder_hidden_states):
        # encoder_hidden_states is only passed for cross-attention
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states

        if attn.fused_projections:
            if not attn.is_cross_attention:
                # In self-attention layers, we can fuse the entire QKV projection into a single linear
                query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
            else:
                # In cross-attention layers, we can only fuse the KV projections into a single linear
                query = attn.to_q(hidden_states)
                key, value = attn.to_kv(encoder_hidden_states).chunk(2, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(encoder_hidden_states)
            value = attn.to_v(encoder_hidden_states)
        return query, key, value
    
    def _get_added_kv_projections(self, attn, encoder_hidden_states_img):
        if attn.fused_projections and hasattr(attn, 'to_added_kv'):
            key_img, value_img = attn.to_added_kv(encoder_hidden_states_img).chunk(2, dim=-1)
        else:
            key_img = attn.add_k_proj(encoder_hidden_states_img)
            value_img = attn.add_v_proj(encoder_hidden_states_img)
        return key_img, value_img

    @time_logging_decorator("Level 2 - qk_norm")
    def get_qk_norm(self, attn, query, key):
        if isinstance(attn.norm_q, torch.nn.RMSNorm) and ENABLE_FAST_KERNEL:
            query = triton_rmsnorm_forward(query, attn.norm_q.weight, attn.norm_q.eps)
        else:
            query = attn.norm_q(query)

        if isinstance(attn.norm_k, torch.nn.RMSNorm) and ENABLE_FAST_KERNEL:
            key = triton_rmsnorm_forward(key, attn.norm_k.weight, attn.norm_k.eps)
        else:
            key = attn.norm_k(key)
        return query, key

    @time_logging_decorator("Level 2 - rotary_emb")
    def get_rotary_emb(self, query, key, rotary_emb):

        if rotary_emb is not None:
            query, key = apply_rotary_emb(query, key, rotary_emb)

        return query, key

    @time_logging_decorator("Level 2 - output")
    def get_o(self, attn, query, hidden_states, hidden_states_img):
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3)
        hidden_states = hidden_states.type_as(query)

        if hidden_states_img is not None:
            hidden_states = hidden_states + hidden_states_img

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        return hidden_states

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        rotary_emb: Optional[torch.Tensor] = None,
        timestep: Optional[int] = None,
    ) -> torch.Tensor:
        encoder_hidden_states_img = None
        if attn.add_k_proj is not None:
            # 512 is the context length of the text encoder, hardcoded for now
            image_context_length = encoder_hidden_states.shape[1] - 512
            encoder_hidden_states_img = encoder_hidden_states[:, :image_context_length]
            encoder_hidden_states = encoder_hidden_states[:, image_context_length:]
        
        query, key, value = self.get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query, key = self.get_qk_norm(attn, query, key)

        query = query.unflatten(2, (attn.heads, -1))
        key = key.unflatten(2, (attn.heads, -1))
        value = value.unflatten(2, (attn.heads, -1))

        if ENABLE_FAST_KERNEL:
            query = query.transpose(1, 2).contiguous()
            key = key.transpose(1, 2).contiguous()
            value = value.transpose(1, 2).contiguous()
            query, key = self.get_rotary_emb(query, key, rotary_emb)
        else:
            query, key = self.get_rotary_emb(query, key, rotary_emb)
            query = query.transpose(1, 2).contiguous()
            key = key.transpose(1, 2).contiguous()
            value = value.transpose(1, 2).contiguous()

        # I2V task
        hidden_states_img = None
        if encoder_hidden_states_img is not None:
            key_img, value_img = self._get_added_kv_projections(attn, encoder_hidden_states_img)
            key_img = attn.norm_added_k(key_img)

            key_img = key_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)
            value_img = value_img.unflatten(2, (attn.heads, -1)).transpose(1, 2)

            hidden_states_img = F.scaled_dot_product_attention(
                query, key_img, value_img, attn_mask=None, dropout_p=0.0, is_causal=False
            )
            hidden_states_img = hidden_states_img.transpose(1, 2).flatten(2, 3)
            hidden_states_img = hidden_states_img.type_as(query)

        # # ============================== Save QKV ==============================
        # save_flag = timestep[0] % 4 == 0 and self.layer_idx % 4 == 0
        # print(f"save_flag: {save_flag}, timestep: {timestep[0]}, layer_idx: {self.layer_idx}")
        # save_dir = f"assets/hva_tensors"
        # if save_flag:
        #     save_qkvx(query, key, value, hidden_states, save_dir, self.layer_idx, timestep[0].item())

        # ========================================================================
        if timestep is None:  # Cross Attention in Wan
            hidden_states = F.scaled_dot_product_attention(
                query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
            )
        else:  # The main attention
            hidden_states = self.attention_core_logic(query, key, value, timestep)
        # ========================================================================

        hidden_states = self.get_o(attn, query, hidden_states, hidden_states_img)

        return hidden_states

    @time_logging_decorator("Level 3 - Dense Flash Attention")
    def flash_attention(self, query, key, value):
        output_hidden_states = F.scaled_dot_product_attention(query, key, value, dropout_p=0.0, is_causal=False)
        return output_hidden_states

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

        return qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes

    @time_logging_decorator("Level 3.7 - clustering step")
    def clustering_step(self, query, key, layer_idx):
        cfg, num_heads, seq_len, dim = query.size()

        q_flat = query.view(cfg * num_heads, seq_len, dim)
        k_flat = key.view(cfg * num_heads, seq_len, dim)

        # Compute global clustering or subset decision once per timestep (CFG forward reuses it)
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

        return qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes

    @time_logging_decorator("Level 3.5 - token clustering")
    def token_clustering(self, query, key, layer_idx):
        if not self.centroids_init:
            qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes = self.clustering_init(
                query, key, layer_idx
            )
            self.centroids_init = True
            print(f"Centroids initialized at layer {layer_idx}. Init step: {self.clustering_iter_init}")
        else:
            qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes = self.clustering_step(
                query, key, layer_idx
            )

        return qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes

    @time_logging_decorator("Level 3 - semantic aware permutation")
    def semantic_aware_permutation(self, query, key, value):
        cfg, num_heads, seq_len, dim = query.size()

        if self.is_cfg_forward:
            qlabels = self.q_labels_merged
            klabels = self.k_labels
            q_cluster_sizes = self.q_cluster_sizes_merged.view(cfg, num_heads, -1)
            k_cluster_sizes = self.k_cluster_sizes.view(cfg, num_heads, -1)
            dynamic_map = self.dynamic_map
        else:
            # 1. K-means clustering
            qlabels, qcentroids, qcluster_sizes, klabels, kcentroids, kcluster_sizes = self.token_clustering(
                query, key, self.layer_idx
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
        v_permuted, v_sorted_indices = permute_tensor_by_labels_triton(
            value, klabels, dim=2, sorted_indices=k_sorted_indices
        )

        return q_permuted, k_permuted, v_permuted, dynamic_map, q_cluster_sizes, k_cluster_sizes, q_sorted_indices

    @time_logging_decorator("Level 2 - attention core logic")
    def attention_core_logic(self, query, key, value, timestep):
        cfg, num_heads, seq_len, dim = query.size()
        assert cfg == 1, "Batch size must be 1 for clustered block sparse attention"

        context_length, num_frame, frame_size = self.context_length, self.num_frame, self.frame_size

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
                self.token_clustering(query_video, key_video, self.layer_idx)

            output_hidden_states = self.flash_attention(query, key, value)
            return output_hidden_states.reshape(cfg, num_heads, seq_len, dim)

        else:
            q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, q_sorted_indices = self.semantic_aware_permutation(
                query, key, value
            )

            output_permuted = dynamic_block_sparse_fwd_flashinfer(
                q_perm, k_perm, v_perm, dyn_map, qc_sz_s, kc_sz_s, is_cpu=False
            )

            attn_output = apply_inverse_permutation_triton(output_permuted, q_sorted_indices, dim=2)

            # Save time, layer, density information to logging file
            if self.logging_file is not None:
                with time_logging_decorator("Level 3 - density calculation and logging"):
                    # 4. Calculate density
                    densities = density_calculation(dyn_map, qc_sz_s, kc_sz_s)
                    block_densities = density_calculation2(
                        dyn_map, qc_sz_s, kc_sz_s, self.num_frame*self.H*self.W, self.q_cta_size, self.k_cta_size
                    )

                    if not self.is_cfg_forward:
                        forward_type = 'non_cfg'
                    else:
                        forward_type = 'cfg'

                    avg_density = densities.mean().item()
                    avg_block_density = block_densities.mean().item()
                    log_entry = {
                        "type": forward_type,
                        "timestep": timestep[0].item(),
                        "layer": self.layer_idx,
                        "avg_density": avg_density,
                        f"avg_block_density_Q{self.q_cta_size}K{self.k_cta_size}": avg_block_density,
                    }

                    with open(self.logging_file, "a") as f:
                        f.write(json.dumps(log_entry) + "\n")

            return attn_output.reshape(cfg, num_heads, seq_len, dim)
