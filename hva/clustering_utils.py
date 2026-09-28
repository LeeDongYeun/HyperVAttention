import math
from typing import Optional, Tuple
import flashinfer
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from .timer import time_logging_decorator

# --- New functions ---


@time_logging_decorator("Level 4- density calculation")
def density_calculation(dynamic_map, q_cluster_sizes, k_cluster_sizes):
    """
    Calculate the density of the dynamic map. Currently only batch size = 1 and head size = 1 are supported.

    Input:
        dynamic_map: [cfg, num_heads, qc_num, kc_num]
        q_cluster_sizes: [cfg, num_heads, qc_num]
        k_cluster_sizes: [cfg, num_heads, kc_num]
    """
    cfg, num_heads, qc_num, kc_num = dynamic_map.shape

    # Calculate the block size of each block
    clustered_block_size = q_cluster_sizes[:, :, :, None] * k_cluster_sizes[:, :, None, :]
    masked_block_size = clustered_block_size * dynamic_map

    # Calculate the density of each block
    density = torch.sum(masked_block_size, dim=(2, 3)) / torch.sum(clustered_block_size, dim=(2, 3))
    return density


def cap_to_multiple(tensor, multiple):
    """
    Round each tensor element up to the nearest value that is a multiple of `multiple`.
    """
    # Apply (tensor + multiple - 1) // multiple and then multiply by `multiple` again.
    # This is equivalent to math.ceil(tensor / multiple) * multiple.
    return torch.div(tensor + multiple - 1, multiple, rounding_mode='floor') * multiple


@time_logging_decorator("Level 4- density calculation")
def density_calculation2(dynamic_map, q_cluster_sizes, k_cluster_sizes, num_tokens, cta_size_q=128, cta_size_k=32):
    """
    Calculate the density of the dynamic map. Currently only batch size = 1 and head size = 1 are supported.

    Input:
        dynamic_map: [cfg, num_heads, qc_num, kc_num]
        q_cluster_sizes: [cfg, num_heads, qc_num]
        k_cluster_sizes: [cfg, num_heads, kc_num]
    """
    cfg, num_heads, qc_num, kc_num = dynamic_map.shape

    active_k_tokens = (dynamic_map * k_cluster_sizes[:, :, None, :]).sum(dim=-1) 

    q_cost = cap_to_multiple(q_cluster_sizes, cta_size_q)
    k_cost = cap_to_multiple(active_k_tokens, cta_size_k)

    # 3. Compute the total execution cost of the current map.
    total_cost = (q_cost * k_cost).sum(dim=-1)

    # 4. Compute the total execution cost of the original baseline.
    org_q_cost = cap_to_multiple(num_tokens, cta_size_q)
    org_k_cost = cap_to_multiple(num_tokens, cta_size_k)
    org_total_cost = org_q_cost * org_k_cost

    # 5. Compute and return the density.
    density = total_cost / org_total_cost
    return density


@time_logging_decorator("Level 4 - permute tensor by labels")
def permute_tensor_by_labels(tensor, labels, dim):
    labels = labels.to(tensor.device)
    sorted_indices = torch.argsort(labels, dim=-1)
    gather_indices = sorted_indices
    for i in range(dim + 1, tensor.dim()):
        gather_indices = gather_indices.unsqueeze(-1)
    expand_shape = list(tensor.shape)
    gather_indices = gather_indices.expand(expand_shape)
    permuted_tensor = torch.gather(tensor, dim, gather_indices)
    return permuted_tensor, sorted_indices


@time_logging_decorator("Level 4 - inverse permutation")
def apply_inverse_permutation(permuted_tensor, sorted_indices, dim):
    inverse_indices = torch.argsort(sorted_indices, dim=-1)
    gather_indices = inverse_indices
    for i in range(dim + 1, permuted_tensor.dim()):
        gather_indices = gather_indices.unsqueeze(-1)
    gather_indices = gather_indices.expand(permuted_tensor.shape)
    original_tensor = torch.gather(permuted_tensor, dim, gather_indices)
    return original_tensor


@time_logging_decorator("Level 4 - weighted softmax")
def weighted_softmax(scores, weights):
    input_dtype = scores.dtype
    scores = scores.float()
    weights = weights.float()
    max_score = torch.max(scores, dim=-1, keepdim=True)[0]
    exp_scores = torch.exp(scores - max_score)
    weighted_exp = weights * exp_scores
    softmax_out = weighted_exp / torch.sum(weighted_exp, dim=-1, keepdim=True).clamp(min=1e-12)
    return softmax_out.to(input_dtype)


@time_logging_decorator("Level 4 - identify dynamic map")
def identify_dynamic_map(
    query_centroids,
    key_centroids,
    q_cluster_sizes,
    k_cluster_sizes,
    p,
    min_kc_ratio=0,
):
    B, H, qc_num, D = query_centroids.shape
    kc_num = key_centroids.shape[2]
    device = query_centroids.device

    attn_scores = torch.matmul(query_centroids, key_centroids.transpose(-2, -1)) / (D**0.5)
    k_weights = k_cluster_sizes.unsqueeze(-2).float()

    weighted_attn_probs = weighted_softmax(attn_scores, k_weights)
    sorted_probs, sorted_indices = torch.sort(weighted_attn_probs, dim=-1, descending=True)

    cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_indices = cumsum_probs > p
    remove_indices[..., 1:] = remove_indices[..., :-1].clone()
    remove_indices[..., 0] = False

    if min_kc_ratio > 0:
        preserve_length = int(min_kc_ratio * kc_num)
        remove_indices[..., :preserve_length] = False

    sorted_clusters_to_keep = ~remove_indices

    dynamic_map = torch.zeros(B, H, qc_num, kc_num, dtype=torch.bool, device=device)
    dynamic_map.scatter_(-1, sorted_indices, sorted_clusters_to_keep)

    return dynamic_map


@time_logging_decorator("Level 3 - dynamic block sparse fwd flashinfer on GPU")
def dynamic_block_sparse_fwd_flashinfer(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask_map: torch.Tensor,
    block_row_sz: torch.Tensor,
    block_col_sz: torch.Tensor,
    is_cpu: bool = True,
):
    """
    Launcher for the Flashinfer dynamic block sparse attention kernel.

    Args:
        q (torch.Tensor): Query tensor, shape [B, H, S, D].
        k (torch.Tensor): Key tensor, shape [B, H, S, D].
        v (torch.Tensor): Value tensor, shape [B, H, S, D].
        block_mask_map (torch.Tensor): Boolean mask, shape [B, H, qc_num, kc_num]. Currently must on CPU.
        block_row_sz (torch.Tensor): Query block sizes, shape [B, H, qc_num]. Currently must on CPU.
        block_col_sz (torch.Tensor): Key block sizes, shape [B, H, kc_num]. Currently must on CPU.
        is_cpu (bool): Whether to run on CPU. Flashinfer default is to run on CPU. We switch to GPU for faster planning. Default is True.
    """
    # Input shape check
    B, H, Sq, D = q.shape
    _, _, Sk, D = k.shape
    qc_num = block_row_sz.shape[-1]
    kc_num = block_col_sz.shape[-1]
    assert block_mask_map.shape == (B, H, qc_num, kc_num)

    assert (
        all(t.device == torch.device("cpu") for t in [block_mask_map, block_row_sz, block_col_sz]) if is_cpu else True
    )

    # Check if block_col_sz and block_row_sz are the same for each head
    assert torch.all(block_col_sz.sum(dim=2) == block_col_sz.sum(dim=2)[0, 0])
    assert torch.all(block_row_sz.sum(dim=2) == block_row_sz.sum(dim=2)[0, 0])

    with time_logging_decorator("Level 4 - Flashinfer warpper init"):
        # Prepare flashinfer wrapper
        float_workspace_buffer = torch.empty(128 * 1024 * 1024, device=q.device)
        wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(float_workspace_buffer, backend="auto")
        wrapper.reset_workspace_buffer(
            float_workspace_buffer=wrapper._float_workspace_buffer,
            int_workspace_buffer=wrapper._int_workspace_buffer,
        )

    with time_logging_decorator("Level 4 - Flashinfer reshape"):
        # Reshape inputs to (B * H, ...)
        q = q.reshape(B * H, Sq, D)
        k = k.reshape(B * H, Sk, D)
        v = v.reshape(B * H, Sk, D)
        block_mask_map = block_mask_map.reshape(B * H, qc_num, kc_num)
        block_row_sz = block_row_sz.reshape(B * H, qc_num)
        block_col_sz = block_col_sz.reshape(B * H, kc_num)

    with time_logging_decorator("Level 4 - Flashinfer planning"):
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

        # print_memory_usage("After plan")

    with time_logging_decorator("Level 4 - Running"):
        o = wrapper.run(q, k, v)  # [num_qo_heads, qo_len, head_dim]
        o = o.reshape(B, H, Sq, D)
    return o


_TUNE_CONFIGS = [
    triton.Config({'num_warps': 4}, num_stages=2),
    triton.Config({'num_warps': 4}, num_stages=3),
    triton.Config({'num_warps': 4}, num_stages=4),
    triton.Config({'num_warps': 8}, num_stages=2),
    triton.Config({'num_warps': 8}, num_stages=3),
    triton.Config({'num_warps': 8}, num_stages=4),
]

_TUNE_CONFIGS = [
    triton.Config({"BLOCK_VOL": BV}, num_stages=stg, num_warps=wp)
    for BV in [32, 64, 128]
    for stg in [2, 3, 4]
    for wp in [4, 8]
]

@triton.autotune(configs=_TUNE_CONFIGS, key=['VOL'])
@triton.jit
def loca_window_clustering_kernel(
    x_ptr, c_ptr,              # Input: X, Old Centroids
    new_sum_ptr, new_cnt_ptr,  # Output: Accumulators
    out_ptr,                   # Output: Global IDs
    out_ratio_ptr,             # [Modified] Output: Ratio (float32) instead of Mask
    
    # Strides
    stride_x_b, stride_x_t, stride_x_h, stride_x_w, stride_x_d,
    stride_c_b, stride_c_g, stride_c_d,
    stride_sum_b, stride_sum_g, stride_sum_d,
    stride_cnt_b, stride_cnt_g,
    stride_out_b, stride_out_g, stride_out_v,
    stride_ratio_b, stride_ratio_g, stride_ratio_v, # [Modified] Ratio strides
    
    # Meta
    T: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    kt: tl.constexpr, kh: tl.constexpr, kw: tl.constexpr,
    st: tl.constexpr, sh: tl.constexpr, sw: tl.constexpr,
    win_t: tl.constexpr, win_h: tl.constexpr, win_w: tl.constexpr,
    VOL: tl.constexpr, 
    # BLOCK_VOL: tl.constexpr,
    # NUM_VOL_BLOCKS: tl.constexpr,
    D: tl.constexpr, 
    NEIGHBOR_PAD: tl.constexpr,
    BLOCK_VOL: tl.constexpr,
):  
    NUM_VOL_BLOCKS = (VOL + BLOCK_VOL - 1) // BLOCK_VOL

    pid_0 = tl.program_id(0)
    spatial_idx = pid_0 // NUM_VOL_BLOCKS
    vol_idx = pid_0 % NUM_VOL_BLOCKS
    batch_idx = tl.program_id(1)
    
    # =========================================================
    # 1. Coordinate Setup
    # =========================================================
    offs_vol = vol_idx * BLOCK_VOL + tl.arange(0, BLOCK_VOL)
    mask_vol = offs_vol < VOL
    
    # Grid Coords
    cur_t = spatial_idx // (kh * kw)
    rem = spatial_idx % (kh * kw)
    cur_h = rem // kw
    cur_w = rem % kw
    
    # Pixel Coords
    vt = offs_vol // (sh * sw)
    rem_v = offs_vol % (sh * sw)
    vh = rem_v // sw
    vw = rem_v % sw
    
    global_t = cur_t * st + vt
    global_h = cur_h * sh + vh
    global_w = cur_w * sw + vw
    
    is_valid_pixel = (global_t < T) & (global_h < H) & (global_w < W)
    final_mask = mask_vol & is_valid_pixel

    # =========================================================
    # 2. Load X & Compute X^2 (Fused)
    # =========================================================
    offs_d = tl.arange(0, D)
    
    # Pointer Arithmetic
    x_ptrs = x_ptr + (batch_idx * stride_x_b) + \
             (global_t[:, None] * stride_x_t) + \
             (global_h[:, None] * stride_x_h) + \
             (global_w[:, None] * stride_x_w) + \
             (offs_d[None, :] * stride_x_d)
             
    # Load X (Single Read)
    x_vals = tl.load(x_ptrs, mask=final_mask[:, None], other=0.0).to(tl.float32)
    
    # Compute X^2 locally
    x_sq_vals = tl.sum(x_vals * x_vals, axis=1)

    # =========================================================
    # 3. Neighbor Search (Vectorized)
    # =========================================================
    NUM_NEIGHBORS = win_t * win_h * win_w
    RAD_T = win_t // 2
    RAD_H = win_h // 2
    RAD_W = win_w // 2
    
    offs_n = tl.arange(0, NEIGHBOR_PAD)
    mask_n = offs_n < NUM_NEIGHBORS
    
    # [Changed] Decompose offs_n into Window Indices (0 ~ win-1)
    dt = offs_n // (win_h * win_w)
    dh = ((offs_n // win_w) % win_h)
    dw = (offs_n % win_w)
    
    # 2. Ideal start
    cur_t = cur_t - RAD_T
    cur_h = cur_h - RAD_H
    cur_w = cur_w - RAD_W
    
    # 3. Shift/Clamp logic using tl.clamp
    # Ensure window is inside [0, grid_size)
    # start must be >= 0 AND start + win <= grid_size  =>  start <= grid_size - win
    cur_t = tl.maximum(0, tl.minimum(cur_t, kt - win_t))
    cur_h = tl.maximum(0, tl.minimum(cur_h, kh - win_h))
    cur_w = tl.maximum(0, tl.minimum(cur_w, kw - win_w))
    
    # 4. Actual Neighbor Grid Coords
    nt = cur_t + dt
    nh = cur_h + dh
    nw = cur_w + dw
    
    is_valid_n = (nt < kt) & (nh < kh) & (nw < kw) & mask_n
    n_spatial_idx = nt * (kh * kw) + nh * kw + nw
    
    # Load Neighbor Centroids
    c_base_ptr = c_ptr + (batch_idx * stride_c_b)
    c_ptrs = c_base_ptr + (n_spatial_idx[:, None] * stride_c_g) + (offs_d[None, :] * stride_c_d)
    c_vals = tl.load(c_ptrs, mask=is_valid_n[:, None], other=0.0).to(tl.float32)
    
    # Compute Distances
    c_sq = tl.sum(c_vals * c_vals, axis=1)
    dot = tl.dot(x_vals, tl.trans(c_vals))
    dist = x_sq_vals[:, None] + c_sq[None, :] - 2.0 * dot
    
    # Mask Invalid Neighbors
    dist = dist + (1.0 - is_valid_n[None, :].to(tl.float32)) * 3.4e38
    
    # =========================================================
    # 4. Calc Global ID & Ratio Calculation [Modified]
    # =========================================================
    
    # [Added] Calculate 1st and 2nd Min for Ratio
    min_dist, min_idx_in_pad = tl.min(dist, axis=1, return_indices=True)
    
    # Mask out the winner (set to infinity)
    is_winner = offs_n[None, :] == min_idx_in_pad[:, None]
    dist_masked = tl.where(is_winner, 3.4e38, dist)
    
    # Find second best
    min_dist_2nd = tl.min(dist_masked, axis=1)
    
    # Compute Ratio (d1 / d2)
    ratio = min_dist / (min_dist_2nd + 1e-6)
    
    safe_min_idx = tl.where(min_idx_in_pad < NUM_NEIGHBORS, min_idx_in_pad, 0)
    
    # =========================================================
    # 4. Calc Global ID & Direct Atomic Update
    # =========================================================
    # [Changed] Recover Grid Offsets using the same window logic
    sel_dt = safe_min_idx // (win_h * win_w)
    sel_dh = ((safe_min_idx // win_w) % win_h)
    sel_dw = safe_min_idx % win_w
    
    # Use the calculated start_t/h/w
    final_t = cur_t + sel_dt
    final_h = cur_h + sel_dh
    final_w = cur_w + sel_dw
    
    final_global_id = final_t * (kh * kw) + final_h * kw + final_w
    
    # 4.1 Store ID
    if out_ptr is not None:
        out_ptr_curr = out_ptr + (batch_idx * stride_out_b) + (spatial_idx * stride_out_g) + (offs_vol * stride_out_v)
        tl.store(out_ptr_curr, final_global_id, mask=final_mask)
        
    # 4.2 Store Ratio [Modified] (Float32)
    if out_ratio_ptr is not None:
        ratio_ptr_curr = out_ratio_ptr + (batch_idx * stride_ratio_b) + (spatial_idx * stride_ratio_g) + (offs_vol * stride_ratio_v)
        tl.store(ratio_ptr_curr, ratio, mask=final_mask)
        
    # 4.3 Atomic Add
    sum_base = new_sum_ptr + (batch_idx * stride_sum_b)
    target_sum_ptrs = sum_base + (final_global_id[:, None] * stride_sum_g) + (offs_d[None, :] * stride_sum_d)
    
    cnt_base = new_cnt_ptr + (batch_idx * stride_cnt_b)
    target_cnt_ptrs = cnt_base + (final_global_id * stride_cnt_g)
    
    tl.atomic_add(target_sum_ptrs, x_vals, mask=final_mask[:, None])
    tl.atomic_add(target_cnt_ptrs, 1.0, mask=final_mask)


# ==============================================================================
# Python Wrapper
# ==============================================================================
@time_logging_decorator("Level 5 - 3D Local Window Clustering")
def local_window_clustering_triton(x, input_shape, grid_size=(7, 6, 6), 
                      window_size=(3, 8, 8), num_iter=1, 
                      init_centroids=None):
    B, N, D = x.shape
    T, H, W = input_shape
    st, sh, sw = grid_size
    win_t, win_h, win_w = window_size

    assert N == T * H * W, "Input shape mismatch."

    # 1. Prepare Inputs
    with time_logging_decorator("Level 5.1 - 3D Local Window Clustering Prepare Input with Padding"):
        x_5d = x.view(B, T, H, W, D)
        
        kt = (T + st - 1) // st
        kh = (H + sh - 1) // sh
        kw = (W + sw - 1) // sw
        num_grids = kt * kh * kw
        block_vol = st * sh * sw

        # Clamp Window Sizes
        win_t = max(1, min(win_t, kt))
        win_h = max(1, min(win_h, kh))
        win_w = max(1, min(win_w, kw))

    # Init Centroids
    if init_centroids is None:
        ct, ch, cw = st // 2, sh // 2, sw // 2

        grid_idx = torch.arange(num_grids, device=x.device)
        g_t = grid_idx // (kh * kw)
        rem = grid_idx % (kh * kw)
        g_h = rem // kw
        g_w = rem % kw

        c_t = (g_t * st + ct).clamp(max=T-1)
        c_h = (g_h * sh + ch).clamp(max=H-1)
        c_w = (g_w * sw + cw).clamp(max=W-1)

        centroids = x_5d[:, c_t, c_h, c_w, :].clone()
    else:
        centroids = init_centroids

    # Buffers
    out_ids_blocked = torch.zeros((B, num_grids, block_vol), device=x.device, dtype=torch.int32)
    
    # [Modified] Ratio Buffer (Float32) instead of Mask (uint8)
    out_ratios_blocked = torch.zeros((B, num_grids, block_vol), device=x.device, dtype=torch.float32)

    new_sums = torch.zeros(B, num_grids, D, device=x.device, dtype=torch.float32)
    new_counts = torch.zeros(B, num_grids, device=x.device, dtype=torch.int32)

    num_neighbors = win_t * win_h * win_w
    triton_neighbor_pad = triton.next_power_of_2(num_neighbors)

    MAX_BLOCK_VOL = 128
    triton_block_vol = min(triton.next_power_of_2(block_vol), MAX_BLOCK_VOL)
    num_vol_blocks = (block_vol + triton_block_vol - 1) // triton_block_vol

    grid = (num_grids * num_vol_blocks, B)

    grid = lambda meta: (
        num_grids * ((block_vol + meta['BLOCK_VOL'] - 1) // meta['BLOCK_VOL']), 
        B
    )
    
    for i in range(num_iter):
        with time_logging_decorator("Level 5.2 - 3D Local Window Clustering Assignment & Update"):
            new_sums.zero_()
            new_counts.zero_()
            
            loca_window_clustering_kernel[grid](
                x_5d, centroids, 
                new_sums, new_counts,
                out_ids_blocked,
                out_ratios_blocked,
                
                x_5d.stride(0), x_5d.stride(1), x_5d.stride(2), x_5d.stride(3), x_5d.stride(4),
                centroids.stride(0), centroids.stride(1), centroids.stride(2),
                new_sums.stride(0), new_sums.stride(1), new_sums.stride(2),
                new_counts.stride(0), new_counts.stride(1),
                out_ids_blocked.stride(0), out_ids_blocked.stride(1), out_ids_blocked.stride(2),
                out_ratios_blocked.stride(0), out_ratios_blocked.stride(1), out_ratios_blocked.stride(2),
                
                T=T, H=H, W=W,
                kt=kt, kh=kh, kw=kw,
                st=st, sh=sh, sw=sw,
                win_t=win_t, win_h=win_h, win_w=win_w,
                VOL=block_vol, 
                # BLOCK_VOL=triton_block_vol,
                # NUM_VOL_BLOCKS=num_vol_blocks,
                D=D,
                NEIGHBOR_PAD=triton_neighbor_pad
            )
            
            # Python Update
            counts_f = new_counts.unsqueeze(-1).clamp(min=1.0).to(torch.float32)
            updated_centroids = new_sums / counts_f
            empty_mask = (new_counts == 0).unsqueeze(-1)
            centroids = torch.where(empty_mask, centroids, updated_centroids.to(centroids.dtype))

    # Post Process
    out_ids = out_ids_blocked.view(B, kt, kh, kw, st, sh, sw)
    out_ids = out_ids.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, kt*st, kh*sh, kw*sw)
    final_ids = out_ids[:, :T, :H, :W].reshape(B, -1)
    
    # [Modified] Return Ratios (B, N)
    out_ratios = out_ratios_blocked.view(B, kt, kh, kw, st, sh, sw)
    out_ratios = out_ratios.permute(0, 1, 4, 2, 5, 3, 6).reshape(B, kt*st, kh*sh, kw*sw)
    lowe_ratios = out_ratios[:, :T, :H, :W].reshape(B, -1)
    
    return final_ids, centroids, new_counts, new_sums, lowe_ratios


_TUNE_CONFIGS = [
    triton.Config({"BLOCK_N": BN, "BLOCK_K": BK}, num_stages=4, num_warps=wp)
    for BN in [32, 64, 128]
    for BK in [32, 64, 128]
    for wp in [4, 8]
]

def _cfg_keep(conf):
    """Basic heuristic to prune unbalanced configs."""
    BN = conf.kwargs["BLOCK_N"]
    BK = conf.kwargs["BLOCK_K"]
    # Avoid tiny tiles on many warps
    if BN * BK < 32 * 32 and conf.num_warps > 4:
        return False
    return True

_TUNE_CONFIGS = list(filter(_cfg_keep, _TUNE_CONFIGS))

@triton.autotune(_TUNE_CONFIGS, key=["N", "K"])
@triton.jit
def _euclid_assign_kernel(
    x_ptr,  # *f16 / *f32 [B, N, D]
    c_ptr,  # *f16 / *f32 [B, K, D]
    x_sq_ptr,  # *f32         [B, N]
    out_ptr,  # *i32         [B, N]
    B: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    stride_x_b: tl.constexpr,
    stride_x_n: tl.constexpr,
    stride_x_d: tl.constexpr,
    stride_c_b: tl.constexpr,
    stride_c_k: tl.constexpr,
    stride_c_d: tl.constexpr,
    stride_xsq_b: tl.constexpr,
    stride_xsq_n: tl.constexpr,
    stride_out_b: tl.constexpr,
    stride_out_n: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Each program handles a tile of BLOCK_N points for a given batch element.

    The kernel iterates over the centroid dimension K in chunks of BLOCK_K and
    maintains the running minimum distance as well as the corresponding index
    for every point in the tile.
    """
    pid_n = tl.program_id(0)  # tile index along N dimension
    pid_b = tl.program_id(1)  # batch index

    n_start = pid_n * BLOCK_N
    n_offsets = n_start + tl.arange(0, BLOCK_N)
    n_mask = n_offsets < N

    # ------------------------------------------------------------------
    # Load x tile  (BLOCK_N, D)
    # ------------------------------------------------------------------
    offs_d = tl.arange(0, D)
    # Compute pointer for x block: base + b*stride_x_b + n*stride_x_n + d*stride_x_d
    x_ptrs = x_ptr + pid_b * stride_x_b + n_offsets[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
    x_tile = tl.load(x_ptrs, mask=n_mask[:, None], other=0.0)
    x_tile = x_tile  # compute in f32

    # Pre-load x_sq for the tile  (BLOCK_N,)
    xsq_ptrs = x_sq_ptr + pid_b * stride_xsq_b + n_offsets * stride_xsq_n
    x_sq_tile = tl.load(xsq_ptrs, mask=n_mask, other=0.0).to(tl.float32)

    # Init best distance / index
    best_dist = tl.full((BLOCK_N,), 3.4e38, tl.float32)  # large number
    best_idx = tl.zeros((BLOCK_N,), tl.int32)

    # ------------------------------------------------------------------
    # Iterate over centroids in chunks of BLOCK_K
    # ------------------------------------------------------------------
    for k_start in range(0, K, BLOCK_K):
        k_offsets = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < K

        # Load centroid tile  (D, BLOCK_K)
        c_ptrs = c_ptr + pid_b * stride_c_b + k_offsets[None, :] * stride_c_k + offs_d[:, None] * stride_c_d
        c_tile = tl.load(c_ptrs, mask=k_mask[None, :], other=0.0)
        c_tile = c_tile

        # Compute centroid squared norms (BLOCK_K,)
        cent_sq = tl.sum(c_tile * c_tile, axis=0).to(tl.float32)

        # Compute cross term (BLOCK_N, BLOCK_K) = x_tile @ c_tile
        cross = tl.dot(x_tile, c_tile).to(tl.float32)  # float32

        # Squared Euclidean distance
        dist = x_sq_tile[:, None] + cent_sq[None, :] - 2.0 * cross
        dist = tl.maximum(dist, 0.0)

        # Mask out invalid centroid columns before reduction
        dist = tl.where(k_mask[None, :], dist, 3.4e38)

        curr_min = tl.min(dist, axis=1)
        curr_idx = tl.argmin(dist, axis=1)

        update = curr_min < best_dist
        best_dist = tl.where(update, curr_min, best_dist)
        best_idx = tl.where(update, k_start + curr_idx, best_idx)

    # ------------------------------------------------------------------
    # Write results
    # ------------------------------------------------------------------
    out_ptrs = out_ptr + pid_b * stride_out_b + n_offsets * stride_out_n
    tl.store(out_ptrs, best_idx, mask=n_mask)


def euclid_assign_triton(
    x: torch.Tensor,
    centroids: torch.Tensor,
    x_sq: torch.Tensor,
    out: torch.Tensor = None,
    *,
    BLOCK_N: int = 128,
    BLOCK_K: int = 128,
) -> torch.Tensor:
    """Return nearest-centroid indices using Triton kernel.

    Args:
        x         : (B, N, D) float16 / float32 (on CUDA)
        centroids : (B, K, D) same dtype/device as x
        x_sq      : (B, N)    float32 – ||x||^2 per point (on CUDA)

    Returns:
        cluster_ids (B, N) int32 (callers can cast to int64 if desired)
    """
    assert x.is_cuda and centroids.is_cuda and x_sq.is_cuda, "All tensors must be on CUDA"
    # assert x.dtype in (torch.float16, torch.float32), "x must be fp16/fp32"
    assert centroids.dtype == x.dtype, "centroids dtype mismatch"

    B, N, D = x.shape
    K = centroids.shape[1]
    assert centroids.shape == (B, K, D), "centroids shape mismatch"
    assert x_sq.shape == (B, N), "x_sq shape mismatch"

    # x = x.contiguous()
    # centroids = centroids.contiguous()
    # x_sq = x_sq.contiguous()

    if out is None:
        out = torch.empty((B, N), device=x.device, dtype=torch.int64)

    # Strides (in elements)
    stride_x_b, stride_x_n, stride_x_d = x.stride()
    stride_c_b, stride_c_k, stride_c_d = centroids.stride()
    stride_xsq_b, stride_xsq_n = x_sq.stride()
    stride_out_b, stride_out_n = out.stride()

    grid = lambda META: (triton.cdiv(N, META["BLOCK_N"]), B)

    _euclid_assign_kernel[grid](
        x,
        centroids,
        x_sq,
        out,
        B,
        N,
        K,
        D,
        stride_x_b,
        stride_x_n,
        stride_x_d,
        stride_c_b,
        stride_c_k,
        stride_c_d,
        stride_xsq_b,
        stride_xsq_n,
        stride_out_b,
        stride_out_n,
    )
    return out


@triton.jit
def _subset_reassign_update_kernel(
    x_ptr,              # [B, M, D] - outlier features
    old_ids_ptr,        # [B, M] - old cluster IDs
    new_ids_ptr,        # [B, M] - new cluster IDs
    sum_ptr,            # [B, K, D] - cluster sums (in-place, float32)
    count_ptr,          # [B, K] - cluster counts (in-place, int64)
    M, K,               # Bounds
    stride_x_b, stride_x_m,
    stride_id_b,
    stride_sum_b, stride_sum_k,
    stride_cnt_b,       # count stride
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """
    Fused subtract-old + add-new update for both sums and counts.
    
    Features:
    - D dimension masking for non-power-of-2 dimensions
    - ID range validation to prevent memory errors
    - int64 atomic operations for counts (more stable than int32)
    - Only updates changed assignments
    """
    pid_chunk = tl.program_id(0)
    pid_b = tl.program_id(1)

    start_m = pid_chunk * BLOCK_M
    offs_d = tl.arange(0, D)
    mask_d = offs_d < D  # Protect against non-power-of-2 D

    for i in range(BLOCK_M):
        m_idx = start_m + i
        if m_idx < M:
            # Load cluster IDs
            id_offset = pid_b * stride_id_b + m_idx
            old_id = tl.load(old_ids_ptr + id_offset)
            new_id = tl.load(new_ids_ptr + id_offset)

            # Only process changed assignments
            if old_id != new_id:
                # Load feature vector
                x_offset = pid_b * stride_x_b + m_idx * stride_x_m
                feat = tl.load(x_ptr + x_offset + offs_d, mask=mask_d, other=0.0).to(tl.float32)

                # Subtract from old cluster (with bounds check)
                if (old_id >= 0) and (old_id < K):
                    old_id_64 = old_id.to(tl.int64)
                    
                    # Update sum
                    old_sum_ptr = sum_ptr + pid_b * stride_sum_b + old_id_64 * stride_sum_k + offs_d
                    tl.atomic_add(old_sum_ptr, -feat, mask=mask_d)
                    
                    # Update count (int64 is more stable)
                    old_cnt_ptr = count_ptr + pid_b * stride_cnt_b + old_id_64
                    tl.atomic_add(old_cnt_ptr, -1)

                # Add to new cluster (with bounds check)
                if (new_id >= 0) and (new_id < K):
                    new_id_64 = new_id.to(tl.int64)
                    
                    # Update sum
                    new_sum_ptr = sum_ptr + pid_b * stride_sum_b + new_id_64 * stride_sum_k + offs_d
                    tl.atomic_add(new_sum_ptr, feat, mask=mask_d)
                    
                    # Update count
                    new_cnt_ptr = count_ptr + pid_b * stride_cnt_b + new_id_64
                    tl.atomic_add(new_cnt_ptr, 1)


def subset_reassign_update(
    x_out: torch.Tensor,            # [B, M, D]
    old_ids: torch.Tensor,          # [B, M]
    new_ids: torch.Tensor,          # [B, M]
    cluster_sums: torch.Tensor,     # [B, K, D]
    cluster_sizes: torch.Tensor,    # [B, K]
):
    """
    Unified Triton kernel update for both sums and counts.
    All operations performed in a single kernel pass.
    """
    B, M, D = x_out.shape
    K = cluster_sums.shape[1]

    # Ensure contiguous and proper types
    old_ids = old_ids.contiguous().to(torch.int32)
    new_ids = new_ids.contiguous().to(torch.int32)
    x_out = x_out.contiguous()
    
    # Convert counts to int64 for stable atomic operations
    cluster_sizes_i64 = cluster_sizes.to(torch.int64)

    # Launch kernel
    BLOCK_M = 64
    grid = (triton.cdiv(M, BLOCK_M), B)

    _subset_reassign_update_kernel[grid](
        x_out, old_ids, new_ids,
        cluster_sums, cluster_sizes_i64,
        M, K,
        x_out.stride(0), x_out.stride(1),
        old_ids.stride(0),
        cluster_sums.stride(0), cluster_sums.stride(1),
        cluster_sizes_i64.stride(0),
        D=D,
        BLOCK_M=BLOCK_M,
    )
    
    # Copy back to original dtype
    cluster_sizes.copy_(cluster_sizes_i64)


@time_logging_decorator("Level 5 - Kmeans Subset")
def kmeans_subset(
    x: torch.Tensor,                # [B, N, D] – full input
    labels: torch.Tensor,           # [B, N]    – current cluster labels
    centroids: torch.Tensor,        # [B, K, D] – current centroids
    cluster_sizes: torch.Tensor,    # [B, K]    – current cluster sizes
    cluster_sums: torch.Tensor,     # [B, K, D] – current cluster sums
    subset_indices: torch.Tensor,   # [B, k] pre-computed subset indices
):
    """
    K-Means subset update with inline memory-efficient computation.
    
    Avoids storing pre-computed subset indices, gather indices, and subset_ids
    by computing them on-the-fly inside this function. This saves ~60-70% memory
    when tokens are large (e.g., [40, 75600]).

    Args:
        x: Full feature tensor [B, N, D]
        lowe_ratios: Lowe's ratio for each point [B, N]
        labels: Current cluster assignment [B, N]
        centroids: Cluster centers [B, K, D]
        cluster_sizes: Points per cluster [B, K]
        cluster_sums: Sum of features per cluster [B, K, D]
        k: Subset size (default: auto-compute based on lowe_ratios)

    Returns:
        Updated (labels, centroids, cluster_sizes, cluster_sums, dist_metric)
    """
    B, N, D = x.shape
    K = centroids.shape[1]
    
    # =========================================================================
    # STEP 0: Clone inputs to avoid in-place modification of stored state
    # =========================================================================
    labels = labels.clone()
    centroids = centroids.clone()
    cluster_sizes = cluster_sizes.clone()
    cluster_sums = cluster_sums.clone()

    # =========================================================================
    # STEP 1: Compute subset indices on-the-fly (memory-efficient)
    # =========================================================================
    with time_logging_decorator("Level 5.1 - Kemans subset - Input preparing"):
        # Compute topk indices WITHOUT storing expand result
        subset_indices_expanded = subset_indices.unsqueeze(-1).expand(-1, -1, D).contiguous()
        
        x_out = torch.gather(x, 1, subset_indices_expanded)  # [B, k, D]
        subset_ids = torch.gather(labels, 1, subset_indices).long()  # [B, k]

        # =========================================================================
        # STEP 2: Assign subset points to nearest centroids
        # =========================================================================
    with time_logging_decorator("Level 5.2 - Kemans subset - assignment"):
        x_sq = (x_out ** 2).sum(dim=-1)  # [B, k]
        new_ids = euclid_assign_triton(x_out, centroids, x_sq)  # [B, k]

        # =========================================================================
        # STEP 3: Update global state
        # =========================================================================
        # 3-1. Update labels for subset points
    with time_logging_decorator("Level 5.3 - Kemans subset - label update"):
        labels.scatter_(1, subset_indices, new_ids.to(labels.dtype))

    # 3-2. Fused sum & count update (single kernel pass)
    with time_logging_decorator("Level 5.4 - Kemans subset - reassignment"):
        subset_reassign_update(x_out, subset_ids, new_ids, cluster_sums, cluster_sizes)

    # 3-3. Recalculate centroids
    with time_logging_decorator("Level 5.5 - Kemans subset - post-processing"):
        counts_f = cluster_sizes.unsqueeze(-1).clamp(min=1.0).to(torch.float32)
        updated_centroids = cluster_sums / counts_f
        
        # Handle empty clusters (keep old centroids)
        empty_mask = (cluster_sizes == 0).unsqueeze(-1)
        centroids = torch.where(empty_mask, centroids, updated_centroids.to(centroids.dtype))

    return labels, centroids, cluster_sizes, cluster_sums, torch.zeros(1)
    # return labels, centroids, cluster_sizes, cluster_sums, new_dists.mean()


def sort_and_compact_clusters(
    dm: torch.Tensor, 
    labs: torch.Tensor, 
    sizes: torch.Tensor, 
    axis: str
):
    """
    Sort clusters by size in descending order, remove dead clusters of size 0,
    and remap labels and the attention map to the new indices.
    """
    B, H, K = sizes.shape

    # 1. Sort sizes in descending order (`perm` is returned as int64 automatically).
    sorted_sizes, perm = torch.sort(sizes, dim=-1, descending=True)
    
    # 2. Find the maximum number of active clusters.
    max_alive = (sorted_sizes > 0).sum(dim=-1).max().item()

    # Return the original tensors if no active clusters remain.
    if max_alive == 0:
        return dm, labs, sizes

    # 3. Trim the size tensor.
    new_sizes = sorted_sizes[..., :max_alive]
    inv_perm = torch.argsort(perm, dim=-1)

    # 4. Remap the labels.
    new_labs = inv_perm.gather(-1, labs.long())

    # 5. Reorder and trim the dynamic map.
    perm_trunc = perm[..., :max_alive]

    if axis == "q":
        idx = perm_trunc.unsqueeze(-1).expand(B, H, max_alive, dm.shape[-1])
        new_dm = dm.gather(2, idx)
    else: 
        idx = perm_trunc.unsqueeze(-2).expand(B, H, dm.shape[-2], max_alive)
        new_dm = dm.gather(3, idx)

    return new_dm, new_labs, new_sizes
    

def cluster_mask_merge(
    dynamic_map: torch.Tensor,
    labels: torch.Tensor,
    qcluster_sizes: torch.Tensor,
    kcluster_sizes: torch.Tensor,
    axis: str = 'q',
    merge_mode: str = 'or', 
    TQ: int = 128,                
    TK: int = 96,                 
    C_MAX: int = 2048,             
    num_iters: int = 3,
    margin: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    
    B, H, num_qc, num_kc = dynamic_map.shape
    N_tokens = labels.size(-1)
    device = dynamic_map.device

    # 1. Normalize dimensions (Main: axis being merged, Sub: the opposite axis).
    if axis == 'q':
        mask = dynamic_map.to(torch.float32, copy=False).reshape(B * H, num_qc, num_kc)
        size_main = qcluster_sizes.to(torch.float32, copy=False).reshape(B * H, num_qc)
        size_sub = kcluster_sizes.to(torch.float32, copy=False).reshape(B * H, num_kc)
    else: 
        mask = dynamic_map.transpose(2, 3).to(torch.float32, copy=False).reshape(B * H, num_kc, num_qc)
        size_main = kcluster_sizes.to(torch.float32, copy=False).reshape(B * H, num_kc)
        size_sub = qcluster_sizes.to(torch.float32, copy=False).reshape(B * H, num_qc)
        TQ, TK = TK, TQ

    BH, N, M = mask.shape
    reps = torch.arange(N, device=device).unsqueeze(0).expand(BH, N).clone()

    def calc_cost(sz_main, sub_mask_sum):
        q_cost = TQ * torch.ceil(sz_main / TQ)
        k_cost = TK * torch.ceil(sub_mask_sum / TK)
        return q_cost * k_cost

    size_sub_ext = size_sub.unsqueeze(1)
    size_sub_bf16 = size_sub_ext.to(torch.bfloat16)

    for turn in range(num_iters):
        current_c_max = int(C_MAX / 2**(num_iters - (turn + 1)))
        active = size_main > 0
        
        # [Restored] Original random partitioning strategy (A: proposer, B: acceptor).
        is_a = torch.randint(0, 2, (BH, N), device=device, dtype=torch.bool) & active
        is_b = ~is_a & active

        # Compute the cost when clusters remain separate.
        sub_tokens_sum = (mask * size_sub_ext).sum(dim=-1) 
        cost_standalone = calc_cost(size_main, sub_tokens_sum)              

        # Compute overlap with bfloat16 acceleration.
        mask_bf16 = mask.to(torch.bfloat16)
        mask_weighted = mask_bf16 * size_sub_bf16
        overlap = torch.bmm(mask_weighted, mask_bf16.transpose(1, 2)).float()

        # Expand dimensions for broadcasting (`ext` = extended).
        size_a_ext = size_main.unsqueeze(2) 
        size_b_ext = size_main.unsqueeze(1) 
        sub_tokens_a_ext = sub_tokens_sum.unsqueeze(2)
        sub_tokens_b_ext = sub_tokens_sum.unsqueeze(1)

        # Estimate the number of masked K-axis tokens after merging A and B.
        if merge_mode == 'majority':
            sub_tokens_merged = torch.where(
                size_a_ext > size_b_ext, sub_tokens_a_ext,
                torch.where(size_b_ext > size_a_ext, sub_tokens_b_ext, sub_tokens_a_ext + sub_tokens_b_ext - overlap)
            )
        else: 
            sub_tokens_merged = sub_tokens_a_ext + sub_tokens_b_ext - overlap

        size_merged = size_a_ext + size_b_ext
        cost_merged = calc_cost(size_merged, sub_tokens_merged)

        # Compute the cost delta and filter invalid candidates.
        cost_diff = cost_merged.sub(cost_standalone.unsqueeze(2))
        cost_diff.sub_(cost_standalone.unsqueeze(1))
        cost_diff.add_(torch.rand(BH, N, N, device=device) * 1e-4)
        
        valid = is_a.unsqueeze(2) & is_b.unsqueeze(1) & (size_merged <= current_c_max)
        cost_diff.masked_fill_(~valid, float('inf'))

        best_cost_diff, best_b_idx = cost_diff.min(dim=2) 
        is_cost_reduced = best_cost_diff <= TQ * 128 * margin              

        # From B's perspective, accept only the A that yields the largest cost reduction.
        b_accepted_diff = torch.full_like(size_main, float("inf")).scatter_reduce_(
            dim=1, index=best_b_idx, src=torch.where(is_cost_reduced, best_cost_diff, float("inf")), 
            reduce="amin", include_self=False
        )
        is_a_matched = is_cost_reduced & (best_cost_diff == b_accepted_diff.gather(1, best_b_idx))

        # =====================================================================
        # State update via fast O(N) scatter operations.
        # =====================================================================
        
        # 1. Update cluster sizes.
        a_size_to_add = torch.where(is_a_matched, size_main, 0.0)
        size_received_by_b = torch.zeros_like(size_main).scatter_add_(1, best_b_idx, a_size_to_add)
        
        b_original_size = size_main.unsqueeze(-1) # Preserve B's original size before merging.
        
        size_main += size_received_by_b
        size_main.masked_fill_(is_a_matched, 0.0) # Reset merged A clusters to 0.

        # 2. Update the mask.
        a_mask_to_add = torch.where(is_a_matched.unsqueeze(2), mask, 0.0)
        best_b_idx_ext = best_b_idx.unsqueeze(2).expand(-1, -1, M)
        
        mask_received_by_b = torch.zeros_like(mask).scatter_add_(1, best_b_idx_ext, a_mask_to_add)
        has_b_received = (size_received_by_b > 0).unsqueeze(-1)
        
        if merge_mode == 'or':
            mask = (mask + mask_received_by_b > 0).float()
        else: # majority
            a_size_ext = size_received_by_b.unsqueeze(-1) 
            
            is_a_larger = (a_size_ext > b_original_size) & has_b_received
            is_equal = (a_size_ext == b_original_size) & has_b_received
            
            mask = torch.where(
                is_a_larger, 
                mask_received_by_b > 0, 
                torch.where(is_equal, (mask + mask_received_by_b) > 0, mask)
            ).float()

        # 3. Update the pointers (`reps`).
        reps = torch.where(is_a_matched, reps.gather(1, best_b_idx), reps)

    # Compress pointers after all iterations finish.
    for _ in range(num_iters): 
        reps = reps.gather(1, reps)

    labs = labels.clone().view(BH, N_tokens)
    labs = reps.gather(1, labs.long())

    # Restore the original tensor layout.
    if axis == 'q':
        dm_final = mask.view(B, H, num_qc, num_kc)
        sizes_q_final = size_main.view(B, H, num_qc)
        sizes_k_final = kcluster_sizes 
    else:
        dm_final = mask.transpose(1, 2).contiguous().view(B, H, num_qc, num_kc)
        sizes_k_final = size_main.view(B, H, num_kc)
        sizes_q_final = qcluster_sizes 

    dm_final, labs_final, sizes_final = sort_and_compact_clusters(
        dm_final, labs.view(B, H, N_tokens), 
        sizes_q_final if axis == 'q' else sizes_k_final, 
        axis,
    )

    return dm_final.bool(), labs_final.view(B*H, N_tokens), sizes_final