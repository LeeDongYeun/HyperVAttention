import os

from ...logger import logger
from .attention import (
    WanAttn_HVA_Processor,
)
from .custom_models import replace_sparse_forward


def replace_wan_attention(
    pipe,
    height,
    width,
    num_frames,
    first_layers_fp,
    first_times_fp,
    last_times_fp,
    pattern="HVA",
    top_p=None,
    min_kc_ratio=0,
    logging_file=None,
    clustering_iter_init=0,
    clustering_iter_step=0,
    zero_step_clustering_init=False,
    q_grid_size=(7, 6, 6),
    k_grid_size=(6, 4, 4),
    q_window_size=(3, 8, 8),
    k_window_size=(3, 8, 8),
    num_subsets=12288,
    full_clustering_interval=1,
    q_cta_size=128,
    k_cta_size=96,
    merge_margin=0,
    merge_max_cluster_size=2048,
):

    context_length = 0
    num_frame_patches = 1 + num_frames // (pipe.vae_scale_factor_temporal * pipe.transformer.config.patch_size[0])
    mod_value = pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1]
    frame_patches_one_frame = int(height // mod_value) * int(width // mod_value)

    replace_sparse_forward()

    num_layers = len(pipe.transformer.blocks)

    if pattern == "HVA":
        logger.info(
            f"Configuring WAN sparse attention with top_p: {top_p}, min_kc_ratio: {min_kc_ratio}"
        )

        if logging_file is not None:
            os.makedirs(os.path.dirname(logging_file), exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = WanAttn_HVA_Processor

        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.last_times_fp = last_times_fp
        AttnModule.logging_file = logging_file

        # These might be needed by the processor if it has to adapt to sequence dimensions
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame_patches
        AttnModule.frame_size = frame_patches_one_frame
        AttnModule.H = int(height // mod_value)
        AttnModule.W = int(width // mod_value)

        AttnModule.top_p = top_p
        AttnModule.min_kc_ratio = min_kc_ratio
        AttnModule.num_layers = num_layers
        AttnModule.clustering_iter_init = clustering_iter_init
        AttnModule.clustering_iter_step = clustering_iter_step
        AttnModule.zero_step_clustering_init = zero_step_clustering_init

        AttnModule.q_grid_size = q_grid_size
        AttnModule.k_grid_size = k_grid_size
        AttnModule.q_window_size = q_window_size
        AttnModule.k_window_size = k_window_size
        AttnModule.pattern = pattern
        AttnModule.num_subsets = num_subsets
        AttnModule.full_clustering_interval = full_clustering_interval
        AttnModule.q_cta_size = q_cta_size
        AttnModule.k_cta_size = k_cta_size
        AttnModule.merge_margin = merge_margin
        AttnModule.merge_max_cluster_size = merge_max_cluster_size

        t2_blocks = pipe.transformer_2.blocks if hasattr(pipe, "transformer_2") and pipe.transformer_2 else [None] * len(pipe.transformer.blocks)
        for i, (block1, block2) in enumerate(zip(pipe.transformer.blocks, t2_blocks)):
            current_processor = AttnModule(layer_idx=i)

            if hasattr(block1.attn1, "set_processor"):
                block1.attn1.set_processor(current_processor)

            if block2 is not None and hasattr(block2.attn1, "set_processor"):
                block2.attn1.set_processor(current_processor)
    else:  # dense or other patterns
        raise ValueError(f"Pattern '{pattern}' not supported")

    print(f"Attention processors replaced with {pattern} pattern.")
