import os

from ...logger import logger
from .attention import (
    HunyuanVideoAttn_HVA_Processor2_0,
    HunyuanVideoAttnProcessor2_0_FlashAttention,
)
from .custom_models import replace_sparse_forward


def replace_hyvideo_flashattention(pipe):
    """
    Replace the FSDP + masked attention with flash attention + varlen. Crucial for inference efficiency.
    """
    for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
        self_attn = m.attn
        self_attn.processor = HunyuanVideoAttnProcessor2_0_FlashAttention(layer_idx=layer_idx)
        # print(f"Replaced FlashAttention implementation in double stream transformer block {layer_idx}")

    for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
        self_attn = m.attn
        self_attn.processor = HunyuanVideoAttnProcessor2_0_FlashAttention(
            layer_idx=layer_idx + len(pipe.transformer.transformer_blocks)
        )
        # print(f"Replaced FlashAttention implementation in single stream transformer block {layer_idx}")


def replace_hyvideo_attention(
    pipe,
    height,
    width,
    num_frames,
    prompt_length,
    first_layers_fp,
    first_times_fp,
    last_times_fp=-1,
    pattern="HVA",
    top_p=None,
    min_kc_ratio=0,
    logging_file=None,
    clustering_iter_init=0,
    clustering_iter_step=0,
    zero_step_clustering_init=False,
    q_grid_size=(11, 5, 5),
    k_grid_size=(11, 3, 3),
    q_window_size=(3, 8, 8),
    k_window_size=(3, 8, 8),
    num_subsets=18432,
    full_clustering_interval=1,
    q_cta_size=128,
    k_cta_size=96,
    merge_margin=0,
    merge_max_cluster_size=3072,
):

    context_length, num_frame = 256, 1 + num_frames // 4  # TODO: Make it more formal
    frame_size = height * width // 256  # TODO: Make it more formal

    if pattern == "HVA":
        logger.info(
            f"Configuring HyVideo sparse attention with P: {top_p}, min_kc_ratio: {min_kc_ratio}"
        )

        if logging_file is not None:
            os.makedirs(os.path.dirname(logging_file), exist_ok=True)
            with open(logging_file, "w") as f:
                f.write("")

        AttnModule = HunyuanVideoAttn_HVA_Processor2_0

        AttnModule.first_layers_fp = first_layers_fp
        AttnModule.first_times_fp = first_times_fp
        AttnModule.last_times_fp = last_times_fp
        AttnModule.logging_file = logging_file

        # These might be needed by the processor if it has to adapt to sequence dimensions
        AttnModule.prompt_length = prompt_length
        AttnModule.context_length = context_length
        AttnModule.num_frame = num_frame
        AttnModule.frame_size = frame_size
        AttnModule.H = int(height // 16)
        AttnModule.W = int(width // 16)

        AttnModule.top_p = top_p
        AttnModule.min_kc_ratio = min_kc_ratio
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

        replace_sparse_forward()

        for layer_idx, m in enumerate(pipe.transformer.transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx)
            # print(f"Replaced Semantic Aware Permutation block for Double Stream Transformer at layer {layer_idx}")

        for layer_idx, m in enumerate(pipe.transformer.single_transformer_blocks):
            self_attn = m.attn
            self_attn.processor = AttnModule(layer_idx=layer_idx + len(pipe.transformer.transformer_blocks))
    
    else:  # dense or other patterns
        raise ValueError(f"Pattern '{pattern}' not supported")
    
    print(f"Attention processors replaced with {pattern} pattern.")