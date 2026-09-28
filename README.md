# HyperVAttention: Efficient Sparse Attention with Spatio-Temporal Clustering for Video Diffusion</sub>

<!-- [![arXiv](https://img.shields.io/badge/arXiv-2507.12933-b31b1b)](https://arxiv.org/abs/2507.12933) -->
<!-- [![GitHub Stars](https://img.shields.io/github/stars/ModelTC/TFMQ-DM.svg?style=social&label=Star&maxAge=60)](https://github.com/ModelTC/TFMQ-DM) -->

![Teaser image](./assets/Teaser.png)

**HyperVAttention: Efficient Sparse Attention with Spatio-Temporal Clustering for Video Diffusion**<br>
[Dongyeun Lee](https://leedongyeun.github.io/), [Amir Zandieh](https://scholar.google.com/citations?user=S9Ss8M8AAAAJ&hl=en), [Vahab Mirrokni](https://people.csail.mit.edu/mirrokni/Welcome.html), [Junmo Kim](http://siit.kaist.ac.kr/)&dagger;, [Insu Han](https://insuhan.github.io/)&dagger;<br>
https://arxiv.org/abs/2507.12933

>**Abstract**: 
Video Diffusion Transformers (VDiTs) have demonstrated significant capabilities in high-fidelity video generation. However, their ability to produce long-duration videos is fundamentally constrained by the quadratic complexity of the self-attention mechanism. Recent clustering-based sparse attention methods improve the quality-speed trade-off by grouping semantically similar tokens, but their practical efficiency remains limited by two bottlenecks: substantial clustering overhead and low CTA utilization caused by irregular cluster-induced blocks. We propose HyperVAttention (HVA), a training-free sparse attention framework that addresses both bottlenecks jointly. To reduce clustering overhead, we introduce 3D local-window clustering, which exploits the spatio-temporal locality of video tokens to restrict centroid search to fixed local neighborhoods, and implement it with a custom Triton kernel for efficient execution. We further propose a hybrid clustering strategy that performs full clustering only at anchor steps and updates only subset tokens at intermediate steps, leveraging the temporal stability of cluster assignments across denoising steps. To improve CTA utilization, we present hardware-aware cluster merging that minimizes CTA-aligned execution cost through parallel agglomerative merging, improving block density and approximation fidelity by utilizing idle tile capacity. Together, these components reduce clustering overhead, avoid redundant updates, and better align sparse attention with the fixed tile structure of modern GPU kernels. Experiments on Text-to-Video generation show that HVA establishes a new Pareto frontier for training-free sparse attention in video diffusion, reducing end-to-end latency by up to $2.13\times$ while improving fidelity over existing training-free sparse attention baselines.

## Requirements
Use the following commands to clone the repository and enter the project directory.
```bash
git clone https://github.com/LeeDongYeun/HyperVAttention.git --recursive
cd HyperVAttention
```

Use the following setup steps to install dependencies and build the required kernels. We used PyTorch 2.9.0 with CUDA 13.0.
```bash
# 1. Install system dependencies required for video processing and kernel builds
apt-get update && apt-get install ffmpeg libsm6 libxext6 g++-11 -y

# 2. Create and activate conda environment
conda create -n HyperVAttention python==3.12.9 
conda activate HyperVAttention

# 3. Install uv
pip install uv
uv pip install -e .

# 4. Install flash-attention (used in hyvideo)
pip install flash-attn --no-build-isolation

# 5. Install customized kernels.
cd hva/kernels
bash setup.sh
cd 3rdparty/flashinfer
cp ../../../../assets/patches/modifications.patch ./
git apply modifications.patch
pip install --no-build-isolation --verbose --editable .
```

## Inference
Run the following scripts to generate videos with the supported inference pipelines.

### Wan 2.2

Wan 2.2 supports both text-to-video and image-to-video generation with HyperVAttention.

```bash
# Text-to-Video
bash scripts/wan/wan_t2v_720p_hva.sh

# Image-to-Video
bash scripts/wan/wan_i2v_720p_hva.sh
```

### HunyuanVideo
HunyuanVideo currently provides a text-to-video inference script with HyperVAttention enabled.

```bash
# Text-to-Video
bash scripts/hyvideo/hyvideo_t2v_720p_hva.sh
```

### System-Aware CTA Size Selection

For Cluster Merging, we set the CTA size to follow the underlying attention kernel configuration of the target system. 

For Hopper GPUs, we used `q_cta_size = 128` and `k_cta_size = 96`, matching the CTA settings of the FlashInfer SM90 prefill kernel used in the actual attention computation. The corresponding kernel configuration is:

```cpp
...
else if constexpr (HEAD_DIM_VO == 128) {
  BatchPrefillWithPagedKVCacheKernelTraitsDispatched<
      AttentionKernelTraits</*USE_TMA_LOAD_KV=*/false, HEAD_DIM_QK, HEAD_DIM_VO,
                            /*CTA_Q_=*/128,
                            /*CTA_KV_=*/96,
                            /*NUM_STAGES_=*/2, typename Params::DTypeQ,
                            typename Params::DTypeKV, typename Params::DTypeO,
                            typename Params::IdType, AttentionVariant>,
      LEFT_SLIDING_WINDOW, CAUSAL, SAME_SCHEDULE_FOR_ALL_HEADS, Params, MULTIITEMSCORING>(
      params, stream);

...
```

See [`prefill_sm90.cuh`](https://github.com/flashinfer-ai/flashinfer/blob/6f1624cf9be1506d3b3878f0bb52770ed336101e/include/flashinfer/attention/hopper/prefill_sm90.cuh#L568).

For non-Hopper GPUs, FlashInfer uses a different prefill dispatch path. `q_cta_size` is chosen by [`FA2DetermineCtaTileQ`](https://github.com/flashinfer-ai/flashinfer/blob/6f1624cf9be1506d3b3878f0bb52770ed336101e/include/flashinfer/attention/prefill.cuh#L2551), and `k_cta_size` is then derived from the selected tile through the warp layout:

```cpp
...
constexpr uint32_t NUM_WARPS_Q = get_num_warps_q(CTA_TILE_Q);
constexpr uint32_t NUM_WARPS_KV = get_num_warps_kv(CTA_TILE_Q);
static constexpr uint32_t CTA_TILE_KV = NUM_MMA_KV * NUM_WARPS_KV * 16;
...
```

In `FA2DetermineCtaTileQ` and `utils.cuh`, `q_cta_size` becomes `128` for `head_dim = 128`; `NUM_MMA_KV` is then selected by `DISPATCH_NUM_MMA_KV` under shared-memory and register limits. For our configuration, this corresponds to `q_cta_size = 128` and `k_cta_size = 64`.

## Citation
```
@article{lee2026hypervattention,
  title={HyperVAttention: Efficient Sparse Attention with Spatio-Temporal Clustering for Video Diffusion},
  author={Lee, Dongyeun and Zandieh, Amir and Mirrokni, Vahab and Kim, Junmo and Han, Insu},
  journal={arXiv preprint arXiv:2607.03012},
  year={2026}
}
```
